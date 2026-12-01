"""
Ratio of the Planck measured Uranus band averaged radiance to the ESA4 model
prediction over the same Planck bandpass, at 70-353 GHz. Produces
uranus_temps.PLANCK_FREQS/PLANCK_RATIOS:

    python -m latcom.planet_models.planck_uranus_ratio

Inputs:
- Bandpasses: Planck PR2 RIMOs in latcom/bands (LFI_RIMO_R2.50.fits,
  HFI_RIMO_R2.00.fits), channel averaged bandpasses. They are not in git
  (*.fits is ignored); download them from the IRSA Planck mirror with
  bash latcom/bands/get_planck_rimos.sh
- 70 GHz: Maris et al. 2021 (A&A 647, A104) Table 13 band averaged brightness
  B_p, which already includes the CMB blocking correction (their Eq. 26).
  Their band average differs from one over the RIMO channel bandpass
  (B^(ba)(T_b^(ba) = 133.4 K) over the RIMO bandpass is 0.9% above B_p), so
  the ratio is multiplied by that mismatch factor, which puts the ESA4
  prediction into their bandpass convention.
- 100-353 GHz: Planck Int. LII (2017) Table 4 thermodynamic temperatures
  T(nu_c) at the reference frequencies, reported without the CMB blocking
  correction (Sect. 2.1.3, Eq. 10) and colour corrected with the ESA2 shape.
  The measured band averaged radiance is B(nu_c, T) / kappa_1 (Uranus kappa_1
  of Table 2) plus the blocking term. The HFI channel bandpasses give
  blackbody kappa_1 ~0.5% below the Table 2 Mars/Jupiter values (LII
  averages detector bandpasses), so the ratios are multiplied by that
  mismatch factor.

The ESA4 model is intrinsic (no blocking), so the ratios compare like with like.
"""

from collections.abc import Callable

import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.io import fits

from ..bands.bands import BAND_DIR
from .esa_models import _load_esa_model

T_CMB = 2.7255  # K
H_OVER_K = (const.h * u.GHz / const.k_B).to_value(u.K)  # h nu / k for nu = 1 GHz
# 2 k nu^2 / c^2 for nu = 1 GHz, in MJy/sr/K
RJ_FACTOR = (2 * const.k_B * u.GHz**2 / const.c**2 / u.sr).to_value(u.MJy / u.sr / u.K)
WAVENUMBER_TO_GHZ = const.c.to_value(u.cm / u.s) / 1e9  # HFI RIMO is in cm^-1

# Maris+21 Table 13: Uranus 70 GHz B_p and error in MJy/sr, and T_b^(ba) in K
LFI_70 = (20032.7, 265.6, 133.4)
# LII Table 4 Uranus T(nu_c), stat. and syst. errors (K); Table 2 kappa_1 for
# Uranus and for Mars, Jupiter
HFI = {
    100: (120.5, 0.4, 0.5, 0.974, (0.967, 0.968)),
    143: (108.4, 0.1, 0.6, 1.003, (0.999, 0.999)),
    217: (98.5, 0.1, 0.6, 0.966, (0.953, 0.955)),
    353: (86.2, 0.1, 0.7, 0.967, (0.952, 0.956)),
}
BB_TEMPS = (210.0, 170.0)  # K, Mars and Jupiter like blackbodies for kappa_1


def planck_radiance(nu: np.ndarray | float, t: float) -> np.ndarray | float:
    """
    Planck blackbody radiance.

    Parameters
    ----------
    nu : np.ndarray | float
        Frequency in GHz.
    t : float
        Temperature in K.

    Returns
    -------
    radiance : np.ndarray | float
        Radiance in MJy/sr.
    """
    x = H_OVER_K * nu
    return RJ_FACTOR * nu**2 * x / np.expm1(x / t)


def read_bandpass(fname: str, ext: str, to_ghz: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Read a Planck RIMO bandpass, keeping positive frequencies and transmissions.

    Parameters
    ----------
    fname : str
        RIMO file in BAND_DIR.
    ext : str
        Bandpass extension, e.g. "BANDPASS_F100".
    to_ghz : float
        Factor converting the WAVENUMBER column to GHz.

    Returns
    -------
    bandpass : tuple[np.ndarray, np.ndarray]
        (frequencies in GHz, transmission).
    """
    with fits.open(BAND_DIR / fname) as hdu:
        data = hdu[ext].data
        nu = data["WAVENUMBER"] * to_ghz
        tau = data["TRANSMISSION"].astype(float)
    keep = (nu > 0) & (tau > 0)
    return nu[keep], tau[keep]


def band_mean(nu: np.ndarray, tau: np.ndarray, f: np.ndarray) -> float:
    """
    Transmission weighted mean of f over a bandpass.

    Parameters
    ----------
    nu : np.ndarray
        Frequencies in GHz.
    tau : np.ndarray
        Transmission.
    f : np.ndarray
        Quantity evaluated at nu.

    Returns
    -------
    mean : float
        integral(tau f dnu) / integral(tau dnu).
    """
    return float(np.trapezoid(tau * f, nu) / np.trapezoid(tau, nu))


def ratio_point(
    nu: np.ndarray,
    tau: np.ndarray,
    meas: float,
    err: float,
    esa: Callable[[np.ndarray], np.ndarray],
) -> tuple[float, float, float]:
    """
    Planck/ESA4 band averaged radiance ratio for one band.

    Parameters
    ----------
    nu, tau : np.ndarray
        Planck bandpass.
    meas : float
        Measured band averaged radiance, corrected for CMB blocking (MJy/sr).
    err : float
        Error on meas (MJy/sr).
    esa : Callable[[np.ndarray], np.ndarray]
        ESA4 RJ temperature (K) as a function of frequency (GHz).

    Returns
    -------
    point : tuple[float, float, float]
        (bandpass weighted centroid frequency in GHz, ratio, ratio error).
    """
    pred = band_mean(nu, tau, RJ_FACTOR * nu**2 * esa(nu))
    return band_mean(nu, tau, nu), meas / pred, err / pred


def planck_uranus_ratios() -> np.ndarray:
    """
    Planck/ESA4 Uranus radiance ratios at 70, 100, 143, 217 and 353 GHz.

    Returns
    -------
    ratios : np.ndarray
        Rows of (centroid frequency in GHz, ratio, ratio error).
    """
    esa = _load_esa_model("uranus_esa4.fits")
    b_p, b_p_err, t_ba = LFI_70
    nu, tau = read_bandpass("LFI_RIMO_R2.50.fits", "BANDPASS_070", 1.0)
    mismatch = band_mean(nu, tau, planck_radiance(nu, t_ba)) / b_p
    cen, ratio, ratio_err = ratio_point(nu, tau, b_p, b_p_err, esa)
    rows = [(cen, ratio * mismatch, ratio_err * mismatch)]
    for nu_c, (t, err_stat, err_sys, kappa, kappa_bb) in HFI.items():
        nu, tau = read_bandpass(
            "HFI_RIMO_R2.00.fits", f"BANDPASS_F{nu_c}", WAVENUMBER_TO_GHZ
        )
        kappa_ours = np.mean(
            [
                1
                / band_mean(
                    nu, tau, planck_radiance(nu, t_bb) / planck_radiance(nu_c, t_bb)
                )
                for t_bb in BB_TEMPS
            ]
        )
        mismatch = np.mean(kappa_bb) / kappa_ours
        s_c = planck_radiance(nu_c, t)
        err = planck_radiance(nu_c, t + np.hypot(err_stat, err_sys)) - s_c
        blocking = band_mean(nu, tau, planck_radiance(nu, T_CMB))
        cen, ratio, ratio_err = ratio_point(
            nu, tau, s_c / kappa + blocking, err / kappa, esa
        )
        rows.append((cen, ratio * mismatch, ratio_err * mismatch))
    return np.array(rows)


if __name__ == "__main__":
    print("centroid [GHz]  Planck/ESA4  error")
    for cen, ratio, err in planck_uranus_ratios():
        print(f"{cen:14.1f}  {ratio:11.4f}  {err:5.3f}")
