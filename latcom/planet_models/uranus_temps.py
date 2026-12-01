from functools import cache

import numpy as np

from .esa_models import get_esa_temp

# Ratio of the Planck measured Uranus band averaged radiance to the ESA4
# prediction over the same Planck bandpass (PR2 RIMOs), at the bandpass
# weighted centroid frequency (GHz) of each Planck band:
# - 70 GHz: Maris et al. 2021 Table 13 B_p (already blocking corrected), times
#   a bandpass mismatch factor from their T_b^(ba).
# - 100-353 GHz: Planck Int. LII (2017) Table 4 T(nu_c), colour correction
#   undone with the Uranus kappa_1 of Table 2, plus the CMB blocking term,
#   times the ratio of the Mars/Jupiter kappa_1 of Table 2 to those computed
#   with the RIMO channel bandpass (a ~0.5% bandpass mismatch correction).
# Errors on the ratios: 0.012, 0.005, 0.006, 0.006, 0.009.
# Reproduce with: python -m latcom.planet_models.planck_uranus_ratio
PLANCK_FREQS = np.array([70.5, 101.3, 142.8, 221.9, 361.3])
PLANCK_RATIOS = np.array([0.8887, 0.9529, 1.0025, 1.0005, 1.0058])


def planck_scale(nu: np.ndarray) -> np.ndarray:
    """
    Planck/ESA4 Uranus radiance ratio, linearly interpolated in frequency
    and held constant outside 70.5-361.3 GHz.

    Parameters
    ----------
    nu : np.ndarray
        Frequency in GHz.

    Returns
    -------
    ratio : np.ndarray
        Factor to multiply the ESA4 RJ temperature by.
    """
    return np.interp(nu, PLANCK_FREQS, PLANCK_RATIOS)


@cache
def get_uranus_temp(band: str, ufm: str) -> float:
    """
    Get the RJ temperature of Uranus averaged over the bandpass of a
    UFM/band: the ESA4 model scaled to the Planck LFI/HFI measurements
    (see planck_scale and esa_models.get_esa_temp).

    Parameters
    ----------
    band : str
        The band for which to get the temperature.
    ufm : str
        The UFM, whose bandpass is used.

    Returns
    -------
    uranus_temp : float
        The RJ temperature of Uranus in Kelvin.

    Raises
    ------
    KeyError
        If ufm or band is invalid.
    """
    return get_esa_temp("uranus_esa4.fits", band, ufm, scale=planck_scale)
