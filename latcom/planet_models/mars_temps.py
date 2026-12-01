import os
import tempfile
from pathlib import Path

import dill as pk
import numpy as np
from astropy import constants as const
from astropy import units as u
from marsmodel import mars_brightness

CACHE_PATH = Path(__file__).with_name("mars_temps.pk")
# Frequency (GHz) the Mars model is evaluated at for each band
MODEL_FREQS = {
    "f030": 30.0,
    "f040": 40.0,
    "f090": 90.0,
    "f150": 150.0,
    "f220": 220.0,
    "f280": 280.0,
}
H_OVER_K = (const.h * u.GHz / const.k_B).to_value(u.K)  # h nu / k for nu = 1 GHz


def planck_to_rj(t_b: float, freq: float) -> float:
    """
    Convert a (Planck) brightness temperature to a Rayleigh-Jeans temperature.

    Parameters
    ----------
    t_b : float
        Brightness temperature in K.
    freq : float
        Frequency in GHz.

    Returns
    -------
    t_rj : float
        RJ temperature in K: (h nu / k) / (exp(h nu / k T_b) - 1).
    """
    x = H_OVER_K * freq
    return float(x / np.expm1(x / t_b))


def get_mars_temp(obs_id: str, band: str, planck_correction: float = 0.98) -> float:
    """
    Get the RJ temperature of Mars for a given observation ID and band.

    The Mars model gives the disc averaged Planck brightness temperature at
    MODEL_FREQS, cached in mars_temps.pk by obs time and band; it is
    converted to an RJ temperature at the same frequency, as the abscals
    are in K_RJ.

    Parameters
    ----------
    obs_id : str
        The observation time (unix) to get the temperature at.
    band : str
        The band, e.g. "f090".
    planck_correction : float, default 0.98
        Planck LII found a discrepancy of 2% between their measurements and the Lellouch model.
        Correct for that discrepancy using the 100-353 fit.

    Returns
    -------
    t_rj : float
        The RJ temperature of Mars in K.

    Raises
    ------
    ValueError
        If the band is not valid.
    """
    if band not in MODEL_FREQS:
        raise ValueError(f"Invalid band {band}. Must be one of {list(MODEL_FREQS)}.")
    # mars_temps.pk is keyed by the band without the "f", e.g. "090"
    cache_key = band.removeprefix("f")
    with open(CACHE_PATH, "rb") as f:
        T_b = pk.load(f)
    t_obs = int(obs_id)
    # A cached time within 5 minutes is OK. Older entries only have the MF/UHF
    # bands, so an entry without this band is recomputed.
    tb_time = next(
        (
            key
            for key, tbs in T_b.items()
            if abs(t_obs - int(key)) <= 300 and cache_key in tbs
        ),
        None,
    )
    if tb_time is None:
        r = mars_brightness(
            t_obs,
            hpbw=30,
            roughness=12,
            penetration=12,
            dielectric=2.25,
            frequencies=list(MODEL_FREQS.values()),
        )
        tb_time = t_obs
        T_b[tb_time] = {
            b.removeprefix("f"): tb for b, tb in zip(MODEL_FREQS, r.Tb, strict=True)
        }
        # Write to a unique temp file and rename it over the cache, so threads
        # and MPI ranks reading the cache never see a partially written file.
        # Concurrent writers can drop each other's new entries, which only costs
        # recomputing them later.
        fd, tmp = tempfile.mkstemp(dir=CACHE_PATH.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            pk.dump(T_b, f)
        os.chmod(tmp, 0o660)
        os.replace(tmp, CACHE_PATH)

    return planck_to_rj(planck_correction * T_b[tb_time][cache_key], MODEL_FREQS[band])
