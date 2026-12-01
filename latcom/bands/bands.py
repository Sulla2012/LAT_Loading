"""
Computing the bandcenters is somewhat more complicated than just doing the frequency weighted bandwidth divided by the bandwidth, and the same with the bandwidths. We use Tommy's correctly calculated bandcenters and bandwidths from here if available for a given array:

https://simonsobs.atlassian.net/wiki/spaces/DM/pages/1660616705/passbands+Metadata+Version+log

else we use the average over all frequencies. Note there are no site measured LF bandcenters, so we use the values provided by Tommy on Slack, June 8, 2026
"""

from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

bandcenters = {
    "mv11": {"f090": 93.3, "f150": 146.3},
    "mv13": {"f090": 93.2, "f150": 145.5},
    "mv14": {"f090": 92.1, "f150": 145.4},
    "mv15r2": {"f090": 93.3, "f150": 146.3},
    "mv20": {"f090": 93.3, "f150": 147.0},
    "mv21": {"f090": 93.3, "f150": 146.3},
    "mv24": {"f090": 93.7, "f150": 147.7},
    "mv25": {"f090": 93.9, "f150": 146.3},
    "mv26": {"f090": 93.3, "f150": 146.3},
    "mv28": {"f090": 92.7, "f150": 145.4},
    "mv29": {"f090": 93.3, "f150": 146.3},
    "mv32": {"f090": 93.7, "f150": 145.2},
    "mv34": {"f090": 93.4, "f150": 146.8},
    "mv49": {"f090": 93.9, "f150": 147.7},
    "mv63": {"f090": 93.3, "f150": 146.3},
    "mv64": {"f090": 93.3, "f150": 146.3},
    "mv65": {"f090": 93.3, "f150": 146.3},
    "mv67": {"f090": 93.3, "f150": 146.3},
    "mv68": {"f090": 93.3, "f150": 146.3},
    "mv70": {"f090": 93.3, "f150": 146.3},
    "mv73": {"f090": 93.3, "f150": 146.3},
    "mv75": {"f090": 93.3, "f150": 146.3},
    "mv76": {"f090": 93.3, "f150": 146.3},
    "mv77": {"f090": 93.3, "f150": 146.3},
    "uv31": {"f220": 225.5, "f280": 285.1},
    "uv38": {"f220": 224.1, "f280": 282.1},
    "uv39": {"f220": 226.3, "f280": 285.5},
    "uv42": {"f220": 226.8, "f280": 286.5},
    "uv46": {"f220": 226.5, "f280": 286.0},
    "uv47": {"f220": 224.1, "f280": 282.2},
    "uv54": {"f220": 225.6, "f280": 284.6},
    "uv57": {"f220": 225.6, "f280": 284.6},
    "uv58": {"f220": 225.6, "f280": 284.6},
    "uv59": {"f220": 225.6, "f280": 284.6},
    "uv60": {"f220": 225.6, "f280": 284.6},
    "uv62": {"f220": 225.6, "f280": 284.6},
    "ln2": {"f030": 27.9, "f040": 40.2},
    "ln3": {"f030": 27.9, "f040": 40.2},
    "ln4": {"f030": 27.9, "f040": 40.2},
}

bandwidths = {
    "mv11": {"f090": 29.5, "f150": 30.5},
    "mv13": {"f090": 28.8, "f150": 28.8},
    "mv14": {"f090": 28.8, "f150": 32.1},
    "mv15r2": {"f090": 29.5, "f150": 30.5},
    "mv20": {"f090": 29.9, "f150": 30.5},
    "mv21": {"f090": 29.5, "f150": 30.5},
    "mv24": {"f090": 29.5, "f150": 30.5},
    "mv25": {"f090": 29.5, "f150": 30.5},
    "mv26": {"f090": 29.5, "f150": 30.5},
    "mv28": {"f090": 31.3, "f150": 33.8},
    "mv29": {"f090": 29.5, "f150": 30.5},
    "mv32": {"f090": 28.0, "f150": 31.6},
    "mv34": {"f090": 28.8, "f150": 28.8},
    "mv49": {"f090": 30.5, "f150": 27.5},
    "mv63": {"f090": 29.5, "f150": 30.5},
    "mv64": {"f090": 29.5, "f150": 30.5},
    "mv65": {"f090": 29.5, "f150": 30.5},
    "mv67": {"f090": 29.5, "f150": 30.5},
    "mv68": {"f090": 29.5, "f150": 30.5},
    "mv70": {"f090": 29.5, "f150": 30.5},
    "mv73": {"f090": 29.5, "f150": 30.5},
    "mv75": {"f090": 29.5, "f150": 30.5},
    "mv76": {"f090": 29.5, "f150": 30.5},
    "mv77": {"f090": 29.5, "f150": 30.5},
    "uv31": {"f220": 53.9, "f280": 44.5},
    "uv38": {"f220": 52.5, "f280": 48.3},
    "uv39": {"f220": 55.2, "f280": 47.1},
    "uv42": {"f220": 56.0, "f280": 44.8},
    "uv46": {"f220": 55.9, "f280": 46.5},
    "uv47": {"f220": 52.4, "f280": 45.9},
    "uv54": {"f220": 54.3, "f280": 46.2},
    "uv57": {"f220": 54.3, "f280": 46.2},
    "uv58": {"f220": 54.3, "f280": 46.2},
    "uv59": {"f220": 54.3, "f280": 46.2},
    "uv60": {"f220": 54.3, "f280": 46.2},
    "uv62": {"f220": 54.3, "f280": 46.2},
    "ln2": {"f030": 4.7, "f040": 16.9},
    "ln3": {"f030": 4.7, "f040": 16.9},
    "ln4": {"f030": 4.7, "f040": 16.9},
}

BAND_DIR = Path(__file__).parent
# Measured (per UFM) and median bandpass files for each band. LF has none.
BANDPASS_FILES = {
    "f090": ("LAT_MF_bands.csv", "LAT_MF_median_bands.csv"),
    "f150": ("LAT_MF_bands.csv", "LAT_MF_median_bands.csv"),
    "f220": ("LAT_UHF_bands.csv", "LAT_UHF_median_bands.csv"),
    "f280": ("LAT_UHF_bands.csv", "LAT_UHF_median_bands.csv"),
}


@cache
def _read_bandpasses(fname: str) -> pd.DataFrame:
    """
    Read a bandpass csv, indexed by frequency in GHz.

    Parameters
    ----------
    fname : str
        File name in BAND_DIR.

    Returns
    -------
    bandpasses : pd.DataFrame
        One column of relative spectral response per UFM/band.
    """
    return pd.read_csv(BAND_DIR / fname, index_col="frequency")


@cache
def get_bandpass(
    ufm: str, band: str, lobe_frac: float = 0.05
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Main lobe of the measured bandpass of a UFM/band, falling back to the
    median bandpass of the band when the UFM has no measurement.

    Only the contiguous region around the peak where the response is above
    lobe_frac of the peak is kept: outside it the measured response is
    noise dominated.

    Parameters
    ----------
    ufm : str
        UFM name, e.g. "mv13".
    band : str
        Band, e.g. "f090".
    lobe_frac : float, default 0.05
        Fraction of the peak response that bounds the main lobe.

    Returns
    -------
    bandpass : tuple[np.ndarray, np.ndarray] | None
        (frequencies in GHz, response normalized to a peak of 1), or None if
        there is no bandpass for this band (LF).
    """
    if band not in BANDPASS_FILES:
        return None
    measured, median = (_read_bandpasses(f) for f in BANDPASS_FILES[band])
    col = f"{ufm}_{band}"
    tau = measured[col] if col in measured else median[f"median_{band}"]
    tau = (tau / tau.max()).to_numpy()
    peak = int(tau.argmax())
    above = tau > lobe_frac
    lo = (
        peak - int(np.argmin(above[peak::-1])) + 1 if not above[: peak + 1].all() else 0
    )
    hi = peak + int(np.argmin(above[peak:])) if not above[peak:].all() else len(tau)
    return measured.index.to_numpy()[lo:hi], tau[lo:hi]


def band_average(
    spectrum: Callable[[np.ndarray], np.ndarray], ufm: str, band: str
) -> float:
    """
    Bandpass weighted average of a spectrum over a UFM/band, falling back to
    the spectrum at the band center when there is no bandpass (LF).

    For an RJ temperature spectrum this is the effective temperature of the
    source: the power from a source of RJ temperature T(nu) is proportional
    to the integral of response(nu) * T(nu) over frequency.

    Parameters
    ----------
    spectrum : Callable[[np.ndarray], np.ndarray]
        The spectrum as a function of frequency in GHz.
    ufm : str
        UFM name.
    band : str
        Band.

    Returns
    -------
    average : float
        The band averaged spectrum.
    """
    bandpass = get_bandpass(ufm, band)
    if bandpass is None:
        return float(spectrum(np.asarray(bandcenters[ufm][band])))
    nu, tau = bandpass
    return float(np.sum(tau * spectrum(nu)) / np.sum(tau))
