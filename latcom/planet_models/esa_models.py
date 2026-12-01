"""Band averaged brightness temperatures from the ESA planet models (Uranus, Neptune)."""

from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.interpolate import BSpline, make_interp_spline

from ..bands.bands import band_average, bandcenters

MODEL_DIR = Path(__file__).parent


@cache
def _load_esa_model(fname: str) -> BSpline:
    """
    Interpolator of the RJ temperature of an ESA planet model.

    Parameters
    ----------
    fname : str
        Model fits file in MODEL_DIR, with "wave" (GHz) and "T_rj" (K) columns.

    Returns
    -------
    t_rj : BSpline
        RJ temperature in K as a function of frequency in GHz.
    """
    with fits.open(MODEL_DIR / fname) as hdu:
        data = hdu[1].data
        return make_interp_spline(data["wave"], data["T_rj"])


def get_esa_temp(
    fname: str,
    band: str,
    ufm: str,
    scale: Callable[[np.ndarray], np.ndarray] | None = None,
) -> float:
    """
    RJ temperature of an ESA planet model averaged over the bandpass of a
    UFM/band (see bands.band_average). LF bands have no bandpass, so they use
    the model at the band center.

    Parameters
    ----------
    fname : str
        Model fits file in MODEL_DIR.
    band : str
        Band, e.g. "f090".
    ufm : str
        UFM name.
    scale : Callable[[np.ndarray], np.ndarray] | None, default None
        Frequency (GHz) dependent factor the model is multiplied by before
        band averaging, e.g. a correction to measurements. None for no scaling.

    Returns
    -------
    t_rj : float
        Band averaged RJ temperature in K.

    Raises
    ------
    KeyError
        If the ufm or band is invalid.
    """
    if band not in bandcenters.get(ufm, {}):
        raise KeyError(f"Error: invalid ufm {ufm} or band {band}")
    model = _load_esa_model(fname)
    if scale is None:
        return band_average(model, ufm, band)
    return band_average(lambda nu: scale(nu) * model(nu), ufm, band)
