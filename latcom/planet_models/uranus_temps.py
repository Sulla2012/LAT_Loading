from functools import cache

from .esa_models import get_esa_temp


@cache
def get_uranus_temp(band: str, ufm: str) -> float:
    """
    Get the RJ temperature of Uranus (ESA4 model) averaged over the bandpass
    of a UFM/band, see esa_models.get_esa_temp.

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
    return get_esa_temp("uranus_esa4.fits", band, ufm)
