from functools import cache

from .esa_models import get_esa_temp


@cache
def get_neptune_temp(band: str, ufm: str) -> float:
    """
    Get the RJ temperature of Neptune (ESA5 model) averaged over the bandpass
    of a UFM/band, see esa_models.get_esa_temp.

    Parameters
    ----------
    band : str
        The band for which to get the temperature.
    ufm : str
        The UFM, whose bandpass is used.

    Returns
    -------
    neptune_temp : float
        The RJ temperature of Neptune in Kelvin.

    Raises
    ------
    KeyError
        If ufm or band is invalid.
    """
    return get_esa_temp("neptune_esa5.fits", band, ufm)
