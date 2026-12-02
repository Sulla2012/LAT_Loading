"""
Abscal helpers. LAT_beams/make_abscal.py uses these to compute per obs abscals
and to collate them into the abscal ManifestDb.
"""

import warnings
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import astropy.units as u
import dill as pk
import numpy as np
import pandas as pd
import sotodlib.io.metadata as io_meta
from astropy import constants as consts
from astropy.table import Table
from astropy.time import Time
from scipy import stats
from sotodlib import core
from sotodlib.core.metadata.loader import LoaderError

from latcom.bands.bands import bandwidths
from latcom.planet_models.core import get_planet_temp
from latcom.utils.common import (
    BANDS,
    DATA_DIR,
    bands_for_ufm,
    cmb_conv,
    keys_from_wafer,
    ot_from_ufm,
    ufm_dict,
)

# (polar, equatorial) radii in km. Jupiter/Saturn from Weiland et al. 2011,
# others from the nssdc fact sheets https://nssdc.gsfc.nasa.gov/planetary/factsheet/
planet_radii = {
    "jupiter": (66854, 71492),
    "saturn": (54364, 60268),
    "mars": (3376.2, 3396.2),
    "uranus": (24973, 25559),
    "neptune": (24341, 24764),
}

AU_KM = 1.495978707e8
EPH_PATH = DATA_DIR / "JPL_ephem.fits"
_cached_eph_table = None

# result_dict field -> abscal_perobs column written by make_abscal
PEROBS_FIELDS = {
    "obs": "obs_id",
    "source": "source",
    "amp": "amp",
    "fit_amp": "fit_amp",
    "cal": "abscal",
    "raw_cal": "raw_abscal",
    "cal_cmb": "abscal_cmb",
    "raw_cal_cmb": "raw_abscal_cmb",
    "cal_opt": "opt_eff",
    "raw_opt": "raw_opt_eff",
    "omega_data": "solid_angle",
    "relcal": "relcal",
    "el": "el",
    "pwv": "pwv",
}
RESULT_FIELDS = (*PEROBS_FIELDS, "time")
# abscal_perobs columns filled with NaN when make_abscal didn't save them
OPTIONAL_PEROBS = ("solid_angle", "el", "pwv", "fit_amp")
# Abscal columns of the per obs results dataframe
CAL_COLS = ("cals", "raw_cals", "cals_cmb", "raw_cals_cmb")
# Columns of compare_planets
COMPARE_COLS = [
    "band",
    "a",
    "b",
    "n_a",
    "n_b",
    "npass_a",
    "npass_b",
    "diff",
    "err",
    "z",
]


################################################################
# Relcal                                                       #
################################################################


def get_obs_relcal(
    ctx: core.Context, obs_id: str, stream_id: str, ufm: str, band: str
) -> float:
    """
    Load the metadata of one UFM/band of an observation and get its mean relcal,
    over dets with an assigned bias group and a relcal error below 0.1. Dets are
    selected by array as well as stream id, since the LF arrays share one stream
    (e.g. "mfm_lot1").

    Parameters
    ----------
    ctx : core.Context
        Context with relcal metadata.
    obs_id : str
        Observation to load.
    stream_id : str
        Stream id of the UFM, e.g. "ufm_mv11" or "mfm_lot1".
    ufm : str
        The array, e.g. "mv11" or "ln3".
    band : str
        The band, e.g. "f090".

    Returns
    -------
    relcal : float
        The mean relcal, or NaN if the metadata can't be loaded or has no good dets.
    """
    try:
        meta = ctx.get_meta(
            obs_id,
            dets={
                "dets:stream_id": stream_id,
                "dets:wafer.array": ufm,
                "dets:wafer.bandpass": band,
            },
        )
        good = (meta.det_cal.bg >= 0) & (meta.relcal.rel_factor_error < 0.1)
    except (LoaderError, KeyError, AttributeError) as e:
        print(f"No relcal for obs {obs_id}, ufm {ufm}, band {band}: {e!r}")
        return np.nan
    if not np.any(good):
        print(f"No good relcal dets for obs {obs_id}, ufm {ufm}, band {band}")
        return np.nan
    return float(np.nanmean(meta.relcal.rel_factor[good]))


################################################################
# Functions to get cal factor                                  #
################################################################


def data_to_cal_factor(
    p_meas: float,
    omega_beam: float,
    omega_planet: float,
    bandwidth: float,
    planet_temp: float,
) -> tuple[float, float]:
    """
    Convert a measured planet amplitude to a calibration factor and optical efficiency.

    Parameters
    ----------
    p_meas : float
        Measured planet amplitude in pW.
    omega_beam : float
        Beam solid angle in sr.
    omega_planet : float
        Planet solid angle in sr.
    bandwidth : float
        Bandwidth in GHz.
    planet_temp : float
        Planet brightness temperature in K_RJ.

    Returns
    -------
    cal_factor : float
        Calibration factor in K/pW.
    opt_eff : float
        Optical efficiency.
    """
    t_eff_planet = planet_temp * omega_planet / omega_beam
    cal_factor = t_eff_planet / p_meas
    opt_eff = ((1 / cal_factor * u.pW / u.K) / (consts.k_B * bandwidth * u.GHz)).to(1)
    return cal_factor, opt_eff


def interp_JPL_Horizons(
    planet: str,
    ctimes: float | np.ndarray,
    eph: Table,
    cols: tuple = ("ang_width", "delta", "PDObsLat"),
) -> dict:
    """
    Interpolate JPL Horizons ephemerides to the requested times.

    Parameters
    ----------
    planet : str
        Planet name, as stored in the eph "planet" column.
    ctimes : float | np.ndarray
        Unix timestamp(s).
    eph : Table
        Ephemerides table with a "ctime" column.
    cols : tuple
        Names of Horizons.ephemerides() columns to interpolate.

    Returns
    -------
    ephem_dict : dict
        Dictionary of ephemerides data, interpolated to the input ctimes.
    """
    tab = eph[eph["planet"] == planet]
    tab.sort("ctime")
    ephem_dict = {}
    for c in cols:
        y = np.asarray(tab[c], dtype=float)
        # unwrap so 359.9 -> 0.1 doesn't blow up
        if c == "RA":
            y = np.rad2deg(np.unwrap(np.deg2rad(y)))
        ephem_dict[c] = np.interp(ctimes, tab["ctime"], y)
    if "RA" in cols:
        ephem_dict["RA"] = np.mod(ephem_dict["RA"], 360.0)
    return ephem_dict


def get_jpl_planet_omega(
    planet: str, ctime: float, eph_path: str | Path = EPH_PATH
) -> float:
    """
    Get omega_planet using JPL Horizons Ephemerides.

    Parameters
    ----------
    planet : str
        Planet to get solid angle for.
    ctime : float
        Unix timestamp for evaluation of the ephemerides data.
    eph_path : str | Path
        Path to astropy Table fits file with the JPL Horizons ephemerides,
        sampled every 20 minutes (see query_jpl.py).

    Returns
    -------
    omega_planet : float
        Planet solid angle in [sr]

    Raises
    ------
    ValueError
        If the planet argument is not one of jupiter, saturn, mars, uranus, or neptune.
    """
    global _cached_eph_table
    if _cached_eph_table is None:
        # Horizons marks unitless columns with "---", which astropy warns about
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", u.UnitsWarning)
            eph = Table.read(eph_path)
        eph["ctime"] = Time(eph["datetime_jd"], format="jd", scale="utc").unix
        _cached_eph_table = eph

    if planet not in planet_radii:
        raise ValueError(
            f"Planet {planet} not recognized. Must be one of {list(planet_radii)}"
        )
    r_pol, r_eq = planet_radii[planet]

    jpl_ephem = interp_JPL_Horizons(
        eph=_cached_eph_table, planet=planet, ctimes=ctime, cols=("delta", "PDObsLat")
    )
    # Planetodetic latitude of the center of the observed disk
    Dw = np.deg2rad(jpl_ephem["PDObsLat"])
    # Projected polar radius along line of sight (Planck LII intermediate results;
    # Weiland 2011 has this formula but flips r_eq and r_pol in the ratio)
    rproj = r_pol * np.sqrt(np.cos(Dw) ** 2 + (r_eq / r_pol) ** 2 * np.sin(Dw) ** 2)
    return np.pi * r_eq * rproj / (jpl_ephem["delta"] * AU_KM) ** 2


@cache
def load_atmosphere_eff(path: str | Path = DATA_DIR / "atmosphere_eff.pk") -> dict:
    """
    Load the atmospheric efficiency vs pwv/el table.

    Parameters
    ----------
    path : str | Path
        Path to the pickled table.

    Returns
    -------
    atmosphere_eff : dict
        Atmospheric efficiency keyed by "pwv" and [flavor][channel][el].
    """
    with open(path, "rb") as f:
        return pk.load(f)


def fold_elevation(el: float) -> float:
    """
    Convert an over-the-top elevation (recorded as el > 90) to the equivalent
    elevation above the horizon.

    Parameters
    ----------
    el : float
        Elevation in degrees.

    Returns
    -------
    el : float
        180 - el if el > 90, else el (NaN is passed through).
    """
    return 180 - el if el > 90 else el


def get_single_abscal(
    amp: float,
    planet: str,
    timestamp: str,
    band: str,
    ufm: str,
    el_obs: float,
    solid_angle: float,
    pwv_obs: float,
    atmosphere_eff: dict | None = None,
    fiducial_pwv: float = 1.0,
    fiducial_el: str = "50",
) -> tuple[float, float, float, float, float, float] | tuple[None, ...]:
    """
    Get the abscal for a single observation.

    Parameters
    ----------
    amp : float
        The amplitude of the abscal fit, in pW.
    planet : str
        Planet that this abscal is computed from.
    timestamp : str
        Time of observation
    band : str
        The band, e.g. "f090".
    ufm : str
        The ufm associated with the abscal.
    el_obs : float
        Elevation of observation in degrees.
    solid_angle : float
        Beam solid angle in sr, e.g. of the stacked beam.
    pwv_obs : float
        PWV of obs.
    atmosphere_eff : dict | None, default None
        Dictionary which gives atm efficiency modification for pwv/el.
        Loaded with load_atmosphere_eff if None.
    fiducial_pwv : float, default 1.0
        PWV in mm to adjust the amplitude to.
    fiducial_el : str, default "50"
        Elevation key of atmosphere_eff to adjust the amplitude to.

    Returns
    -------
    abscal : float
        PWV/elevation adjusted abscal in K_RJ/pW.
    abscal_cmb : float
        PWV/elevation adjusted abscal in K_CMB/pW.
    opt_eff : float
        PWV/elevation adjusted optical efficiency.
    raw_abscal : float
        Unadjusted abscal in K_RJ/pW.
    raw_abscal_cmb : float
        Unadjusted abscal in K_CMB/pW.
    raw_opt_eff : float
        Unadjusted optical efficiency.
        All six are None if the planet temperature or elevation is unavailable.
    """
    planet_temp = get_planet_temp(planet=planet, obs_id=timestamp, band=band, ufm=ufm)
    if planet_temp is None:
        return (None,) * 6
    if atmosphere_eff is None:
        atmosphere_eff = load_atmosphere_eff()

    el_obs = fold_elevation(el_obs)
    try:
        obs_key_el = next(
            el for el in atmosphere_eff["LF"]["LF_1"] if np.abs(int(el) - el_obs) < 2.5
        )
    except StopIteration:
        return (None,) * 6

    # Get pwv/el adjustment
    pwvs = np.asarray(atmosphere_eff["pwv"])
    pwv_idx = np.where(np.abs(pwvs - fiducial_pwv) < 0.1)[0]
    obs_idx_pwv = np.argmin(np.abs(pwvs - pwv_obs))

    ufm_type, ufm_band = keys_from_wafer(ufm, band)
    t_atm = atmosphere_eff[ufm_type][ufm_band]
    pwv_adjust = t_atm[fiducial_el][pwv_idx] / t_atm[obs_key_el][obs_idx_pwv]

    omega_planet = get_jpl_planet_omega(planet=planet.lower(), ctime=int(timestamp))

    def _cal(p_meas: float) -> tuple[float, float]:
        return data_to_cal_factor(
            p_meas=p_meas,
            omega_beam=solid_angle,
            omega_planet=omega_planet,
            bandwidth=bandwidths[ufm][band],
            planet_temp=planet_temp,
        )

    # By default we use the pwv/sin(el) adjusted abscals, but keep the unadjusted ones
    abscal, opt_eff = _cal(amp * pwv_adjust[0])
    raw_abscal, raw_opt_eff = _cal(amp)
    cmb = cmb_conv(band)
    return abscal, abscal * cmb, opt_eff, raw_abscal, raw_abscal * cmb, raw_opt_eff


################################################################
# Collating results                                            #
################################################################


def collate_perobs(
    abscal_perobs: Iterable[core.metadata.ResultSet], ctx: core.Context | None = None
) -> pd.DataFrame:
    """
    Concatenate the abscal_perobs ResultSets written by make_abscal (one per
    tube/band/epoch job) into one table with every column in PEROBS_FIELDS.

    Parameters
    ----------
    abscal_perobs : Iterable[core.metadata.ResultSet]
        The per map abscals, one row per obs/UFM/band.
    ctx : core.Context | None, default None
        Context to load each row's relcal from, used only if the
        ResultSets have no relcal column.

    Returns
    -------
    perobs : pd.DataFrame
        All rows. Missing OPTIONAL_PEROBS columns are NaN.

    Raises
    ------
    ValueError
        If there are no rows, or no relcal column and no ctx to load it with.
    """
    tables = [pd.DataFrame(rs.asarray()) for rs in abscal_perobs]
    if sum(len(t) for t in tables) == 0:
        raise ValueError("No abscal_perobs rows to collate")
    perobs = pd.concat(tables, ignore_index=True)
    for col in OPTIONAL_PEROBS:
        if col not in perobs:
            perobs[col] = np.nan
    if "relcal" not in perobs:
        if ctx is None:
            raise ValueError("abscal_perobs has no relcal and no ctx was given")
        perobs["relcal"] = [
            get_obs_relcal(ctx, row.obs_id, row.stream_id, row.array, row.band)
            for row in perobs.itertuples(index=False)
        ]
    return perobs


def make_results_dict(
    abscal_perobs: Iterable[core.metadata.ResultSet], ctx: core.Context | None = None
) -> dict:
    """
    Collate the per map abscals written by make_abscal and organize them
    by [ufm][freq]. Over-the-top elevations are folded, see fold_elevation.

    Parameters
    ----------
    abscal_perobs : Iterable[core.metadata.ResultSet]
        The abscal_perobs ResultSets of make_abscal, see collate_perobs.
    ctx : core.Context | None, default None
        Context to load relcals from if abscal_perobs has none.

    Returns
    -------
    result_dict : dict
        Dictionary of per map results by [ufm][freq][field], see RESULT_FIELDS.
    """
    result_dict = {}
    for row in collate_perobs(abscal_perobs, ctx).itertuples(index=False):
        ufm, freq = row.array, str(row.band)
        if ufm not in result_dict:
            result_dict[ufm] = {
                band: {field: [] for field in RESULT_FIELDS}
                for band in bands_for_ufm(ufm)
            }
        entry = result_dict[ufm][freq]
        for field, col in PEROBS_FIELDS.items():
            entry[field].append(getattr(row, col))
        entry["el"][-1] = fold_elevation(entry["el"][-1])
        entry["time"].append(float(row.obs_id.split("_")[1]))
    return add_pwv_los(result_dict)


def add_pwv_los(result_dict: dict) -> dict:
    """
    Add the line of sight PWV, pwv / sin(el), as a "pwv_los" field of every
    [ufm][freq] in place. make_results_dict adds it; call this on results
    pickles made before it did.

    Parameters
    ----------
    result_dict : dict
        Per obs results by [ufm][freq][field] with "pwv" (mm) and "el" (deg).

    Returns
    -------
    result_dict : dict
        The input dictionary, with "pwv_los" in mm (NaN where pwv or el is).
    """
    for freqs in result_dict.values():
        for entry in freqs.values():
            el = np.array([fold_elevation(e) for e in entry["el"]], dtype=float)
            entry["pwv_los"] = np.asarray(entry["pwv"], dtype=float) / np.sin(
                np.deg2rad(el)
            )
    return result_dict


def get_tube_abscal(
    ot: str, full_df: pd.DataFrame
) -> tuple[float, float, float, float]:
    """
    Get the abscals for a given tube: the simple mean of the per map abscals
    of all of its UFMs. Maps are made with relcal applied, so no relcal
    weighting is done here.

    Parameters
    ----------
    ot : str
        The tube to get abscals for.
    full_df : pd.DataFrame
        Dataframe of observations. Should contain a single freq and epoch,
        otherwise they are averaged together.

    Returns
    -------
    cal : float
        The abscal in K/pW.
    raw_cal : float
        The raw abscal in K/pW.
    cal_cmb : float
        The abscal in K_CMB/pW.
    raw_cal_cmb : float
        The raw abscal in K_CMB/pW.
    """
    ot_df = full_df[full_df.ufms.isin(ufm_dict[ot])]
    return tuple(float(np.nanmean(ot_df[col])) for col in CAL_COLS)


def compute_tube_abscals(ot: str, tube_df: pd.DataFrame) -> dict[str, tuple]:
    """
    Compute the abscals of each UFM in a tube. Every UFM gets the tube
    averaged abscal (see get_tube_abscal); the per detector differences come
    from relcal when the abscal is applied. Each UFM's solid angle is the
    mean over its own maps, or the mean of its tube-mates' if it has none.

    Parameters
    ----------
    ot : str
        The tube to compute abscals for.
    tube_df : pd.DataFrame
        Dataframe of observations of the tube at a single freq and epoch.

    Returns
    -------
    abscals : dict[str, tuple]
        For each UFM in the tube, (cal, raw_cal, cal_cmb, raw_cal_cmb, omega),
        with cals in K/pW or K_CMB/pW and omega the beam solid angle in sr.
    """
    tube_cals = get_tube_abscal(ot, tube_df)
    omegas = {
        ufm: float(np.nanmean(tube_df.omegas[tube_df.ufms == ufm]))
        for ufm in ufm_dict[ot]
        if (tube_df.ufms == ufm).any()
    }
    mates_omega = float(np.nanmean(list(omegas.values()))) if omegas else np.nan
    abscals = {}
    for ufm in ufm_dict[ot]:
        if ufm not in omegas:
            print(f"No obs for {ufm}, using the solid angle of its tube-mates")
        abscals[ufm] = (*tube_cals, omegas.get(ufm, mates_omega))
    return abscals


def _results_df(result_dict: dict) -> pd.DataFrame:
    """
    Flatten a result_dict into a dataframe with one row per observation.

    Parameters
    ----------
    result_dict : dict
        Dictionary of results sorted by [ufm][freq]

    Returns
    -------
    df : pd.DataFrame
        Dataframe of per obs results sorted by freq then ufm.
    """
    cols = {
        "cals": "cal",
        "raw_cals": "raw_cal",
        "cals_cmb": "cal_cmb",
        "raw_cals_cmb": "raw_cal_cmb",
        "omegas": "omega_data",
        "obs": "time",
        "relcals": "relcal",
    }
    dfs = [
        pd.DataFrame({col: sub[field] for col, field in cols.items()}).assign(
            freqs=freq, ufms=ufm
        )
        for freq in BANDS
        for ufm in sorted(result_dict)
        if (sub := result_dict[ufm].get(freq))
    ]
    return pd.concat(dfs, ignore_index=True)


def make_db(
    result_dict: dict,
    h5_path: str | Path,
    epochs: dict[str, tuple[float, float]],
    verbose: bool = True,
) -> core.metadata.ManifestDb:
    """
    Write per-epoch abscals to h5_path and make the ManifestDB indexing them.
    Abscals are keyed by dets:wafer.array and dets:wafer.bandpass.

    Parameters
    ----------
    result_dict : dict
        Dictionary of results sorted by [ufm][freq], see make_results_dict.
    h5_path : str | Path
        Path of the h5 file to write the abscals to.
    epochs : dict[str, tuple[float, float]]
        Epoch name (used as the h5 dataset name) -> [start, stop) unix times.
        Each epoch gets its own abscals.
    verbose : bool, default True
        Print tube/freq combinations with no observations in an epoch,
        whose abscals are set to NaN.

    Returns
    -------
    db : core.metadata.ManifestDb
        Manifest db with abscal results for each epoch.
    """
    df = _results_df(result_dict)
    tubes = sorted({ot_from_ufm(ufm) for ufm in result_dict})
    ufms = sorted(ufm for ot in tubes for ufm in ufm_dict[ot])

    for epoch, (start, stop) in epochs.items():
        in_epoch = (df.obs >= start) & (df.obs < stop)
        abscals = {}
        for freq in BANDS:
            for ot in tubes:
                if freq not in bands_for_ufm(ufm_dict[ot][0]):
                    continue
                tube_df = df[(df.freqs == freq) & df.ufms.isin(ufm_dict[ot]) & in_epoch]
                if tube_df.empty:
                    # No obs of the tube in this epoch, so its abscals are NaN
                    if verbose:
                        print(f"No {ot} {freq} obs in {epoch}, setting to NaN")
                    continue
                for ufm, cals in compute_tube_abscals(ot, tube_df).items():
                    abscals[ufm, freq] = cals

        # Keyed by array rather than stream id, since the LF arrays share one stream
        data = []
        for ufm in ufms:
            for freq in bands_for_ufm(ufm):
                cals = abscals.get((ufm, freq), (np.nan,) * 5)
                data.append((ufm, freq, *cals))
            data.append((ufm, "NC", *[np.nan] * 5))
        # Dets not assigned to an array, so they still match a (NaN) row
        data.append(("", "NC", *[np.nan] * 5))

        rs = core.metadata.ResultSet(
            keys=[
                "dets:wafer.array",
                "dets:wafer.bandpass",
                "abscal_rj",
                "raw_abscal_rj",
                "abscal_cmb",
                "raw_abscal_cmb",
                "beam_solid_angle",
            ]
        )
        rs.rows = data
        io_meta.write_dataset(rs, str(h5_path), epoch, overwrite=True)

    # Record in ManifestDb.
    scheme = core.metadata.ManifestScheme()
    scheme.add_range_match("obs:timestamp")
    scheme.add_data_field("dataset")
    db = core.metadata.ManifestDb(scheme=scheme)
    for epoch, (start, stop) in epochs.items():
        db.add_entry(
            {"obs:timestamp": (start, stop), "dataset": epoch},
            filename=Path(h5_path).name,
        )
    return db


def read_db_cals(
    db_path: str | Path,
) -> dict[tuple[float, float], dict[str, float]]:
    """
    Read the abscal_rj of every UFM and band in each epoch of an abscal ManifestDb.

    Parameters
    ----------
    db_path : str | Path
        Path to the abscals.sqlite written by make_abscal (see make_db); the h5
        files it indexes are read from the same directory.

    Returns
    -------
    db_cals : dict[tuple[float, float], dict[str, float]]
        Epoch [start, stop) unix times -> abscal_rj keyed by "<freq>_<ufm>".
    """
    db_path = Path(db_path)
    db_cals = {}
    for entry in core.metadata.ManifestDb(str(db_path)).inspect():
        rs = io_meta.read_dataset(
            str(db_path.parent / entry["filename"]), entry["dataset"]
        )
        db_cals[tuple(entry["obs:timestamp"])] = {
            f"{freq}_{ufm}": cal
            for ufm, freq, cal in zip(
                rs["dets:wafer.array"], rs["dets:wafer.bandpass"], rs["abscal_rj"]
            )
        }
    return db_cals


def normalize_abscals(
    result_dict: dict, db_cals: dict[tuple[float, float], dict[str, float]]
) -> dict:
    """
    Normalize each per obs abscal by the database abscal of its UFM and band in
    the epoch the obs falls in. Adds a "norm_cal" field to result_dict in place,
    and a "pred_amp" field: the amplitude (pW) the planet model predicts with the
    database abscal, T_planet Omega_planet / (Omega_beam atm_adjust db_cal), i.e.
    amp * norm_cal. Unlike amp it has no measurement noise, so trends of norm_cal
    against it are not biased by the noise shared between amp and the abscal.

    Parameters
    ----------
    result_dict : dict
        Dictionary of per obs results by [ufm][freq], see make_results_dict.
    db_cals : dict[tuple[float, float], dict[str, float]]
        Epoch [start, stop) unix times -> database abscal keyed by "<freq>_<ufm>",
        see read_db_cals.

    Returns
    -------
    result_dict : dict
        The input dictionary, with "norm_cal" and "pred_amp" added to every
        [ufm][freq]; NaN for obs outside all epochs or without a database abscal.
    """
    for ufm, freqs in result_dict.items():
        for freq, entry in freqs.items():
            times = np.asarray(entry["time"], dtype=float)
            ref = np.full(times.shape, np.nan)
            for (start, stop), cals in db_cals.items():
                ref[(times >= start) & (times < stop)] = cals.get(
                    f"{freq}_{ufm}", np.nan
                )
            entry["norm_cal"] = np.asarray(entry["cal"], dtype=float) / ref
            entry["pred_amp"] = (
                np.asarray(entry["amp"], dtype=float) * entry["norm_cal"]
            )
    return result_dict


################################################################
# Null tests                                                   #
################################################################


def group_passes(times: np.ndarray, gap: float = 600.0) -> np.ndarray:
    """
    Label the planet pass each obs belongs to: obs (of any UFM) starting within
    ``gap`` seconds of the previous one are the same pass.

    Parameters
    ----------
    times : np.ndarray
        Obs start times (unix seconds).
    gap : float, default 600.0
        Largest gap in seconds between consecutive obs of one pass.

    Returns
    -------
    labels : np.ndarray
        Integer pass label per obs, in the order of ``times``.
    """
    times = np.asarray(times, dtype=float)
    order = np.argsort(times)
    labels = np.empty(len(times), dtype=int)
    labels[order] = np.cumsum(np.r_[True, np.diff(times[order]) > gap]) - 1
    return labels


def norm_cal_df(result_dict: dict, x_label: str | None = None) -> pd.DataFrame:
    """
    Flatten the norm_cal of a result_dict, optionally with one per obs field.

    Parameters
    ----------
    result_dict : dict
        Results by [ufm][freq] with norm_cal, see normalize_abscals.
    x_label : str | None, default None
        Per obs field to pair with norm_cal, e.g. "pwv", "el" or "time".

    Returns
    -------
    df : pd.DataFrame
        One row per obs with finite norm_cal (and x), with columns band, ufm,
        source (lower case), time and norm_cal, plus with x_label: x (over-the-top
        elevations folded, datetimes for "time") and x_fit (numeric x for fits;
        days since the first obs for "time").

    Raises
    ------
    KeyError
        If x_label is not a field of result_dict, e.g. fit_amp in results made
        before make_abscal saved it.
    """
    if x_label and any(
        x_label not in entry
        for freqs in result_dict.values()
        for entry in freqs.values()
    ):
        raise KeyError(
            f"{x_label!r} is not in result_dict; rerun make_abscal for results with it"
        )
    df = pd.DataFrame(
        [
            (freq, ufm, src, t, x, y)
            for ufm, freqs in result_dict.items()
            for freq, entry in freqs.items()
            for src, t, x, y in zip(
                entry["source"],
                entry["time"],
                entry[x_label] if x_label else entry["time"],
                entry["norm_cal"],
            )
        ],
        columns=["band", "ufm", "source", "time", "x", "norm_cal"],
    ).dropna(subset=["x", "norm_cal"])
    df["source"] = df.source.str.lower()
    if x_label is None:
        return df.drop(columns="x")
    if x_label == "el":
        # Results pickles made before make_results_dict folded elevations need it
        df["x"] = df.x.map(fold_elevation)
    df["x_fit"] = df.x
    if x_label == "time":
        df["x_fit"] = (df.x - df.x.min()) / 86400
        df["x"] = pd.to_datetime(df.x, unit="s", utc=True)
    return df


def block_bootstrap(
    statistic: Callable[[np.ndarray], float],
    passes: np.ndarray,
    nboot: int = 2000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Block bootstrap a statistic over planet passes: passes are drawn with
    replacement and all obs of a drawn pass are kept together.

    Parameters
    ----------
    statistic : Callable[[np.ndarray], float]
        Statistic of the obs at the given indices.
    passes : np.ndarray
        Pass label of each obs, see group_passes.
    nboot : int, default 2000
        Number of bootstrap resamples.
    rng : np.random.Generator | None, default None
        Random generator; seeded with 0 if None.

    Returns
    -------
    boot : np.ndarray
        The statistic of each resample.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    members = [np.flatnonzero(passes == p) for p in np.unique(passes)]
    return np.array(
        [
            statistic(np.concatenate([members[p] for p in draw]))
            for draw in rng.integers(len(members), size=(nboot, len(members)))
        ]
    )


def _slope(x: np.ndarray, y: np.ndarray, offsets: np.ndarray) -> float:
    """
    Least squares slope of y vs x with one free offset per column of ``offsets``.

    Parameters
    ----------
    x : np.ndarray
        Independent variable.
    y : np.ndarray
        Dependent variable.
    offsets : np.ndarray
        (n, k) one-hot matrix of the group (e.g. source) of each point.

    Returns
    -------
    slope : float
        Fitted slope.
    """
    return np.linalg.lstsq(np.column_stack([x, offsets]), y, rcond=None)[0][0]


def null_test(
    x: np.ndarray,
    y: np.ndarray,
    times: np.ndarray,
    sources: np.ndarray | None = None,
    nboot: int = 2000,
    nperm: int = 2000,
    gap: float = 600.0,
    seed: int = 0,
) -> dict[str, float]:
    """
    Test y (e.g. norm_cal) for a linear trend with x (e.g. pwv).

    The slope is fit with a free offset per source, and its error comes from a
    block bootstrap over planet passes (see group_passes): passes are resampled
    with replacement, keeping all obs of a pass together, since UFMs observing
    the same pass share its PWV, elevation, planet model and pointing. Spearman's
    rank correlation is a robustness check against outliers; its p value is
    likewise pass-aware, from a permutation test that shuffles the pass-mean x
    among passes (so the obs of a pass always move together).

    Parameters
    ----------
    x : np.ndarray
        Variable tested against, one value per obs.
    y : np.ndarray
        Values tested for a trend, one per obs.
    times : np.ndarray
        Obs start times (unix seconds), used to group obs into passes.
    sources : np.ndarray | None, default None
        Source (planet) of each obs; each gets its own offset. One common offset
        if None.
    nboot : int, default 2000
        Number of bootstrap resamples.
    nperm : int, default 2000
        Number of pass permutations for the Spearman p value.
    gap : float, default 600.0
        Pass grouping gap in seconds, see group_passes.
    seed : int, default 0
        Seed of the bootstrap and permutation random generator.

    Returns
    -------
    result : dict[str, float]
        n (obs), npass (passes), slope, slope_err (block bootstrap), z
        (slope / slope_err), effect (slope times the 16-84% range of x, i.e. the
        change in y across the typical range of x), spearman_rho (of y vs the
        pass-mean x) and spearman_p (two-sided, from the pass permutations).
        Obs with non-finite x or y are dropped first.
    """
    x, y, times = (np.asarray(a, dtype=float) for a in (x, y, times))
    sources = np.zeros(len(x)) if sources is None else np.asarray(sources)
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(times)
    x, y, times, sources = x[good], y[good], times[good], sources[good]
    offsets = pd.get_dummies(sources, dtype=float).to_numpy()
    slope = _slope(x, y, offsets)

    passes = group_passes(times, gap)
    rng = np.random.default_rng(seed)
    boot = block_bootstrap(
        lambda idx: _slope(x[idx], y[idx], offsets[idx]), passes, nboot, rng
    )
    slope_err = float(np.std(boot))

    # Spearman vs the pass-mean x, with the null from shuffling it among passes
    npass = passes.max() + 1
    xbar = np.bincount(passes, weights=x) / np.bincount(passes)
    rho = stats.spearmanr(xbar[passes], y)[0]
    perm = [
        stats.spearmanr(xbar[rng.permutation(npass)][passes], y)[0]
        for _ in range(nperm)
    ]
    p = (1 + np.sum(np.abs(perm) >= abs(rho))) / (1 + nperm)
    return {
        "n": len(x),
        "npass": int(npass),
        "slope": float(slope),
        "slope_err": slope_err,
        "z": slope / slope_err,
        "effect": slope * float(np.diff(np.percentile(x, [16, 84]))[0]),
        "spearman_rho": float(rho),
        "spearman_p": float(p),
    }


def planet_abscals(
    result_dict: dict,
    statistic: Callable[[np.ndarray], float] = np.median,
    nboot: int = 2000,
    min_passes: int = 5,
    gap: float = 600.0,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Summarize norm_cal per band and planet, with block bootstrap errors.

    Parameters
    ----------
    result_dict : dict
        Results by [ufm][freq] with norm_cal, see normalize_abscals.
    statistic : Callable[[np.ndarray], float], default np.median
        Central value of the norm_cals of one band and planet.
    nboot : int, default 2000
        Number of bootstrap resamples.
    min_passes : int, default 5
        Fewest passes for a bootstrap error; err is NaN below this, since the
        resamples of a few passes underestimate the spread (zero for one pass).
    gap : float, default 600.0
        Pass grouping gap in seconds, see group_passes.
    seed : int, default 0
        Seed of the bootstrap random generator.

    Returns
    -------
    table : pd.DataFrame
        Indexed by (band, source), with columns n (obs), npass (passes), value
        (statistic of norm_cal) and err (its block bootstrap std over passes).
    """
    rng = np.random.default_rng(seed)
    rows = {}
    for (band, source), d in norm_cal_df(result_dict).groupby(["band", "source"]):
        y = d.norm_cal.to_numpy()
        passes = group_passes(d.time.to_numpy(), gap)
        npass = int(passes.max() + 1)
        boot = block_bootstrap(lambda idx, y=y: statistic(y[idx]), passes, nboot, rng)
        rows[band, source] = {
            "n": len(y),
            "npass": npass,
            "value": float(statistic(y)),
            "err": float(np.std(boot)) if npass >= min_passes else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["band", "source"])


def compare_planets(table: pd.DataFrame) -> pd.DataFrame:
    """
    Difference of the per planet norm_cals for each pair of planets in a band.

    Different planets are observed in separate passes, so their errors are
    independent and add in quadrature.

    Parameters
    ----------
    table : pd.DataFrame
        Per band and planet norm_cals, see planet_abscals.

    Returns
    -------
    diffs : pd.DataFrame
        One row per band and planet pair (a, b), with columns band, a, b, n_a,
        n_b (obs of each planet), npass_a, npass_b (their passes), diff (value
        of a - value of b), err and z (diff / err); err and z are NaN if either
        planet has too few passes for an error.
    """
    rows = []
    for band, t in table.groupby(level="band"):
        t = t.droplevel("band")
        for i, a in enumerate(t.index):
            for b in t.index[i + 1 :]:
                diff = t.value[a] - t.value[b]
                err = np.hypot(t.err[a], t.err[b])
                counts = (t.n[a], t.n[b], t.npass[a], t.npass[b])
                rows.append((band, a, b, *counts, diff, err, diff / err))
    return pd.DataFrame(rows, columns=COMPARE_COLS)


def _to_unix(t: float | str | None, default: float) -> float:
    """
    Convert a time to unix seconds.

    Parameters
    ----------
    t : float | str | None
        Unix time, a date string parsed as UTC (e.g. "2025-09-01"), or None.
    default : float
        Value returned for None.

    Returns
    -------
    t : float
        Unix time in seconds.
    """
    if t is None:
        return default
    if isinstance(t, str):
        return pd.Timestamp(t, tz="UTC").timestamp()
    return float(t)


def restrict_time(
    result_dict: dict, start: float | str | None = None, stop: float | str | None = None
) -> dict:
    """
    Keep only the obs of a result_dict in [start, stop).

    Parameters
    ----------
    result_dict : dict
        Per obs results by [ufm][freq][field], see make_results_dict.
    start : float | str | None, default None
        Unix time or UTC date string of the first obs to keep; None for no limit.
    stop : float | str | None, default None
        Unix time or UTC date string to keep obs before; None for no limit.

    Returns
    -------
    restricted : dict
        New dictionary with the same structure; every per obs field (one entry
        per obs time) is cut, other fields are kept as is. UFM/band entries left
        without obs are dropped.
    """
    start, stop = _to_unix(start, -np.inf), _to_unix(stop, np.inf)
    restricted = {}
    for ufm, freqs in result_dict.items():
        for freq, entry in freqs.items():
            times = np.asarray(entry["time"], dtype=float)
            keep = (times >= start) & (times < stop)
            if not keep.any():
                continue
            restricted.setdefault(ufm, {})[freq] = {
                field: np.asarray(v)[keep]
                if np.ndim(v) == 1 and len(v) == len(times)
                else v
                for field, v in entry.items()
            }
    return restricted


def compare_planets_by_epoch(
    result_dict: dict, db_cals: dict[tuple[float, float], dict[str, float]], **kwargs
) -> pd.DataFrame:
    """
    Compare the per planet norm_cals within each abscal epoch, where each
    planet is normalized by the same database abscal (see compare_planets).

    Parameters
    ----------
    result_dict : dict
        Results by [ufm][freq] with norm_cal, see normalize_abscals.
    db_cals : dict[tuple[float, float], dict[str, float]]
        Epoch [start, stop) unix times -> database abscals, see read_db_cals.
    **kwargs
        Passed to planet_abscals.

    Returns
    -------
    diffs : pd.DataFrame
        compare_planets rows for every epoch with more than one planet in a band,
        with the epoch start and stop dates as the first columns.
    """
    tables = []
    for start, stop in list(db_cals):
        epoch = restrict_time(result_dict, start, stop)
        if not epoch:
            continue
        diffs = compare_planets(planet_abscals(epoch, **kwargs))
        dates = [
            # datetime, not pandas: open ended epochs stop past pandas' year 2262 limit
            datetime.fromtimestamp(t, UTC).date() if np.isfinite(t) else None
            for t in (start, stop)
        ]
        tables.append(diffs.assign(start=dates[0], stop=dates[1]))
    return pd.concat(tables, ignore_index=True)[["start", "stop", *COMPARE_COLS]]
