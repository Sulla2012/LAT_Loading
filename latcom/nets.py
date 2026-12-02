"""Compute array NETs (and NEPs) for CMB observations using the latest abscals."""

import argparse as ap
import glob
import multiprocessing
import os
from functools import partial

import dill as pk
from sotodlib import core

import latcom.utils.net_utils as nu
from latcom.utils.common import (
    REPO_DIR,
    add_time_args,
    date_str,
    get_obs_pwv,
    save_pickle,
)


def _make_parser() -> ap.ArgumentParser:
    """
    Make the argument parser.

    Returns
    -------
    parser : ap.ArgumentParser
        The parser.
    """
    parser = ap.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ctx",
        "-c",
        default=str(nu.PREPROC_CTX),
        help="Path to context file used to query observations",
    )
    parser.add_argument(
        "--abscal_dir",
        "-a",
        default=str(REPO_DIR / "abscals"),
        help="Directory containing abscal results_*.pk; the most recent is used",
    )
    parser.add_argument(
        "--outdir",
        "-o",
        default=str(REPO_DIR / "nets"),
        help="Directory to save results to",
    )
    add_time_args(parser, start="2025-04-01", end="2027-01-01")
    return parser


def main() -> None:
    """Compute NETs for all CMB observations in the time range and save them."""
    args = _make_parser().parse_args()

    result_path = max(
        glob.glob(os.path.join(args.abscal_dir, "results_*.pk")), key=os.path.getmtime
    )
    with open(result_path, "rb") as f:
        result_dict = pk.load(f)

    obs_ctx_list = nu.get_obs_ctx_list(core.Context(args.ctx), args.start, args.end)
    pwv = get_obs_pwv(obs_id for obs_id, _ in obs_ctx_list)
    driver_func = partial(nu.get_nets, abscal_list=list(result_dict.keys()), pwv=pwv)
    with multiprocessing.Pool() as pool:
        results = pool.map(driver_func, obs_ctx_list)

    # Tagged with the time range, so runs over different ranges (e.g. parallel
    # jobs, see net_utils.merge_results) don't overwrite each other
    span = f"{args.start:%Y%m%d}_{args.end:%Y%m%d}"
    save_pickle(
        nu.parse_results(results, nu.NET_FIELDS),
        os.path.join(args.outdir, f"nets_{date_str()}_{span}.pk"),
    )


if __name__ == "__main__":
    main()
