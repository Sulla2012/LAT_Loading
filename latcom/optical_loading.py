"""Collect IV p_sats, PWVs, elevations and FPA temps per UFM to measure optical loading."""

import argparse as ap
import multiprocessing
import os
from functools import partial

from sotodlib import core

from latcom.utils.common import (
    CTX_DIR,
    REPO_DIR,
    add_time_args,
    ot_from_ufm,
    save_pickle,
)
from latcom.utils.optical_loading_utils import UXM_dict, get_all_iv_data

# OTs whose UFMs are skipped: both i1 100 mK RTDs have read open (~900 K) since
# March 2026, so get_fpa_temps is NaN and no Lopt can be computed.
SKIP_OTS = ("i1",)
# Number of obs per UFM processed with --debug.
DEBUG_NOBS = 2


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
        default=str(CTX_DIR / "smurf_detsets_local.yaml"),
        help="Path to context file",
    )
    parser.add_argument(
        "--outdir",
        "-o",
        default=str(REPO_DIR / "ivs"),
        help="Directory to save results to",
    )
    add_time_args(parser, start="2026-06-01", end="2026-12-01")
    parser.add_argument(
        "--ufms",
        "-u",
        nargs="+",
        default=None,
        help="UFMs to process, e.g. ones without UXM measurements (default: every"
        " UFM in UXM_dict). Their IVs can be compared without the dark parameters.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=f"Quick test: {DEBUG_NOBS} obs per UFM, saved under <outdir>/debug",
    )
    return parser


def main() -> None:
    """Collect IV data for the requested UFMs (default: those with UXM measurements)
    and save one file per UFM."""
    args = _make_parser().parse_args()
    if args.debug:
        args.outdir = os.path.join(args.outdir, "debug")

    ctx = core.Context(args.ctx)
    candidates = args.ufms or [
        ufm for ufm, value in UXM_dict["low"].items() if value is not None
    ]
    ufms = [ufm for ufm in candidates if ot_from_ufm(ufm) not in SKIP_OTS]
    obs_lists = [
        ctx.obsdb.query(
            f"{args.end.timestamp()} > timestamp and timestamp > {args.start.timestamp()}"
            f" and type=='oper' and subtype=='iv' and stream_ids_list == 'ufm_{ufm}'"
        )[: DEBUG_NOBS if args.debug else None]
        for ufm in ufms
    ]

    with multiprocessing.Pool() as pool:
        results = pool.map(partial(get_all_iv_data, ctx_path=args.ctx), obs_lists)

    for ufm, iv_dict in zip(ufms, results):
        if iv_dict is not None:
            save_pickle(iv_dict, os.path.join(args.outdir, f"ivs_{ufm}.pk"))


if __name__ == "__main__":
    main()
