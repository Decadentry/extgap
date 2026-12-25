"""Command-line interface: ``extgap gap | auroc | meta | plan | simulate``."""

from __future__ import annotations

import argparse
import json
import math
import sys

import pandas as pd

from . import __version__
from .gaps import auroc_gap, proportion_gap
from .meta import meta_regression, random_effects
from .plan import n_ext_for_halfwidth, n_ext_for_power, power_proportion_gap
from .simulate import LiteratureConfig, simulate_literature, summarise_by_size


def _frac(s: str) -> tuple[int, int]:
    try:
        k, n = s.split("/")
        k, n = int(k), int(n)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected k/n, e.g. 180/200 (got {s!r})") from e
    if n <= 0 or not 0 <= k <= n:
        raise argparse.ArgumentTypeError(f"need 0 <= k <= n and n > 0 (got {s!r})")
    return k, n


def _prob(s: str) -> float:
    try:
        x = float(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"not a number: {s!r}") from e
    if not 0 < x < 1:
        raise argparse.ArgumentTypeError(f"must be strictly between 0 and 1 (got {s})")
    return x


def _posint(s: str) -> int:
    try:
        x = int(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"not an integer: {s!r}") from e
    if x < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1 (got {s})")
    return x


def _clean(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def _print(obj) -> None:
    print(json.dumps(_clean(obj), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="extgap", description="Internal-to-external performance gaps: estimate, pool, plan, simulate. Research and education use only.")
    p.add_argument("--version", action="version", version=f"extgap {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gap", help="gap for a proportion metric from counts")
    g.add_argument("--internal", type=_frac, required=True, help="k/n correct on the internal test set")
    g.add_argument("--external", type=_frac, required=True, help="k/n correct on the external test set")
    g.add_argument("--level", type=_prob, default=0.95)

    a = sub.add_parser("auroc", help="gap between two AUROCs (Hanley-McNeil)")
    a.add_argument("--internal", type=_prob, required=True)
    a.add_argument("--internal-pos", type=_posint, required=True)
    a.add_argument("--internal-neg", type=_posint, required=True)
    a.add_argument("--external", type=_prob, required=True)
    a.add_argument("--external-pos", type=_posint, required=True)
    a.add_argument("--external-neg", type=_posint, required=True)
    a.add_argument("--level", type=_prob, default=0.95)

    m = sub.add_parser("meta", help="random-effects pooling of gaps from a CSV")
    m.add_argument("csv", help="CSV with columns y and v (or k_int,n_int,k_ext,n_ext); optional column x for meta-regression")
    m.add_argument("--method", choices=["REML", "DL"], default="REML")
    m.add_argument("--no-hksj", action="store_true")

    pl = sub.add_parser("plan", help="external test size for a target precision or power")
    pl.add_argument("--p-int", type=_prob, required=True)
    pl.add_argument("--n-int", type=_posint, required=True)
    pl.add_argument("--p-ext", type=_prob, required=True)
    grp = pl.add_mutually_exclusive_group(required=True)
    grp.add_argument("--halfwidth", type=_prob, help="target half-width of the gap interval (e.g. 0.03)")
    grp.add_argument("--power", type=_prob, help="target power to detect the gap")
    grp.add_argument("--n-ext", type=_posint, help="report power for this external size")

    s = sub.add_parser("simulate", help="simulated literature with no (or a given) shift")
    s.add_argument("--studies", type=_posint, default=2000)
    s.add_argument("--k", type=_posint, default=1, help="configurations compared on the internal test set (max 1000)")
    s.add_argument("--rho", type=float, default=0.8)
    s.add_argument("--shift", type=float, default=0.0, help="true absolute drop in accuracy, between -0.5 and 0.5")
    s.add_argument("--pub-threshold", type=_prob, default=None)
    s.add_argument("--seed", type=int, default=0)
    return p


def _meta_from_csv(path: str, method: str, hksj: bool) -> dict:
    df = pd.read_csv(path)
    scale = "as given (y)"
    if {"y", "v"} <= set(df.columns):
        y, v = df["y"].to_numpy(float), df["v"].to_numpy(float)
    elif {"k_int", "n_int", "k_ext", "n_ext"} <= set(df.columns):
        gs = [proportion_gap(int(r.k_int), int(r.n_int), int(r.k_ext), int(r.n_ext)) for r in df.itertuples()]
        y = [g.logit_gap for g in gs]
        v = [g.logit_se**2 for g in gs]
        scale = "logit gap from counts"
    else:
        raise ValueError("CSV needs columns y,v or k_int,n_int,k_ext,n_ext")
    out = {"scale": scale, "random_effects": random_effects(y, v, method=method, hksj=hksj).to_dict()}
    if "x" in df.columns:
        if len(df) >= 3:
            out["meta_regression_on_x"] = meta_regression(y, v, df["x"].to_numpy(float))
        else:
            out["meta_regression_on_x"] = "skipped: needs at least three studies"
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "gap":
            _print(proportion_gap(*args.internal, *args.external, level=args.level).to_dict())
        elif args.cmd == "auroc":
            _print(auroc_gap(args.internal, args.internal_pos, args.internal_neg, args.external, args.external_pos, args.external_neg, level=args.level).to_dict())
        elif args.cmd == "meta":
            _print(_meta_from_csv(args.csv, args.method, not args.no_hksj))
        elif args.cmd == "plan":
            if args.halfwidth is not None:
                n = n_ext_for_halfwidth(args.p_int, args.n_int, args.p_ext, args.halfwidth)
                _print({"target_halfwidth": args.halfwidth, "n_ext": n, "note": None if n else "not reachable with this internal test set"})
            elif args.power is not None:
                n = n_ext_for_power(args.p_int, args.n_int, args.p_ext, args.power)
                _print({"target_power": args.power, "n_ext": n, "note": None if n else "not reachable with this internal test set"})
            else:
                _print({"n_ext": args.n_ext, "power": power_proportion_gap(args.p_int, args.n_int, args.p_ext, args.n_ext)})
        elif args.cmd == "simulate":
            if not 0 <= args.rho < 1:
                raise ValueError("--rho must be in [0, 1)")
            if args.k > 1000:
                raise ValueError("--k must be <= 1000")
            if not -0.5 <= args.shift <= 0.5:
                raise ValueError("--shift must be between -0.5 and 0.5")
            cfg = LiteratureConfig(n_studies=args.studies, k_configs=args.k, rho=args.rho, shift=args.shift, pub_threshold=args.pub_threshold, seed=args.seed)
            _print(summarise_by_size(simulate_literature(cfg)))
    except (ValueError, OSError, KeyError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        print(f"extgap: error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
