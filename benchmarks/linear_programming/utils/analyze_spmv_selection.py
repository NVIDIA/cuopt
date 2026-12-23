# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarise solve_LP logs of the runtime SpMV selection with and without the packed backends.

Run solve_LP twice per instance with a config file each (spmv_selection = true in both,
spmv_selection_packed = true in one) and keep the logs as <instance>__<arm>.log, for example
bdry2__on.log and bdry2__off.log; the selection must log at INFO level (the default). Then:

    analyze_spmv_selection.py LOG_DIR [--on on] [--off off]

For every instance it reports which packed format the matrix qualified for (signed_packed,
dict_shared, dict_global or none), the selector's own per-call timings of the packed call against
the cuSPARSE candidates, the steady-state time per PDHG iteration and the whole solve time of both
arms, and geometric means over the sides and instances by class.
"""

import argparse
import glob
import math
import os
import re
import sys

SIDES = ("A^T", "A")


def geomean(values):
    values = [v for v in values if v and v > 0]
    return (
        math.exp(sum(math.log(v) for v in values) / len(values))
        if values
        else float("nan")
    )


def parse_log(path):
    with open(path, errors="replace") as f:
        text = f.read()
    result = {"sides": {}}
    m = re.search(
        r"Status: (.+?)\s{2,}Objective: (\S+)\s+Iterations: (\d+)\s+Time: ([\d.]+)s",
        text,
    )
    if m:
        result.update(status=m[1], iters=int(m[3]), time=float(m[4]))
    # steady-state rate: first to last progress line, so setup and selection are excluded
    points = [
        (int(a), float(b))
        for a, b in re.findall(
            r"^\s+(\d+) [+-]\S+ [+-]\S+\s+\S+\s+\S+\s+\S+\s+([\d.]+)s",
            text,
            re.M,
        )
        if int(a) > 0
    ]
    if len(points) >= 2 and points[-1][0] > points[0][0]:
        result["us_per_iter"] = (
            (points[-1][1] - points[0][1])
            / (points[-1][0] - points[0][0])
            * 1e6
        )
    for side in SIDES:
        info = {}
        m = re.search(
            r"SpMV selection \(%s\): packed (\w+), (\d+) distinct values"
            % re.escape(side),
            text,
        )
        if m:
            info.update(kind=m[1], distinct=int(m[2]))
        m = re.search(
            r"SpMV selection %s: nnz=(\d+) K=\d+ us:(.*?) -> (\S+) \("
            % re.escape(side),
            text,
        )
        if m:
            info["pick"] = m[3]
            info["cand"] = {
                k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", m[2])
            }
        result["sides"][side] = info
    return result


def instance_class(run):
    kinds = [run["sides"][s].get("kind") for s in SIDES]
    for kind in ("signed_packed", "dict_shared", "dict_global"):
        if kind in kinds:
            return kind
    return "not eligible"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log_dir")
    ap.add_argument(
        "--on", default="on", help="arm name with the packed candidates"
    )
    ap.add_argument("--off", default="off", help="arm name without them")
    args = ap.parse_args()

    runs = {}
    for path in glob.glob(os.path.join(args.log_dir, "*.log")):
        parts = os.path.basename(path)[: -len(".log")].split("__")
        if len(parts) < 2:
            continue
        runs.setdefault(parts[0], {})[parts[1]] = parse_log(path)

    print(
        "| instance | class | side | packed us | default us | best cuSPARSE us | taken |"
    )
    print("|---|---|---|---|---|---|---|")
    sides_out = []
    for inst, arms in sorted(runs.items()):
        on = arms.get(args.on)
        if not on:
            continue
        for side in SIDES:
            info = on["sides"][side]
            cand = info.get("cand")
            if "kind" not in info or not cand:
                continue
            packed = [v for k, v in cand.items() if k.startswith("packed")]
            others = [v for k, v in cand.items() if not k.startswith("packed")]
            if not packed or not others:
                continue
            row = dict(
                kind=info["kind"],
                packed=packed[0],
                default=others[0],
                best=min(others),
                taken=info["pick"].startswith("packed"),
            )
            sides_out.append(row)
            print(
                "| %s | %s | %s | %.2f | %.2f | %.2f | %s |"
                % (
                    inst,
                    row["kind"],
                    side,
                    row["packed"],
                    row["default"],
                    row["best"],
                    "yes" if row["taken"] else "no",
                )
            )

    print(
        "\n| class | sides | vs default call | vs best cuSPARSE | packed wins | taken |"
    )
    print("|---|---|---|---|---|---|")
    for kind in (None, "signed_packed", "dict_shared", "dict_global"):
        sel = [r for r in sides_out if kind is None or r["kind"] == kind]
        if sel:
            print(
                "| %s | %d | %.3f | %.3f | %d | %d |"
                % (
                    kind or "all eligible",
                    len(sel),
                    geomean([r["default"] / r["packed"] for r in sel]),
                    geomean([r["best"] / r["packed"] for r in sel]),
                    sum(r["best"] / r["packed"] > 1 for r in sel),
                    sum(r["taken"] for r in sel),
                )
            )

    print(
        "\n| instance | class | us/iter on | us/iter off | per iteration | solve s on | solve s off |"
    )
    print("|---|---|---|---|---|---|---|")
    per_iter, per_solve = [], []
    for inst, arms in sorted(runs.items()):
        on, off = arms.get(args.on), arms.get(args.off)
        if not on or not off:
            continue
        ratio = ""
        if on.get("us_per_iter") and off.get("us_per_iter"):
            per_iter.append(off["us_per_iter"] / on["us_per_iter"])
            ratio = "%.3f" % per_iter[-1]
        if (
            on.get("status") == "Optimal"
            and off.get("status") == "Optimal"
            and on.get("time")
            and off.get("time")
        ):
            per_solve.append(off["time"] / on["time"])
        print(
            "| %s | %s | %s | %s | %s | %s | %s |"
            % (
                inst,
                instance_class(on),
                "%.2f" % on["us_per_iter"] if on.get("us_per_iter") else "",
                "%.2f" % off["us_per_iter"] if off.get("us_per_iter") else "",
                ratio,
                "%.3f" % on["time"] if on.get("time") else "",
                "%.3f" % off["time"] if off.get("time") else "",
            )
        )
    print(
        "\nGeometric mean speedup (off / on): per iteration %.4f over %d instances, "
        "whole solve %.4f over %d Optimal pairs."
        % (
            geomean(per_iter),
            len(per_iter),
            geomean(per_solve),
            len(per_solve),
        )
    )


if __name__ == "__main__":
    sys.exit(main())
