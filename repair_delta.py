"""Delta coding and the layer-wise repair, alone and combined, on saved fits (CPU).

Per run and bit depth, dB lost (unclamped and clamped) under four schemes of the same decoder:
  good          per row at `bits`, first layer at 16 bits (the good rule)
  repair        re-solve + GPTQ on the weights, first layer at 16 bits (repair.py as of 2026-11-08)
  delta         every tensor a per-row delta from the fit's start at `bits` (delta8_all generalised)
  delta_repair  first layer a per-row delta at `bits`; the rest re-solved and GPTQ-rounded as a delta
The start is rebuilt as in drift.py (the init file, or the seed's random initialisation).

Usage: python repair_delta.py --bits 8 6 5 --out out.csv <run> ...
"""
import argparse
import csv
import time

import torch

from drift import rebuild_start
from repair import load_run, psnr_of, repair
from rounding import round_state

COLUMNS = ["run", "dataset", "image", "optimizer", "seed", "init", "bits", "fp32", "fp32_clamped",
           "good", "repair", "delta", "delta_repair",
           "good_clamped", "repair_clamped", "delta_clamped", "delta_repair_clamped",
           "repair_seconds", "delta_repair_seconds"]


def rows_for(run, bits_list, lam, damp, init_dirs=()):
    _, cfg, state, _, coords, feats = load_run(run, "cpu")
    start = rebuild_start(cfg, run, "cpu", init_dirs)
    w0, w0i = cfg.get("w0", 30.0), cfg.get("w0_initial", 30.0)
    base = {c: psnr_of(state, coords, feats, c, w0, w0i) for c in (False, True)}
    meta = {"run": run, "dataset": cfg.get("dataset", "kodak"), "image": cfg.get("image"),
            "optimizer": cfg.get("optimizer"), "seed": cfg.get("seed", 0), "init": cfg.get("init", "")}
    out = []
    for bits in bits_list:
        row = dict(meta, bits=bits, fp32=base[False], fp32_clamped=base[True])
        states = {"good": round_state(state, bits, per_channel=True, first_bits=16)}
        t0 = time.perf_counter()
        states["repair"] = repair(state, coords, feats, bits, lam=lam, damp=damp, first_bits=16, w0=w0, w0_initial=w0i)
        row["repair_seconds"] = time.perf_counter() - t0
        states["delta"] = round_state(state, bits, per_channel=True, delta_from=start)
        t0 = time.perf_counter()
        states["delta_repair"] = repair(state, coords, feats, bits, lam=lam, damp=damp, w0=w0, w0_initial=w0i, delta_from=start)
        row["delta_repair_seconds"] = time.perf_counter() - t0
        for name, st in states.items():
            row[name] = base[False] - psnr_of(st, coords, feats, False, w0, w0i)
            row[name + "_clamped"] = base[True] - psnr_of(st, coords, feats, True, w0, w0i)
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--bits", nargs="+", type=int, default=[8, 6, 5])
    p.add_argument("--out", default="repair_delta.csv")
    p.add_argument("--lam", type=float, default=1e-2)
    p.add_argument("--damp", type=float, default=1e-2)
    p.add_argument("--init_dir", nargs="*", default=[])
    args = p.parse_args()
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for run in args.runs:
            rows = rows_for(run, args.bits, args.lam, args.damp, args.init_dir)
            w.writerows(rows)
            f.flush()
            for r in rows:
                print(f"{run} {r['bits']} bits: good {r['good']:.3f} | repair {r['repair']:.3f} | delta {r['delta']:.3f} "
                      f"| delta_repair {r['delta_repair']:.3f}  ({r['delta_repair_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
