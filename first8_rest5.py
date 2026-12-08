"""First layer as an 8-bit per-row delta from its start, every other layer at a lower depth (default 5), CPU.

Schemes, dB lost against the exact fit (unclamped and clamped):
  good16       the good rule: first layer 16 bits plain, rest per row at `bits` (reference)
  first8       first layer 8-bit delta, rest per row at `bits`, plain
  first8_delta first layer 8-bit delta, rest per-row deltas at `bits`
  first8_rep   first layer 8-bit delta, rest re-solved and GPTQ-rounded at `bits`, plain
  first8_drep  first layer 8-bit delta, rest re-solved and GPTQ-rounded as deltas at `bits`
"Plain" rest is coded as a delta from zero, which is exactly the plain rounding.
Usage: python first8_rest5.py --bits 5 --out out.csv <run> ...
"""
import argparse
import csv
from collections import OrderedDict

import torch

from drift import rebuild_start
from repair import load_run, psnr_of, repair
from rounding import round_state

SCHEMES = ["good16", "first8", "first8_delta", "first8_rep", "first8_drep"]
COLUMNS = ["run", "dataset", "image", "optimizer", "init", "bits", "fp32", "fp32_clamped"] + SCHEMES + [s + "_clamped" for s in SCHEMES]


def rows_for(run, bits_list, first_bits=8):
    _, cfg, state, _, coords, feats = load_run(run, "cpu")
    start = rebuild_start(cfg, run, "cpu")
    first_only = OrderedDict((k, start[k] if k.startswith("net.0.") else torch.zeros_like(v)) for k, v in state.items())
    w0, w0i = cfg.get("w0", 30.0), cfg.get("w0_initial", 30.0)
    base = {c: psnr_of(state, coords, feats, c, w0, w0i) for c in (False, True)}
    out = []
    for bits in bits_list:
        sts = {
            "good16": round_state(state, bits, per_channel=True, first_bits=16),
            "first8": round_state(state, bits, per_channel=True, first_bits=first_bits, delta_from=first_only),
            "first8_delta": round_state(state, bits, per_channel=True, first_bits=first_bits, delta_from=start),
            "first8_rep": repair(state, coords, feats, bits, first_bits=first_bits, w0=w0, w0_initial=w0i, delta_from=first_only),
            "first8_drep": repair(state, coords, feats, bits, first_bits=first_bits, w0=w0, w0_initial=w0i, delta_from=start),
        }
        row = {"run": run, "dataset": cfg.get("dataset", "kodak"), "image": cfg.get("image"), "optimizer": cfg.get("optimizer"),
               "init": cfg.get("init", ""), "bits": bits, "fp32": base[False], "fp32_clamped": base[True]}
        for n, st in sts.items():
            row[n] = base[False] - psnr_of(st, coords, feats, False, w0, w0i)
            row[n + "_clamped"] = base[True] - psnr_of(st, coords, feats, True, w0, w0i)
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--bits", nargs="+", type=int, default=[5])
    p.add_argument("--first_bits", type=int, default=8)
    p.add_argument("--out", default="first8_rest5.csv")
    a = p.parse_args()
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for run in a.runs:
            for r in rows_for(run, a.bits, a.first_bits):
                w.writerow(r); f.flush()
                print(f"{run} {r['bits']}: " + " | ".join(f"{s} {r[s]:.2f}" for s in SCHEMES), flush=True)


if __name__ == "__main__":
    main()
