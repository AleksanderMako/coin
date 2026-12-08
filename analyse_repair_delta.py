"""Summarise repair_delta.py output: mean dB lost per arm and bit depth under the four schemes,
how often the combination wins, and whether 6-bit combined beats 8-bit good rule.
Usage: python analyse_repair_delta.py runs/dec1/repair_delta_shard*.csv [--md out.md]"""
import argparse
import csv
import glob
import os
import statistics as st
from collections import defaultdict

SCHEMES = ["good", "repair", "delta", "delta_repair"]


def arm_of(r):
    if r["dataset"] == "div2k":
        return "DIV2K warm L-BFGS"
    init = os.path.basename(r["init"]).replace(".pt", "") if r["init"] else ""
    tag = os.path.basename(r["run"])
    name = tag.split("_s")[0].replace("d1_", "")
    return f"{name}" + (f" ({init})" if init else "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csvs", nargs="*")
    p.add_argument("--md", default="")
    a = p.parse_args()
    files = a.csvs or sorted(glob.glob("runs/dec1/repair_delta_shard*.csv"))
    rows = [r for f in files for r in csv.DictReader(open(f))]
    for r in rows:
        r["bits"] = int(r["bits"])
        for s in SCHEMES:
            r[s] = float(r[s])
    out = []
    out.append(f"{len({r['run'] for r in rows})} fits, {len(rows)} rows\n")
    out.append("## Mean dB lost per arm (unclamped), per bit depth\n")
    out.append("| arm | n | bits | good | repair | delta | delta_repair | combo < repair | combo < delta | combo / good |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in rows:
        by[(arm_of(r), r["bits"])].append(r)
    arms = sorted({k[0] for k in by})
    for arm in arms:
        for bits in (8, 6, 5):
            g = by.get((arm, bits), [])
            if not g:
                continue
            m = {s: st.mean(r[s] for r in g) for s in SCHEMES}
            w1 = sum(r["delta_repair"] < r["repair"] for r in g)
            w2 = sum(r["delta_repair"] < r["delta"] for r in g)
            ratio = st.median(r["delta_repair"] / r["good"] for r in g if r["good"] > 0)
            out.append(f"| {arm} | {len(g)} | {bits} | {m['good']:.3f} | {m['repair']:.3f} | {m['delta']:.3f} | "
                       f"**{m['delta_repair']:.3f}** | {w1}/{len(g)} | {w2}/{len(g)} | {ratio:.2f} |")
    out.append("\n## All fits pooled\n")
    out.append("| bits | good | repair | delta | delta_repair | combo wins over both | worst combo | fits with combo > 0.5 dB |")
    out.append("|---|---|---|---|---|---|---|---|")
    for bits in (8, 6, 5):
        g = [r for r in rows if r["bits"] == bits]
        m = {s: st.mean(r[s] for r in g) for s in SCHEMES}
        w = sum(r["delta_repair"] < min(r["repair"], r["delta"]) for r in g)
        worst = max(g, key=lambda r: r["delta_repair"])
        over = sum(r["delta_repair"] > 0.5 for r in g)
        out.append(f"| {bits} | {m['good']:.3f} | {m['repair']:.3f} | {m['delta']:.3f} | **{m['delta_repair']:.3f}** | "
                   f"{w}/{len(g)} | {worst['delta_repair']:.2f} ({os.path.basename(worst['run'])}) | {over}/{len(g)} |")
    out.append("\n## 6-bit combined against 8-bit good rule, per fit\n")
    g8 = {r["run"]: r for r in rows if r["bits"] == 8}
    g6 = {r["run"]: r for r in rows if r["bits"] == 6}
    g5 = {r["run"]: r for r in rows if r["bits"] == 5}
    runs = sorted(set(g8) & set(g6))
    win6 = sum(g6[k]["delta_repair"] <= g8[k]["good"] for k in runs)
    win5 = sum(g5[k]["delta_repair"] <= g8[k]["good"] for k in runs if k in g5)
    out.append(f"- 6-bit delta_repair loses no more than 8-bit good rule on {win6} of {len(runs)} fits")
    out.append(f"- 5-bit delta_repair loses no more than 8-bit good rule on {win5} of {len(runs)} fits")
    out.append("\n## Kodak per image at 6 bits (mean over arms and seeds), delta_repair\n")
    byimg = defaultdict(list)
    for r in rows:
        if r["bits"] == 6 and r["dataset"] == "kodak":
            byimg[int(r["image"])].append(r)
    out.append("| image | n | good | repair | delta | delta_repair |")
    out.append("|---|---|---|---|---|---|")
    for im in sorted(byimg):
        g = byimg[im]
        out.append(f"| {im} | {len(g)} | " + " | ".join(f"{st.mean(r[s] for r in g):.2f}" for s in SCHEMES) + " |")
    text = "\n".join(out)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")


if __name__ == "__main__":
    main()
