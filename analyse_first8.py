"""Summarise first8_rest5.py output, with the 5- and 6-bit columns of repair_delta.py for reference."""
import csv, glob, statistics as st
from analyse_repair_delta import arm_of
S = ["good16", "first8", "first8_delta", "first8_rep", "first8_drep"]
rows = [r for f in sorted(glob.glob("runs/dec1/first8_rest5_shard*.csv")) for r in csv.DictReader(open(f))]
old = {}
for f in sorted(glob.glob("runs/dec1/repair_delta_shard*.csv")):
    for r in csv.DictReader(open(f)):
        old[(r["run"], int(r["bits"]))] = r
for r in rows:
    for s in S: r[s] = float(r[s])
    o5, o6 = old[(r["run"], 5)], old[(r["run"], 6)]
    r["all5_drep"] = float(o5["delta_repair"]); r["good6"] = float(o6["good"]); r["drep6"] = float(o6["delta_repair"])
cols = S + ["all5_drep", "good6", "drep6"]
print(f"{len(rows)} fits. Mean dB lost; rest at 5 bits unless named\n")
print("| arm | n | " + " | ".join(cols) + " |"); print("|---|---|" + "---|" * len(cols))
arms = sorted({arm_of(r) for r in rows})
for a in arms + ["ALL"]:
    g = rows if a == "ALL" else [r for r in rows if arm_of(r) == a]
    print(f"| {a} | {len(g)} | " + " | ".join(f"{st.mean(r[c] for r in g):.2f}" for c in cols) + " |")
n = len(rows)
print(f"\nfirst8_drep beats all-5-bit delta+repair on {sum(r['first8_drep'] < r['all5_drep'] for r in rows)}/{n}; "
      f"median gain {st.median(r['all5_drep'] - r['first8_drep'] for r in rows):.2f} dB")
print(f"first8 vs good16 (first layer 8-bit delta vs 16-bit plain): median diff {st.median(r['first8'] - r['good16'] for r in rows):+.3f} dB, max {max(r['first8'] - r['good16'] for r in rows):+.3f}")
print(f"first8_drep (5 bits) <= good rule at 6 bits on {sum(r['first8_drep'] <= r['good6'] for r in rows)}/{n}")
for T in (1, 2, 3):
    print(f"first8_drep under {T} dB: {sum(r['first8_drep'] <= T for r in rows)}/{n}   (all-5 delta+repair: {sum(r['all5_drep'] <= T for r in rows)}/{n})")
