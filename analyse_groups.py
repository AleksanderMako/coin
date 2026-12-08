"""Can input, hidden and output weight deltas share one probability table? (CPU, saved fits)

Per fit, delta = weight - start (start rebuilt as in drift.py). Groups: input = net.0 weight,
hidden = net.1..9 weights, output = last_layer weight. Biases left out.
Size: std of each group's delta. Shape: delta / own std, rounded to a step of 1/8 std, i.e.
integers at a fixed relative precision. Pooled over fits, per group: empirical distribution of
those integers; KL(group || hidden) = extra bits per weight if the group is coded with the hidden table.
"""
import csv, math, sys
from collections import Counter
import numpy as np, torch
from drift import rebuild_start
from repair import load_run

runs = []
for f in ["runs/dec1/drift_b.csv", "runs/dec1/drift_c4.csv"]:
    seen = []
    for r in csv.DictReader(open(f)):
        if r["run"] not in seen: seen.append(r["run"])
    runs += seen

K = 8  # integers per std
G = ["input", "hidden", "output"]
z = {g: [] for g in G}; stds = {g: [] for g in G}; perfit = []
for run in runs:
    _, cfg, state, _, _, _ = load_run(run, "cpu")
    start = rebuild_start(cfg, run, "cpu")
    d = {k: (state[k] - start[k]).flatten().numpy() for k in state if k.endswith(".weight")}
    grp = {"input": d["net.0.linear.weight"],
           "hidden": np.concatenate([d[f"net.{i}.linear.weight"] for i in range(1, 10)]),
           "output": d["last_layer.linear.weight"]}
    row = {"run": run}
    for g in G:
        s = grp[g].std(); stds[g].append(s); z[g].append(grp[g] / s); row[g] = s
    perfit.append(row)

def dist(x):
    q = np.round(np.concatenate(x) * K).astype(int); c = Counter(q.tolist()); n = len(q)
    return {k: v / n for k, v in c.items()}, n, q

P = {g: dist(z[g]) for g in G}
def H(p): return -sum(v * math.log2(v) for v in p.values())
def CE(p, q, eps=1e-6):
    return -sum(v * math.log2(q.get(k, 0) + eps) for k, v in p.items())
def kurt(x): x = np.concatenate(x); return float(((x - x.mean()) ** 4).mean() / x.var() ** 2)

print(f"{len(runs)} fits; integers at step = std/{K}")
print("\nSize: std of the delta per group (median over fits, 10th..90th pct), and ratio to hidden")
for g in G:
    a = np.array(stds[g]); r = np.array([p[g] / p["hidden"] for p in perfit])
    print(f"  {g:6s}: std {np.median(a):.4f} [{np.percentile(a,10):.4f}..{np.percentile(a,90):.4f}]  "
          f"ratio to hidden {np.median(r):.3f} [{np.percentile(r,10):.3f}..{np.percentile(r,90):.3f}]")
print("\nShape after rescaling by own std (pooled over fits)")
for g in G:
    p, n, q = P[g]
    print(f"  {g:6s}: n {n:7d}  kurtosis {kurt(z[g]):5.2f} (Gaussian 3, Laplace 6)  "
          f"P(0) {p.get(0,0):.3f}  entropy {H(p):.2f} b/w  "
          f"extra bits if coded with hidden table {CE(p, P['hidden'][0]) - H(p):+.3f} b/w")
# same question per fit: input coded with that fit's hidden table vs the input's pooled shape
extra_in, extra_out = [], []
for i, run in enumerate(runs):
    hid, _, _ = dist([z["hidden"][i]])
    for g, acc in (("input", extra_in), ("output", extra_out)):
        q = np.round(z[g][i] * K).astype(int)
        own = P[g][0]
        acc.append(np.mean([-math.log2(hid.get(k, 0) + 1e-3) + math.log2(own.get(k, 1e-6)) for k in q]))
print("\nPer fit: extra bits/weight coding input/output with that fit's own hidden table (median, 10..90)")
for g, a in (("input", extra_in), ("output", extra_out)):
    a = np.array(a); print(f"  {g}: {np.median(a):+.3f} [{np.percentile(a,10):+.3f}..{np.percentile(a,90):+.3f}]")
np.save("/Users/aleksandermako/.claude/projects/-Users-aleksandermako-Desktop-master-thesis-topic/86aa7257-caaa-4782-bfa3-16de60965c62/tool-results/groups_z.npy",
        {g: np.concatenate(z[g]) for g in G}, allow_pickle=True)
