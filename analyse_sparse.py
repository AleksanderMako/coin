"""Phase 1 of the sparse-delta experiment: figures, table and the plan's decision rule.
Reads runs/sparse/<pod>/runs/sparse/sp1_*.json. Writes figures and tables to --out.
PSNR on the y-axes and in the rule is psnr_delta8: the clamped PSNR of the decoded 8-bit delta, i.e. what the coded file delivers.
Usage: python analyse_sparse.py --out ~/Desktop/master-thesis-topic/december1-presentation/sparse"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--out", default=os.path.expanduser("~/Desktop/master-thesis-topic/december1-presentation/sparse"))
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

runs = {}
for f in glob.glob("runs/sparse/*/runs/sparse/sp1_*.json"):
    m = re.match(r"sp1_im(\d+)_w(\d+)_(l1prox|l1|l2)_(.+)\.json", os.path.basename(f))
    im, w, pen, lam = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
    d = json.load(open(f))
    runs[(im, w, pen, float(lam))] = dict(d, lamstr=lam, path=f)
IMAGES = sorted({k[0] for k in runs})
WIDTHS = [28, 40, 56]
MARK = {28: "o", 40: "s", 56: "^"}
COL = {28: "#2a78d6", 40: "#eb6834", 56: "#9a9890"}
Y = "psnr_delta8"


def w28_curve(im, x):
    """Upper envelope of the width-28 points (all lam) in (est_bpp, psnr_delta8), linearly interpolated."""
    pts = sorted((r["est_bpp"], r[Y]) for (i, w, pen, lam), r in runs.items() if i == im and w == 28 and pen == "l1prox")
    env, best = [], -1e9
    for b, q in sorted(pts):  # keep points that improve on every cheaper one
        if q > best:
            env.append((b, q)); best = q
    xs, ys = zip(*env)
    if x < xs[0] or x > xs[-1]:  # no extrapolation: only compare where width 28 has a point on both sides
        return None
    return float(np.interp(x, xs, ys))


lines, verdict, pair_stats = [], {}, {}
for im in IMAGES:
    base = runs.get((im, 28, "l1prox", 0.0))
    for xkey, fname in (("est_bpp", "est"), ("raw8_bpp", "raw8")):
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        for w in WIDTHS:
            pts = sorted([(lam, r) for (i, ww, pen, lam), r in runs.items() if i == im and ww == w and pen == "l1prox"])
            if not pts:
                continue
            xs = [r[xkey] for _, r in pts]; ys = [r[Y] for _, r in pts]
            ax.plot(xs, ys, "-", color=COL[w], lw=0.8, alpha=0.6)
            ax.scatter(xs, ys, marker=MARK[w], color=COL[w], s=36, label=f"width {w}, l1prox", zorder=3)
            for (lam, r), x, y in zip(pts, xs, ys):
                ax.annotate(r["lamstr"], (x, y), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color=COL[w])
        ctrl = [(lam, r) for (i, ww, pen, lam), r in runs.items() if i == im and pen in ("l1", "l2")]
        for lam, r in ctrl:
            ax.scatter(r[xkey], r[Y], marker="x", color="#9a9890", s=36, zorder=3)
            ax.annotate(f"l1 {r['lamstr']} (w40)", (r[xkey], r[Y]), textcoords="offset points", xytext=(4, -9), fontsize=6.5)
        if base:
            ax.scatter(base[xkey], base[Y], s=180, facecolors="none", edgecolors="k", lw=1.2, zorder=4, label="baseline (28 wide, lam 0)")
            ax.axhline(base[Y], color="k", lw=0.5, ls=":"); ax.axvline(base[xkey], color="k", lw=0.5, ls=":")
        ax.set_xlabel({"est": "estimated bits per pixel (entropy-coded 8-bit delta)", "raw8": "bits per pixel at 8 bits per parameter"}[fname])
        ax.set_ylabel("PSNR of the decoded 8-bit delta (dB)")
        ax.legend(fontsize=7, loc="lower right", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, f"phase1_im{im}_psnr_vs_{fname}_bpp.png"), dpi=200); plt.close(fig)
    if not base:
        continue
    hits = []
    for (i, w, pen, lam), r in runs.items():
        if i != im or w == 28 or lam == 0 or pen != "l1prox":
            continue
        dq, rb = r[Y] - base[Y], r["est_bpp"] / base["est_bpp"]
        a = dq >= 0.3 and rb <= 1.0
        b = dq >= -0.1 and rb <= 0.8
        g = w28_curve(im, r["est_bpp"])
        pair_stats.setdefault((w, lam), []).append(dict(im=im, dq=dq, rb=rb, ok=a or b, gain=None if g is None else r[Y] - g))
        if a or b:
            hits.append(f"w{w} lam {r['lamstr']} ({dq:+.2f} dB at {rb:.2f}x baseline est_bpp, {'+0.3 dB rule' if a else '0.8x rule'})")
    verdict[im] = hits

# table
rows = ["| image | width | penalty | lam | final_psnr | psnr_good8 | psnr_delta8 | zero frac | bits/weight | est_bpp | raw8_bpp | lzma_bpp | ms/step |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k in sorted(runs):
    r = runs[k]
    rows.append(f"| {k[0]} | {k[1]} | {k[2]} | {r['lamstr']} | {r['final_psnr']:.2f} | {r['psnr_good8']:.2f} | {r['psnr_delta8']:.2f} | "
                f"{r['delta_zero_fraction']:.3f} | {r['entropy_bits_per_weight']:.2f} | {r['est_bpp']:.4f} | {r['raw8_bpp']:.4f} | "
                f"{r['lzma_bpp']:.4f} | {r['ms_per_step']:.1f} |")
out = ["# Phase 1 table", "", f"{len(runs)} runs.", ""] + rows + ["", "# Decision rule per image", ""]
n_hope = 0
for im in IMAGES:
    h = verdict.get(im, [])
    n_hope += bool(h)
    out.append(f"- image {im}: {'HOPE: ' + '; '.join(sorted(h)) if h else 'no (width, lam) with width > 28 and lam > 0 passes'}")
out += ["", f"Images with hope: {n_hope} of {len(IMAGES)}. Verdict: {'HOPE (>= 2 of 3)' if n_hope >= 2 else 'STOP'}", "",
        "# Pairs (width > 28, lam > 0, l1prox) across images", "",
        "| width | lam | images passing | mean dB vs baseline | mean est_bpp ratio | mean gain over width-28 envelope at same est_bpp |", "|---|---|---|---|---|---|"]
ranked = []
for (w, lam), st in sorted(pair_stats.items()):
    gains = [s["gain"] for s in st if s["gain"] is not None]
    mg = float(np.mean(gains)) if gains else float("nan")
    npass = sum(s["ok"] for s in st)
    ranked.append((npass, mg, w, lam))
    out.append(f"| {w} | {lam:g} | {npass}/{len(st)} | {np.mean([s['dq'] for s in st]):+.3f} | {np.mean([s['rb'] for s in st]):.3f} | {mg:+.3f} (n={len(gains)}) |")
ranked.sort(key=lambda t: (-t[0], -(t[1] if t[1] == t[1] else -1e9)))
out += ["", "Best two pairs (most images passing, then mean envelope gain): " + ", ".join(f"w{w} lam {lam:g} ({n} images, {g:+.3f} dB)" for n, g, w, lam in ranked[:2])]
ms = {}
for (im, w, pen, lam), r in runs.items():
    ms.setdefault((w, pen if lam else "lam0"), []).append(r["ms_per_step"])
out += ["", "# ms per step (A40, half crop)", ""] + [f"- width {w}, {k}: median {np.median(v):.1f} ms (n={len(v)}, {min(v):.1f}-{max(v):.1f})" for (w, k), v in sorted(ms.items())]
open(os.path.join(args.out, "phase1_tables.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out[-25:]))
