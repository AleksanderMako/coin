"""Black-box tests of sparse_delta.py against experiment-plan-2026-11-30-sparse-delta.md, "Interface".

Run from the repository root:  .venv/bin/python test_sparse_delta.py [T1 T3 ...]
CPU only, kodak crop 8 (96 x 64 pixels), a few hundred steps. Outputs go to runs/sparse_test/.
sparse_delta.py is exercised only through its command line and its output files.
"""
import csv
import json
import lzma
import math
import os
import re
import shlex
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
OUT = os.path.join("runs", "sparse_test")
DEC1_RUN = "runs/dec1/d1-b1/runs/d1_adam50k_s0_im1"
RESULTS = []
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="")


def run(cmd, check=True):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=ENV)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p, time.time() - t0


def report(name, ok, msg):
    RESULTS.append((name, ok, msg))
    print(f"{name}: {'PASS' if ok else 'FAIL'}  {msg}", flush=True)


def fit(tag, lam=0.0, penalty="l1prox", iters=300, width=28, layers=10, image=1, crop=8, seed=0, extra=(), reuse=True):
    base = os.path.join(OUT, tag)
    if not (reuse and os.path.exists(base + ".json") and os.path.exists(base + ".codec.pt")):
        run([PY, "sparse_delta.py", "fit", "--dataset", "kodak", "--image", str(image), "--crop", str(crop),
             "--layer_size", str(width), "--num_layers", str(layers), "--seed", str(seed),
             "--num_iters", str(iters), "--lr", "2e-4", "--lam", str(lam), "--penalty", penalty,
             "--out", OUT, "--tag", tag, *extra])
    with open(base + ".json") as f:
        return json.load(f), base


def load_codec(base):
    return torch.load(base + ".codec.pt", map_location="cpu", weights_only=False)


def all_tensors(obj, path=""):
    if torch.is_tensor(obj):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from all_tensors(v, f"{path}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from all_tensors(v, f"{path}/{i}")


def siren_params(width, layers):
    """Count parameters of the model exactly as experiment.py builds it."""
    from siren import Siren
    m = Siren(dim_in=2, dim_hidden=width, dim_out=3, num_layers=layers, final_activation=torch.nn.Identity(),
              w0_initial=30.0, w0=30.0)
    return sum(p.numel() for p in m.parameters())


def entropy(t):
    _, counts = torch.unique(t.flatten().to(torch.int16), return_counts=True)
    p = counts.double() / counts.sum()
    return float(-(p * p.log2()).sum())


# ---------------------------------------------------------------- tests

def t1():
    """lam 0 equals experiment.py --optimizer adam."""
    j, _ = fit("t1_lam0", lam=0.0, iters=300)
    ref = os.path.join(OUT, "t1_ref")
    if not os.path.exists(ref + ".json"):
        run([PY, "experiment.py", "--dataset", "kodak", "--image", "1", "--crop", "8", "--optimizer", "adam",
             "--num_iters", "300", "--lr", "2e-4", "--layer_size", "28", "--num_layers", "10", "--seed", "0",
             "--out", OUT, "--tag", "t1_ref"])
    r = json.load(open(ref + ".json"))
    d = abs(j["final_psnr"] - r["final_psnr"])
    report("T1 lam0 == experiment.py", d <= 0.01,
           f"sparse {j['final_psnr']:.6f} vs ref {r['final_psnr']:.6f}, |diff| {d:.2e} dB (tol 0.01); "
           f"params {j['params']} vs {r['params']}")
    # extra: same saved weights?
    a = torch.load(os.path.join(OUT, "t1_lam0.pt"), map_location="cpu")
    b = torch.load(ref + ".pt", map_location="cpu")
    same_keys = list(a.keys()) == list(b.keys())
    mx = max((a[k] - b[k]).abs().max().item() for k in a) if same_keys else float("nan")
    report("T1b state dict keys/values vs experiment.py", same_keys and mx < 1e-4,
           f"same keys in same order: {same_keys}, max |w - w_ref| {mx:.2e}")


def t2():
    """measure on a dec1 run reproduces drift_b.csv."""
    p, secs = run([PY, "sparse_delta.py", "measure", DEC1_RUN])
    txt = p.stdout
    m = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
    rows = [r for r in csv.DictReader(open("runs/dec1/drift_b.csv")) if r["run"] == DEC1_RUN]
    r0 = rows[0]
    d_delta = abs(m["psnr_delta8"] - float(r0["psnr_delta8_all"]))
    d_good = abs(m["psnr_good8"] - float(r0["psnr_good8"]))
    d_fp32 = abs(m["final_psnr"] - float(r0["psnr_fp32"])) if "final_psnr" in m else float("nan")
    drifts = [abs(m["rel_drift"][r["tensor"]] - float(r["rel_drift"])) for r in rows]
    missing = set(r["tensor"] for r in rows) ^ set(m["rel_drift"])
    ok = d_delta <= 0.01 and d_good <= 0.01 and max(drifts) <= 0.01 and not missing
    report("T2 measure reproduces drift_b.csv", ok,
           f"delta8 {m['psnr_delta8']:.5f} vs {float(r0['psnr_delta8_all']):.5f} (d {d_delta:.1e}); good8 d {d_good:.1e}; "
           f"fp32 d {d_fp32:.1e}; rel_drift max d {max(drifts):.1e} over {len(rows)} tensors; key mismatch {sorted(missing)}; "
           f"{secs:.1f}s")


def t3():
    """decode round trip in a fresh process; codec contains only int8 symbols plus scales."""
    for tag, lam in (("t1_lam0", 0.0), ("t3_lam01", 0.1)):
        j, base = fit(tag, lam=lam, iters=300)
        p, _ = run([PY, "sparse_delta.py", "decode", base + ".codec.pt"])
        nums = re.findall(r"psnr_delta8\s*[:=]?\s*([-\d.]+)", p.stdout)
        got = float(nums[-1]) if nums else float("nan")
        d = abs(got - j["psnr_delta8"])
        p2, _ = run([PY, "sparse_delta.py", "decode", base + ".codec.pt", "--dataset", "kodak", "--image", "1",
                     "--crop", "8"])
        nums2 = re.findall(r"psnr_delta8\s*[:=]?\s*([-\d.]+)", p2.stdout)
        got2 = float(nums2[-1]) if nums2 else float("nan")
        report(f"T3 decode lam {lam}", d <= 1e-3 and abs(got2 - got) < 1e-9,
               f"decoded {got:.4f} vs json {j['psnr_delta8']:.6f} (d {d:.1e}, tol 1e-3); explicit args {got2:.4f}; "
               f"zero fraction {j['delta_zero_fraction']:.3f}")
        c = load_codec(base)
        bad, n_int8, n_scale = [], 0, 0
        for path, t in all_tensors(c):
            if "scale" in path.lower():
                n_scale += t.numel()
                if t.dtype != torch.float32:
                    bad.append(f"{path}:{t.dtype}")
            else:
                if t.dtype != torch.int8:
                    bad.append(f"{path}:{t.dtype}")
                n_int8 += t.numel()
        report(f"T3 codec contents lam {lam}", not bad and n_int8 == j["params"],
               f"non-int8 non-scale tensors {bad}; int8 elements {n_int8} vs params {j['params']}; "
               f"scale floats {n_scale}; codec bytes {os.path.getsize(base + '.codec.pt')}")
    if lam > 0:
        report("T3 lam 0.1 actually produces zeros", j["delta_zero_fraction"] > 0,
               f"delta_zero_fraction {j['delta_zero_fraction']:.3f}")


def t4():
    """l1prox monotonicity in lam."""
    lams = [0.0, 1e-2, 0.1, 0.3]
    res = [fit(f"t4_lam{l:g}", lam=l, iters=500)[0] for l in lams]
    z = [r["delta_zero_fraction"] for r in res]
    ps = [r["final_psnr"] for r in res]
    mono_z = all(b >= a for a, b in zip(z, z[1:]))
    mono_p = all(b <= a for a, b in zip(ps, ps[1:]))
    report("T4 l1prox monotone in lam", mono_z and mono_p and z[-1] > 0.5,
           "lam/zero/psnr/est_bpp: " + "; ".join(f"{l:g}: {zz:.3f} {pp:.3f} {r['est_bpp']:.3f}"
                                                for l, zz, pp, r in zip(lams, z, ps, res))
           + f" | zero@0.3 {z[-1]:.3f} (> 0.5)")


def check_bookkeeping(tag, j, base):
    c = load_codec(base)
    syms = c["symbols"]
    scales = c["scales"]
    numel = sum(t.numel() for t in syms.values())
    H = {k: entropy(t) for k, t in syms.items()}
    hbar = sum(H[k] * syms[k].numel() for k in syms) / numel
    n_row = sum(s.numel() for k, s in scales.items() if syms[k].dim() == 2)
    n_bias = sum(s.numel() for k, s in scales.items() if syms[k].dim() == 1)
    est = sum(H[k] * syms[k].numel() for k in syms) + 32 * n_row + 32 * n_bias
    pixels = j["pixels"]
    raw = b"".join(syms[k].contiguous().numpy().tobytes() for k in syms)
    lz = 8 * len(lzma.compress(raw)) / pixels
    w_keys = [k for k in syms if syms[k].dim() == 2]
    zf = sum((syms[k] == 0).sum().item() for k in w_keys) / sum(syms[k].numel() for k in w_keys)
    checks = {
        "H": (hbar, j["entropy_bits_per_weight"], 1e-3),
        "est_bits": (est, j["est_bits"], 1.0),
        "est_bpp": (est / pixels, j["est_bpp"], 1.0 / pixels),
        "raw8_bpp": (8 * j["params"] / pixels, j["raw8_bpp"], 1e-9),
        "lzma_bpp": (lz, j["lzma_bpp"], 1e-6),
        "zero_frac": (zf, j["delta_zero_fraction"], 1e-9),
    }
    bad = [k for k, (a, b, tol) in checks.items() if abs(a - b) > tol]
    report(f"T5 bookkeeping {tag}", not bad,
           "; ".join(f"{k} mine {a:.6f} json {b:.6f}" for k, (a, b, tol) in checks.items())
           + f"; rows {n_row} bias scales {n_bias}; failing {bad}")

    # Extra: dequantised codec == round_state(delta_from=start), and JSON PSNRs recomputed from TAG.pt.
    from drift import rebuild_start
    from repair import build_model
    from rounding import round_state
    from crops import load_image
    import util
    cfg = j["config"]
    state = torch.load(base + ".pt", map_location="cpu")
    start = rebuild_start(cfg, base)
    rd = round_state(state, 8, per_channel=True, delta_from=start)
    errs = []
    for k in syms:
        s = scales[k]
        s = s if syms[k].dim() == 1 else s.reshape(-1, 1)
        deq_a = start[k] + syms[k].float() * s / 127  # scale = max|delta|
        deq_b = start[k] + syms[k].float() * s  # scale = step
        errs.append(min((deq_a - rd[k]).abs().max().item(), (deq_b - rd[k]).abs().max().item()))
    _, coords, feats = load_image(cfg.get("dataset", "kodak"), cfg["image"], cfg["crop"], "cpu")

    def psnr(st):
        m = build_model(cfg, "cpu")
        m.load_state_dict(st)
        with torch.no_grad():
            return util.get_clamped_psnr(feats, m(coords))
    p_fp = psnr(state)
    p_g8 = psnr(round_state(state, 8, per_channel=True, first_bits=16))
    p_d8 = psnr(rd)
    ok = max(errs) < 1e-6 and abs(p_fp - j["final_psnr"]) < 1e-3 and abs(p_g8 - j["psnr_good8"]) < 1e-3 \
        and abs(p_d8 - j["psnr_delta8"]) < 1e-3
    report(f"T5b independent recompute from .pt {tag}", ok,
           f"max |dequant(codec) - round_state delta| {max(errs):.1e}; fp32 {p_fp:.5f}/{j['final_psnr']:.5f}; "
           f"good8 {p_g8:.5f}/{j['psnr_good8']:.5f}; delta8 {p_d8:.5f}/{j['psnr_delta8']:.5f}")


def t5():
    for tag, lam in (("t1_lam0", 0.0), ("t3_lam01", 0.1)):
        j, base = fit(tag, lam=lam, iters=300)
        check_bookkeeping(tag, j, base)


def t6():
    j0, _ = fit("t1_lam0", lam=0.0, iters=300)
    j1, b1 = fit("t6_l1", lam=1e-4, penalty="l1", iters=300)
    j2, b2 = fit("t6_l2", lam=1.0, penalty="l2", iters=300)
    same = set(j1) == set(j0) == set(j2)
    report("T6 l1/l2 run, same JSON fields", same,
           f"l1 psnr {j1['final_psnr']:.3f} zeros {j1['delta_zero_fraction']:.3f}; l2 psnr {j2['final_psnr']:.3f} "
           f"zeros {j2['delta_zero_fraction']:.3f}; field diff {sorted(set(j1) ^ set(j0))} {sorted(set(j2) ^ set(j0))}")
    worse = [k for k in j0["rel_drift"] if not j2["rel_drift"][k] < j0["rel_drift"][k]]
    worse_w = [k for k in worse if k.endswith("weight")]
    # The spec penalises weight matrices only (biases free), so the strict check is on weights;
    # biases are reported for information.
    report("T6 l2 lam 1.0 shrinks rel_drift on every weight matrix", not worse_w,
           f"tensors not smaller: {worse} (weights among them: {worse_w}); e.g. net.1.linear.weight "
           f"{j2['rel_drift']['net.1.linear.weight']:.4f} vs {j0['rel_drift']['net.1.linear.weight']:.4f}")


def t7():
    for w in (28, 40):
        j, base = fit(f"t7_w{w}", lam=0.0, iters=20, width=w)
        exp = siren_params(w, 10)
        n_sym = sum(t.numel() for t in load_codec(base)["symbols"].values())
        st = torch.load(base + ".pt", map_location="cpu")
        n_pt = sum(t.numel() for t in st.values())
        report(f"T7 params {w}x10", j["params"] == exp == n_sym == n_pt,
               f"json {j['params']}, siren {exp}, codec symbols {n_sym}, .pt {n_pt}, config "
               f"{j['config']['layer_size']}x{j['config']['num_layers']}")


REQUIRED = {"config": dict, "params": int, "pixels": int, "seconds": float, "gpu": str, "final_psnr": float,
            "log": dict, "psnr_good8": float, "psnr_delta8": float, "delta_zero_fraction": float,
            "entropy_bits_per_weight": float, "est_bits": float, "est_bpp": float, "raw8_bpp": float,
            "lzma_bpp": float, "rel_drift": dict}


def t8():
    j, _ = fit("t1_lam0", lam=0.0, iters=300)
    bad = [k for k, t in REQUIRED.items()
           if k not in j or not (isinstance(j[k], t) or (t is float and isinstance(j[k], int)))]
    if "lambda_max" not in j or j["lambda_max"] is not None:
        bad.append("lambda_max (should be null without --sharpness)")
    for k in ("psnr", "t"):
        if not isinstance(j.get("log", {}).get(k), list):
            bad.append(f"log.{k}")
    report("T8 required fields and types", not bad, f"missing/wrong: {bad}")
    lp = j["log"]["psnr"]
    steps = j["log"].get("step")
    exp_steps = list(range(0, 301, 100))
    ok_log = len(lp) == len(exp_steps) and len(j["log"]["t"]) == len(lp) and (steps is None or steps == exp_steps)
    report("T8 log.psnr every 100 steps", ok_log, f"log.step {steps}, len(log.psnr) {len(lp)}, "
                                                  f"len(log.t) {len(j['log']['t'])}, expected steps {exp_steps}")
    want = {"dataset": "kodak", "image": 1, "crop": 8, "layer_size": 28, "num_layers": 10, "seed": 0,
            "num_iters": 300, "lr": 2e-4, "lam": 0.0, "penalty": "l1prox", "out": OUT, "tag": "t1_lam0",
            "max_seconds": None, "sharpness": False}
    cfg = j["config"]
    miss = [k for k, v in want.items() if k not in cfg or (v is not None and cfg[k] != v)]
    report("T8 config echoes every argument", not miss, f"missing/wrong: {miss}; config keys {sorted(cfg)}")
    js, _ = fit("t8_sharp", lam=0.0, iters=20, extra=("--sharpness",))
    lm = js.get("lambda_max")
    report("T8 --sharpness gives lambda_max", isinstance(lm, (int, float)) and lm > 0, f"lambda_max {lm}")


GRID_LAMS = [0, 3e-3, 1e-2, 3e-2, 0.1, 0.3]


def t9():
    path = "jobs/sparse_phase1.txt"
    if not os.path.exists(path):
        report("T9 job list", False, f"{path} missing")
        return
    lines = [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]
    tags, seen, problems = [], [], []
    for l in lines:
        m = re.search(r"--tag\s+(\S+)", l)
        if not m:
            problems.append(f"no --tag: {l[:60]}")
            continue
        tags.append(m.group(1))
        toks = shlex.split(l)
        if toks[:3] != ["python", "sparse_delta.py", "fit"]:
            problems.append(f"head {toks[:3]}")
        a = {toks[i][2:]: toks[i + 1] for i in range(len(toks) - 1) if toks[i].startswith("--")}
        fixed = {"dataset": "kodak", "crop": "2", "num_layers": "10", "seed": "0", "num_iters": "10000"}
        for k, v in fixed.items():
            if a.get(k) != v:
                problems.append(f"{a.get('tag')}: {k}={a.get(k)}")
        if float(a.get("lr", "nan")) != 2e-4:
            problems.append(f"{a.get('tag')}: lr={a.get('lr')}")
        seen.append((int(a["image"]), int(a["layer_size"]), a["penalty"], float(a["lam"])))
        outs = a.get("out")
    expected = [(im, w, "l1prox", lam) for im in (1, 8, 20) for w in (28, 40, 56) for lam in GRID_LAMS]
    expected += [(im, 40, "l1", lam) for im in (1, 8, 20) for lam in (1e-5, 1e-4)]
    dup_tags = len(tags) != len(set(tags))
    dup_cfg = len(seen) != len(set(seen))
    extra, missing = set(seen) - set(expected), set(expected) - set(seen)
    ok = len(lines) == 60 and not dup_tags and not dup_cfg and not extra and not missing and not problems
    report("T9 jobs/sparse_phase1.txt", ok,
           f"{len(lines)} job lines (expect 60), unique tags {not dup_tags}, duplicate configs {dup_cfg}, "
           f"extra {sorted(extra)}, missing {sorted(missing)}, other problems {problems[:5]}, --out {outs}, "
           f"mtime {time.ctime(os.path.getmtime(path))}")


TESTS = {"T1": t1, "T2": t2, "T3": t3, "T4": t4, "T5": t5, "T6": t6, "T7": t7, "T8": t8, "T9": t9}

if __name__ == "__main__":
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    os.makedirs(OUT, exist_ok=True)
    chosen = sys.argv[1:] or list(TESTS)
    for name in chosen:
        try:
            TESTS[name]()
        except Exception as e:  # a crash is a failure of that test, not of the suite
            report(name, False, f"crashed: {type(e).__name__}: {str(e)[:1500]}")
    print("\nSUMMARY")
    for name, ok, _ in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"{sum(ok for _, ok, _ in RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(ok for _, ok, _ in RESULTS) else 1)
