"""Fit a SIREN with a penalty on its distance from the seeded start, and code it as an 8-bit delta.

  python sparse_delta.py fit --dataset kodak --image N --crop C --layer_size W --num_layers L
         --seed S --num_iters K --lr 2e-4 --lam LAM --penalty {l1prox,l1,l2} --out DIR --tag TAG
         [--max_seconds T] [--sharpness]
  python sparse_delta.py measure RUN [--sharpness]   # RUN = path without extension (any experiment.py run)
  python sparse_delta.py decode CODEC.pt [--dataset kodak --image N --crop C]

fit writes DIR/TAG.json, DIR/TAG.pt (the fitted state dict) and DIR/TAG.codec.pt (config, per-tensor
int8 symbols of the per-row 8-bit delta from the start, per-row float32 scales, one scale per bias).
Penalties act on W - W0 of the weight matrices only (biases free):
  l1prox  Adam step on the MSE, then soft-threshold every weight delta by lr * lam (exact zeros)
  l1      lam * sum |W - W0| added to the loss
  l2      lam * sum (W - W0)^2 added to the loss
With lam = 0 the fit is experiment.py --optimizer adam (same seeding, model, loop and choice of the
saved state: the best clamped PSNR seen, as experiment.py records it).
"""
import argparse
import json
import lzma
import math
import os
import time
from collections import OrderedDict

import torch

import util
from crops import load_image
from drift import rebuild_start, tensor_drift
from repair import build_model, load_run, run_paths
from rounding import round_state
from sharpness import top_eigenvalue

LEVELS = 2 ** (8 - 1) - 1  # the 8-bit grid of rounding.quantise
CODEC_KEYS = ("seed", "layer_size", "num_layers", "w0", "w0_initial", "dataset", "image", "crop")


def is_weight(k, w):
    return k.endswith(".weight") and w.dim() == 2


# --- the codec: exactly rounding.quantise(w - w0, 8, per_channel=True), split into symbols and scales ---

def encode(state, start):
    symbols, scales = OrderedDict(), OrderedDict()
    for k, w in state.items():
        d = w - start[k].to(w.device, w.dtype)
        if d.dim() == 2:
            scale = d.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        else:
            scale = d.abs().max().clamp_min(1e-12)
        sym = torch.round(d / scale * LEVELS)
        symbols[k] = sym.to(torch.int8).cpu()
        scales[k] = scale.float().cpu()
    return symbols, scales


def decode_state(symbols, scales, start, device):
    out = OrderedDict()
    for k, sym in symbols.items():
        base = start[k].to(device)
        out[k] = base + sym.to(device).float() * scales[k].to(device) / LEVELS
    return out


def entropy_bits(sym):
    _, counts = torch.unique(sym.flatten(), return_counts=True)
    p = counts.double() / counts.sum()
    return float(-(p * torch.log2(p)).sum())


def coding_stats(symbols, pixels):
    total = sum(s.numel() for s in symbols.values())
    ent_sum, est_bits, zeros, wnum = 0.0, 0.0, 0, 0
    for k, s in symbols.items():
        h = entropy_bits(s)
        ent_sum += h * s.numel()
        est_bits += h * s.numel() + 32 * (s.shape[0] if s.dim() == 2 else 1)
        if is_weight(k, s):
            zeros += int((s == 0).sum())
            wnum += s.numel()
    blob = b"".join(s.numpy().tobytes() for s in symbols.values())
    return {
        "delta_zero_fraction": zeros / wnum,
        "entropy_bits_per_weight": ent_sum / total,
        "est_bits": est_bits,
        "est_bpp": est_bits / pixels,
        "raw8_bpp": 8 * total / pixels,
        "lzma_bpp": 8 * len(lzma.compress(blob)) / pixels,
    }


def measures(state, start, cfg, coords, feats, device, sharpness=False):
    """Every non-fit field: rounding PSNRs, coding cost of the delta, drift, sharpness."""
    def psnr(st):
        m = build_model(cfg, device)
        m.load_state_dict(st)
        with torch.no_grad():
            return util.get_clamped_psnr(feats, m(coords))

    state = OrderedDict((k, v.to(device)) for k, v in state.items())
    start = OrderedDict((k, v.to(device)) for k, v in start.items())
    symbols, _ = encode(state, start)
    out = {
        "params": sum(v.numel() for v in state.values()),
        "pixels": coords.shape[0],
        "final_psnr": psnr(state),
        "psnr_good8": psnr(round_state(state, 8, per_channel=True, first_bits=16)),
        "psnr_delta8": psnr(round_state(state, 8, per_channel=True, delta_from=start)),
    }
    out.update(coding_stats(symbols, coords.shape[0]))
    out["rel_drift"] = {k: tensor_drift(w, start[k])[0] for k, w in state.items()}
    lam_max = None
    if sharpness:
        m = build_model(cfg, device)
        m.load_state_dict(state)
        lam_max = top_eigenvalue(m, coords, feats, 20)
    out["lambda_max"] = lam_max
    return out


# --- fit ---

def fit(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    img, coords, feats = load_image(args.dataset, args.image, args.crop, device)
    cfg = {k: v for k, v in vars(args).items() if k != "func"}
    model = build_model(cfg, device)
    start = rebuild_start(cfg, os.path.join(args.out, args.tag), device)
    for k, v in model.state_dict().items():
        assert torch.equal(v, start[k]), f"start of {k} does not match the seeded build"
    num_params = sum(p.numel() for p in model.parameters())
    named = list(model.named_parameters())
    wpairs = [(p, start[n]) for n, p in named if is_weight(n, p)]
    print(f"{args.dataset} image {args.image} crop 1/{args.crop}: pixels={coords.shape[0]} params={num_params} "
          f"L{args.num_layers}x{args.layer_size} lam={args.lam} penalty={args.penalty} device={device}", flush=True)

    mse_loss = torch.nn.functional.mse_loss
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    thr = args.lr * args.lam

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def snapshot():
        return OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())

    log = {"step": [], "t": [], "psnr": []}
    best = {"psnr": -1.0, "state": None, "step": 0}

    def record(step, t, psnr, last=False):
        # as experiment.py: the psnr of the weights before the step, the state after it
        if psnr > best["psnr"]:
            best.update(psnr=psnr, state=snapshot(), step=step)
        if step % 100 == 0 or last:
            log["step"].append(step)
            log["t"].append(t)
            log["psnr"].append(psnr)

    sync()
    t_start = time.perf_counter()
    with torch.no_grad():
        psnr0 = util.get_clamped_psnr(feats, model(coords))
    record(0, 0.0, psnr0)
    diverged, steps, psnr = False, 0, psnr0
    for i in range(args.num_iters):
        opt.zero_grad()
        pred = model(coords)
        loss = mse_loss(pred, feats)
        if args.lam and args.penalty == "l1":
            loss = loss + args.lam * sum((p - w0).abs().sum() for p, w0 in wpairs)
        elif args.lam and args.penalty == "l2":
            loss = loss + args.lam * sum((p - w0).pow(2).sum() for p, w0 in wpairs)
        loss.backward()
        opt.step()
        if args.lam and args.penalty == "l1prox":
            with torch.no_grad():
                for p, w0 in wpairs:
                    d = p - w0
                    p.copy_(w0 + torch.sign(d) * (d.abs() - thr).clamp_min(0.0))
        mse = loss.item()
        if not math.isfinite(mse):
            print(f"loss is not finite at step {i}, stopping")
            diverged = True
            break
        psnr = util.get_clamped_psnr(feats, pred.detach())
        t = time.perf_counter() - t_start
        steps = i + 1
        stop = bool(args.max_seconds and t >= args.max_seconds)
        record(steps, t, psnr, last=(steps == args.num_iters or stop))
        if steps % 1000 == 0:
            print(f"step {steps} t {t:.1f}s psnr {psnr:.3f} best {best['psnr']:.3f}", flush=True)
        if stop:
            break
    sync()
    seconds = time.perf_counter() - t_start

    model.load_state_dict(best["state"])
    state = snapshot()
    res = measures(state, start, cfg, coords, feats, device, sharpness=args.sharpness)
    summary = {
        "config": cfg, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": steps, "seconds": seconds, "ms_per_step": 1000 * seconds / max(steps, 1),
        "diverged": diverged, "best_step": best["step"], "last_psnr": psnr,
        **res, "log": log,
    }
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, args.tag)
    torch.save(state, base + ".pt")
    symbols, scales = encode(state, start)
    torch.save({"config": {k: cfg[k] for k in CODEC_KEYS}, "symbols": symbols, "scales": scales}, base + ".codec.pt")
    with open(base + ".json", "w") as f:
        json.dump(summary, f)
    print(f"{args.tag}: {steps} steps in {seconds:.1f}s, psnr {res['final_psnr']:.3f}, good8 {res['psnr_good8']:.3f}, "
          f"delta8 {res['psnr_delta8']:.4f}, zeros {res['delta_zero_fraction']:.3f}, "
          f"H {res['entropy_bits_per_weight']:.3f} b/w, est_bpp {res['est_bpp']:.4f}, raw8 {res['raw8_bpp']:.4f}, "
          f"lzma {res['lzma_bpp']:.4f}")


def measure(args):
    device = torch.device("cpu")
    run, _, _ = run_paths(args.run)
    _, cfg, state, _, coords, feats = load_run(run, device)
    start = rebuild_start(cfg, run, device)
    print(json.dumps(measures(state, start, cfg, coords, feats, device, sharpness=args.sharpness), indent=1))


def decode(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec = torch.load(args.codec, map_location="cpu")
    cfg = dict(codec["config"])
    for k in ("dataset", "image", "crop"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    start = rebuild_start(cfg, args.codec, "cpu")
    state = decode_state(codec["symbols"], codec["scales"], start, device)
    _, coords, feats = load_image(cfg["dataset"], cfg["image"], cfg["crop"], device)
    m = build_model(cfg, device)
    m.load_state_dict(state)
    with torch.no_grad():
        print(f"psnr_delta8 {util.get_clamped_psnr(feats, m(coords)):.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--dataset", choices=["kodak", "div2k"], default="kodak")
    f.add_argument("--image", type=int, default=1)
    f.add_argument("--crop", type=int, default=2)
    f.add_argument("--layer_size", type=int, default=28)
    f.add_argument("--num_layers", type=int, default=10)
    f.add_argument("--w0", type=float, default=30.0)
    f.add_argument("--w0_initial", type=float, default=30.0)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--num_iters", type=int, default=10000)
    f.add_argument("--lr", type=float, default=2e-4)
    f.add_argument("--lam", type=float, default=0.0)
    f.add_argument("--penalty", choices=["l1prox", "l1", "l2"], default="l1prox")
    f.add_argument("--max_seconds", type=float, default=0.0)
    f.add_argument("--sharpness", action="store_true")
    f.add_argument("--out", default="runs/sparse")
    f.add_argument("--tag", required=True)
    f.set_defaults(func=fit)
    m = sub.add_parser("measure")
    m.add_argument("run")
    m.add_argument("--sharpness", action="store_true")
    m.set_defaults(func=measure)
    d = sub.add_parser("decode")
    d.add_argument("codec")
    d.add_argument("--dataset", choices=["kodak", "div2k"], default=None)
    d.add_argument("--image", type=int, default=None)
    d.add_argument("--crop", type=int, default=None)
    d.set_defaults(func=decode)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
