"""Pre-specified improvements to the AMTF-KP keypoint pipeline, evaluated on the SAME 10 folds
(RepeatedStratifiedKFold 5x2, seed 42) and identical training settings as isl_cv.py.

Variants (all pre-declared, all reported):
  interp      : hand landmarks linearly interpolated across frames where MediaPipe lost the hand
  interp+aug  : interp + temporal masking + feature dropout during training
Usage: python improve_cv.py --data DIR --out DIR --variant interp|interp_aug [--epochs 60]
"""
import argparse, os, sys, json, time, random
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "isl_cv.py")).read()
src = src[:src.index('if __name__')] if 'if __name__' in src else src
ns = {"__name__": "isl"}; exec(compile(src, "isl_cv", "exec"), ns)

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--variant", choices=["interp", "interp_aug"], required=True)
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--threads", type=int, default=1)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(a.threads)

def interp_hand(h, ok):
    """Linear interpolation of a (T,21,3) hand over frames where ok is False; edges held."""
    if ok.sum() == 0 or ok.all():
        return h
    t = np.arange(len(h)); idx = np.where(ok)[0]; out = h.copy()
    flat = h.reshape(len(h), -1); of = out.reshape(len(h), -1)
    for j in range(flat.shape[1]):
        of[:, j] = np.interp(t, idx, flat[idx, j])
    return out

orig_pre = ns["preprocess"]
def preprocess_interp(arr, **kw):
    T = arr.shape[0]; arr = arr.copy()
    for lo in (1536, 1599):
        h = arr[:, lo:lo + 63].reshape(T, 21, 3); ok = np.abs(h).sum(axis=(1, 2)) > 0
        arr[:, lo:lo + 63] = interp_hand(h, ok).reshape(T, 63)
    return orig_pre(arr, **kw)
ns["preprocess"] = preprocess_interp
# load_dataset looks up `preprocess` in its own globals (ns), so the override takes effect

orig_aug = ns["augment"]
def augment_strong(xb):
    xb = orig_aug(xb); B, T, D = xb.shape
    for i in range(B):                                   # temporal masking: one span of up to 10% of frames
        L = random.randint(0, int(0.1 * T)); st = random.randint(0, T - L); xb[i, st:st + L] = 0
    keep = (torch.rand(B, 1, D, device=xb.device) > 0.1).float()   # feature dropout 10%
    return xb * keep
if a.variant == "interp_aug":
    ns["augment"] = augment_strong

class Args: pass
args = Args(); args.folds, args.repeats, args.seed = 5, 2, 42; args.epochs = a.epochs
args.batch, args.lr, args.wd, args.T, args.min_per_class = 32, 1e-3, 1e-2, 64, 5

X, y, classes, names, groups, info = ns["load_dataset"](a.data, args.T, args.min_per_class)
splits = ns["make_splits"](y, None, args); dev = torch.device("cpu")
rows = []; t0 = time.time()
for rep, fold, tr, te in splits:
    seed = args.seed + 100 * rep + fold
    p = ns["train_eval"](ns["MODELS"]["AMTF-KP"], X[tr], y[tr], X[te], len(classes), args, seed, dev)
    m = ns["metrics"](y[te], p, classes); m.update(variant=a.variant, repeat=rep + 1, fold=fold + 1); rows.append(m)
    print(f"[{a.variant}] r{rep+1} f{fold+1}: acc={m['acc']:.2f} F1={m['f1']:.2f} WER={m['wer']:.2f} [{time.time()-t0:.0f}s]", flush=True)
    json.dump(rows, open(os.path.join(a.out, "folds.json"), "w"), indent=1)
acc = np.array([r["acc"] for r in rows]); f1 = np.array([r["f1"] for r in rows]); wer = np.array([r["wer"] for r in rows])
print(f"DONE {a.variant}: acc {acc.mean():.2f}±{acc.std(ddof=1):.2f}  F1 {f1.mean():.2f}±{f1.std(ddof=1):.2f}  WER {wer.mean():.2f}±{wer.std(ddof=1):.2f}")
