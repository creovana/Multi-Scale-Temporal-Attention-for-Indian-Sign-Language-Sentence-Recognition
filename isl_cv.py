#!/usr/bin/env python3
"""
ISL-CSLTR sentence recognition from MediaPipe keypoints
=======================================================
Complete, self-contained pipeline for the features produced by the Kaggle
extraction notebook (one .npy per video, shape (T, 1662):
pose 33x4 | face 468x3 | left hand 21x3 | right hand 21x3).

What it does
  1. Loads every  <sentence>__<video>.npy  file, drops malformed files.
  2. Normalises keypoints (shoulder-centred, shoulder-width scaled), keeps
     upper-body pose, a 20-point face subset, both hands (global + wrist-local),
     adds velocities, and resamples every video to T frames.
  3. Runs paired repeated stratified k-fold CV (default 5 folds x 2 repeats =
     10 paired folds) for:
        AMTF-KP      multi-scale temporal transformer with gated fusion
        Transformer  single-scale transformer
        BiLSTM, BiGRU, TCN baselines
     If a signer map is supplied (--signer-map CSV: file,signer), it runs
     signer-disjoint GroupKFold instead.
  4. Metrics per fold: sentence accuracy, macro precision / recall / F1, and
     corpus-level WER computed on the actual words of the predicted vs.
     reference sentence:  WER = sum(S+D+I) / sum(reference words) x 100.
  5. Statistics: Wilcoxon signed-rank (AMTF-KP vs each baseline over paired
     folds), effect size r = |Z|/sqrt(n), Nadeau-Bengio corrected resampled
     t-test (accounts for overlapping training sets), McNemar on pooled
     predictions.
  6. Optional ablation of AMTF-KP (--ablation).

Usage (Kaggle / Colab / local):
  python isl_cv.py --data ./dataset/extracted_features --out ./cv_out
  python isl_cv.py --data ... --out ... --ablation
  python isl_cv.py --data ... --out ... --quick          # smoke test

Requires: numpy, scipy, scikit-learn, torch, pandas.
"""

import argparse, json, math, os, random, sys, time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold

FEAT_DIM = 1662
FACE_SUBSET = [0, 1, 4, 13, 14, 17, 33, 61, 70, 78, 105, 133, 263, 267,
               291, 300, 308, 334, 362, 37]          # lips, eyes, brows, nose
UPPER_POSE = list(range(25))                          # head, arms, torso


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def ffill_scalar(v, valid):
    """Forward/backward fill entries of v where valid is False."""
    v = v.copy()
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return None
    for t in range(len(v)):
        if not valid[t]:
            j = idx[np.argmin(np.abs(idx - t))]
            v[t] = v[j]
    return v


def preprocess(arr, use_face=True, use_local_hands=True, use_velocity=True):
    T = arr.shape[0]
    pose = arr[:, :132].reshape(T, 33, 4)[:, :, :3]
    face = arr[:, 132:1536].reshape(T, 468, 3)
    lh = arr[:, 1536:1599].reshape(T, 21, 3)
    rh = arr[:, 1599:1662].reshape(T, 21, 3)

    pose_ok = np.abs(pose).sum(axis=(1, 2)) > 0
    face_ok = np.abs(face).sum(axis=(1, 2)) > 0
    lh_ok = np.abs(lh).sum(axis=(1, 2)) > 0
    rh_ok = np.abs(rh).sum(axis=(1, 2)) > 0

    ls, rs = pose[:, 11], pose[:, 12]
    center = (ls + rs) / 2.0
    scale = np.linalg.norm((ls - rs)[:, :2], axis=1)
    c = ffill_scalar(center, pose_ok)
    s = ffill_scalar(scale, pose_ok & (scale > 1e-4))
    if c is None:
        c = np.full((T, 3), 0.5, np.float32)
    if s is None:
        s = np.full(T, 0.25, np.float32)
    s = np.maximum(s, 1e-3)

    def norm(p, ok):
        out = (p - c[:, None, :]) / s[:, None, None]
        out[~ok] = 0.0
        return out.reshape(T, -1)

    parts = [norm(pose[:, UPPER_POSE], pose_ok)]
    if use_face:
        parts.append(norm(face[:, FACE_SUBSET], face_ok))
    parts += [norm(lh, lh_ok), norm(rh, rh_ok)]
    if use_local_hands:
        for h, ok in ((lh, lh_ok), (rh, rh_ok)):
            size = np.linalg.norm((h[:, 9] - h[:, 0])[:, :2], axis=1, keepdims=True)
            loc = (h - h[:, :1]) / np.maximum(size, 1e-3)[:, :, None]
            loc[~ok] = 0.0
            parts.append(loc.reshape(T, -1))
    parts.append(np.stack([lh_ok, rh_ok], 1).astype(np.float32))
    x = np.concatenate(parts, 1).astype(np.float32)
    x = np.clip(x, -10, 10)
    return x, use_velocity


def resample(x, T_out):
    T = x.shape[0]
    if T == 1:
        return np.repeat(x, T_out, 0)
    src = np.linspace(0, T - 1, T_out)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo)[:, None]
    return (1 - w) * x[lo] + w * x[hi]


def add_velocity(x):
    v = np.diff(x, axis=0, prepend=x[:1])
    return np.concatenate([x, v], 1)


def load_dataset(data_dir, T_out, min_per_class, signer_map=None, **pp):
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".npy") and "__" in f)
    X, labels, names, bad = [], [], [], []
    for f in files:
        arr = np.load(os.path.join(data_dir, f))
        if arr.ndim != 2 or arr.shape[1] != FEAT_DIM or arr.shape[0] < 2:
            bad.append((f, arr.shape))
            continue
        x, use_vel = preprocess(arr.astype(np.float32), **pp)
        x = resample(x, T_out)
        if use_vel:
            x = add_velocity(x)
        X.append(x.astype(np.float32))
        labels.append(f.split("__")[0])
        names.append(f)
    counts = pd.Series(labels).value_counts()
    keep_cls = set(counts[counts >= min_per_class].index)
    dropped_cls = {k: int(v) for k, v in counts.items() if k not in keep_cls}
    sel = [i for i, l in enumerate(labels) if l in keep_cls]
    X = np.stack([X[i] for i in sel])
    labels = [labels[i] for i in sel]
    names = [names[i] for i in sel]
    classes = sorted(keep_cls)
    y = np.array([classes.index(l) for l in labels])
    groups = None
    if signer_map:
        m = pd.read_csv(signer_map)
        m = dict(zip(m.iloc[:, 0].astype(str), m.iloc[:, 1]))
        groups = np.array([m.get(n, m.get(n.replace(".npy", ""), -1)) for n in names])
        if (groups == -1).any():
            missing = [n for n, g in zip(names, groups) if g == -1][:5]
            sys.exit(f"Signer map missing entries, e.g. {missing}")
    info = dict(n_files=len(files), bad_files=[f"{f} {s}" for f, s in bad],
                dropped_classes=dropped_cls, n_videos=len(y),
                n_classes=len(classes), feat_dim=int(X.shape[2]), T=T_out)
    return X, y, classes, names, groups, info


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class PosEnc(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class FrameEncoder(nn.Module):
    def __init__(self, din, d, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d), nn.GELU(),
                                 nn.Dropout(p), nn.Linear(d, d), nn.GELU())

    def forward(self, x):
        return self.net(x)


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, 1)

    def forward(self, h):
        a = torch.softmax(self.q(h).squeeze(-1), 1)
        return (h * a.unsqueeze(-1)).sum(1)


def tf_layer(d, heads, p):
    return nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True,
                                      norm_first=True, activation="gelu")


class AMTFKP(nn.Module):
    """Keypoint variant of the AMTF idea: frame encoder -> three temporal
    branches at strides {1,2,4} (conv downsample + transformer) -> upsample ->
    content-adaptive gated fusion -> attention pooling -> classifier."""

    def __init__(self, din, n_cls, d=128, heads=4, layers=2, p=0.2,
                 strides=(1, 2, 4), gated=True):
        super().__init__()
        self.enc = FrameEncoder(din, d, p)
        self.strides = strides
        self.gated = gated
        self.down = nn.ModuleList([
            nn.Identity() if s == 1 else nn.Conv1d(d, d, kernel_size=s, stride=s)
            for s in strides])
        self.pe = PosEnc(d)
        self.branches = nn.ModuleList([
            nn.TransformerEncoder(tf_layer(d, heads, p), layers) for _ in strides])
        self.gate = nn.Linear(d * len(strides), len(strides))
        self.pool = AttnPool(d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, n_cls))

    def forward(self, x):
        h = self.enc(x)
        T = h.size(1)
        outs = []
        for s, dn, br in zip(self.strides, self.down, self.branches):
            z = h if s == 1 else dn(h.transpose(1, 2)).transpose(1, 2)
            z = br(self.pe(z))
            if z.size(1) != T:
                z = F.interpolate(z.transpose(1, 2), size=T, mode="linear",
                                  align_corners=False).transpose(1, 2)
            outs.append(z)
        S = torch.stack(outs, 2)                      # B,T,K,d
        if self.gated and len(outs) > 1:
            g = torch.softmax(self.gate(torch.cat(outs, -1)), -1)  # B,T,K
            fused = (S * g.unsqueeze(-1)).sum(2)
        else:
            fused = S.mean(2)
        return self.head(self.pool(fused))


class TransformerCls(nn.Module):
    def __init__(self, din, n_cls, d=128, heads=4, layers=2, p=0.2):
        super().__init__()
        self.enc = FrameEncoder(din, d, p)
        self.pe = PosEnc(d)
        self.tf = nn.TransformerEncoder(tf_layer(d, heads, p), layers)
        self.pool = AttnPool(d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, n_cls))

    def forward(self, x):
        return self.head(self.pool(self.tf(self.pe(self.enc(x)))))


class RNNCls(nn.Module):
    def __init__(self, din, n_cls, d=128, cell="lstm", p=0.2):
        super().__init__()
        self.enc = FrameEncoder(din, d, p)
        R = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = R(d, d, num_layers=2, batch_first=True, bidirectional=True, dropout=p)
        self.pool = AttnPool(2 * d)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(p), nn.Linear(2 * d, n_cls))

    def forward(self, x):
        h, _ = self.rnn(self.enc(x))
        return self.head(self.pool(h))


class TCNCls(nn.Module):
    def __init__(self, din, n_cls, d=128, p=0.2):
        super().__init__()
        self.enc = FrameEncoder(din, d, p)
        blocks = []
        for dil in (1, 2, 4, 8):
            blocks += [nn.Conv1d(d, d, 3, padding=dil, dilation=dil),
                       nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(p)]
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, n_cls))

    def forward(self, x):
        h = self.enc(x).transpose(1, 2)
        h = h + self.tcn(h)
        return self.head(h.mean(2))


MODELS = {
    "AMTF-KP": lambda din, k: AMTFKP(din, k),
    "Transformer (single-scale)": lambda din, k: TransformerCls(din, k),
    "BiLSTM": lambda din, k: RNNCls(din, k, cell="lstm"),
    "BiGRU": lambda din, k: RNNCls(din, k, cell="gru"),
    "TCN": lambda din, k: TCNCls(din, k),
}

ABLATIONS = {
    "AMTF-KP (full)": dict(model=lambda din, k: AMTFKP(din, k), pp={}),
    "single scale (stride 1 only)": dict(model=lambda din, k: AMTFKP(din, k, strides=(1,)), pp={}),
    "no gated fusion (mean)": dict(model=lambda din, k: AMTFKP(din, k, gated=False), pp={}),
    "no velocity features": dict(model=lambda din, k: AMTFKP(din, k), pp={"use_velocity": False}),
    "no face landmarks": dict(model=lambda din, k: AMTFKP(din, k), pp={"use_face": False}),
    "no wrist-local hand shape": dict(model=lambda din, k: AMTFKP(din, k), pp={"use_local_hands": False}),
}


# ----------------------------------------------------------------------------
# Training / evaluation
# ----------------------------------------------------------------------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def augment(xb):
    B, T, D = xb.shape
    xb = xb * (1 + 0.1 * torch.randn(B, 1, 1, device=xb.device))
    xb = xb + 0.02 * torch.randn_like(xb)
    # random temporal crop+stretch back to T
    out = torch.empty_like(xb)
    for i in range(B):
        L = random.randint(int(0.8 * T), T)
        st = random.randint(0, T - L)
        seg = xb[i, st:st + L].T.unsqueeze(0)
        out[i] = F.interpolate(seg, size=T, mode="linear", align_corners=False)[0].T
    return out


def train_eval(make_model, Xtr, ytr, Xte, n_cls, args, seed, device):
    set_seed(seed)
    mu = Xtr.mean((0, 1), keepdims=True)
    sd = Xtr.std((0, 1), keepdims=True) + 1e-6
    Xtr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Xte = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    model = make_model(Xtr.shape[2], n_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(Xtr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps,
                                                pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(device)
            xb = augment(xb)
            loss = lossf(model(xb), ytr_t[idx].to(device))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 128):
            preds.append(model(Xte[i:i + 128].to(device)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def words(cls_name):
    return cls_name.replace("_", " ").replace(",", " ").replace(".", " ").lower().split()


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def metrics(y, p, classes):
    acc = float((y == p).mean() * 100)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0,
                                                    labels=np.unique(y))
    errs = sum(edit_distance(words(classes[a]), words(classes[b])) for a, b in zip(y, p))
    nref = sum(len(words(classes[a])) for a in y)
    return dict(acc=acc, precision=pr * 100, recall=rc * 100, f1=f1 * 100,
                wer=100.0 * errs / nref, n_test=int(len(y)), n_correct=int((y == p).sum()))


def make_splits(y, groups, args):
    if groups is not None:
        k = min(args.folds, len(np.unique(groups)))
        return [(0, f, tr, te) for f, (tr, te) in
                enumerate(GroupKFold(n_splits=k).split(np.zeros(len(y)), y, groups))]
    rskf = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats,
                                   random_state=args.seed)
    return [(i // args.folds, i % args.folds, tr, te)
            for i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y))]


def run_cv(model_table, data_cache, args, device, log, tag):
    rows, preds_rows = [], []
    for name, spec in model_table.items():
        make_model, pp = (spec, {}) if callable(spec) else (spec["model"], spec["pp"])
        X, y, classes, names, groups = data_cache(pp)
        splits = make_splits(y, groups, args)
        for rep, fold, tr, te in splits:
            t0 = time.time()
            seed = args.seed + 100 * rep + fold      # identical seed per fold across models
            p = train_eval(make_model, X[tr], y[tr], X[te], len(classes), args, seed, device)
            m = metrics(y[te], p, classes)
            m.update(model=name, repeat=rep + 1, fold=fold + 1)
            rows.append(m)
            for i, pi in zip(te, p):
                preds_rows.append(dict(model=name, repeat=rep + 1, fold=fold + 1,
                                       file=names[i], true=classes[y[i]],
                                       pred=classes[pi], correct=int(y[i] == pi)))
            log(f"[{tag}] {name:28s} r{rep+1} f{fold+1}: acc={m['acc']:.2f} "
                f"({m['n_correct']}/{m['n_test']}) F1={m['f1']:.2f} WER={m['wer']:.2f} "
                f"[{time.time()-t0:.0f}s]")
    return pd.DataFrame(rows), pd.DataFrame(preds_rows)


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def summarise(df):
    g = df.groupby("model", sort=False)
    out = g[["acc", "precision", "recall", "f1", "wer"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def stats_vs(df, preds, ref, n_train, n_test):
    rows = []
    a = df[df.model == ref].sort_values(["repeat", "fold"])
    for other in df.model.unique():
        if other == ref:
            continue
        b = df[df.model == other].sort_values(["repeat", "fold"])
        # fold accuracies are multiples of 100/n_test; round so that exact ties stay ties
        # fold accuracies are multiples of 100/n_test: test on integer correct counts so exact ties stay ties
        nt = a.n_test.values if "n_test" in a else np.full(len(a), n_test)
        ia = np.rint(a.acc.values * nt / 100).astype(int); ib = np.rint(b.acc.values * nt / 100).astype(int)
        d = (ia - ib) * 100.0 / nt
        n = len(d)
        nz = d[d != 0]
        if len(nz) > 0:
            w = stats.wilcoxon(ia - ib, zero_method="wilcox",
                               alternative="two-sided")
            W, pw = float(w.statistic), float(w.pvalue)
            z = abs(stats.norm.ppf(pw / 2)) if pw > 0 else float("inf")
            r = z / math.sqrt(len(nz))
        else:
            W, pw, r = float("nan"), 1.0, 0.0
        # Nadeau & Bengio corrected resampled t-test
        sd = d.std(ddof=1)
        if sd > 0:
            t = d.mean() / math.sqrt((1 / n + n_test / n_train) * sd ** 2)
            pt = 2 * stats.t.sf(abs(t), n - 1)
        else:
            t, pt = float("nan"), float("nan")
        # McNemar on pooled predictions
        pa = preds[preds.model == ref].sort_values(["repeat", "fold", "file"]).correct.values
        pb = preds[preds.model == other].sort_values(["repeat", "fold", "file"]).correct.values
        n01 = int(((pa == 1) & (pb == 0)).sum()); n10 = int(((pa == 0) & (pb == 1)).sum())
        pm = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
        rows.append({"comparison": f"{ref} vs {other}", "n_paired_folds": n,
                     "mean_dAcc": d.mean(), "sd_dAcc": d.std(ddof=1),
                     "wilcoxon_W": W, "wilcoxon_p": pw, "effect_r": r,
                     "corrected_t": t, "corrected_t_p": pt,
                     "mcnemar_ref_only": n01, "mcnemar_other_only": n10,
                     "mcnemar_p": pm})
    return pd.DataFrame(rows)


def fmt_p(p):
    if p != p:
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def write_markdown(path, info, args, summ, fold_df, st, abl):
    L = ["# Cross-validation results (MediaPipe keypoints, ISL-CSLTR)", ""]
    L.append(f"- Videos used: {info['n_videos']}  |  classes: {info['n_classes']}  |  "
             f"T = {info['T']} frames  |  feature dim = {info['feat_dim']}")
    L.append(f"- Malformed files skipped: {len(info['bad_files'])} {info['bad_files']}")
    L.append(f"- Classes dropped (< {args.min_per_class} videos): {info['dropped_classes']}")
    L.append(f"- Protocol: {info['protocol']}")
    L.append(f"- Training: {args.epochs} epochs, AdamW lr={args.lr}, wd={args.wd}, "
             f"batch={args.batch}, label smoothing 0.1, no early stopping on test data")
    L += ["", "## Mean ± SD over folds", "",
          "| Model | Acc (%) | Precision (%) | Recall (%) | F1 (%) | WER (%) |",
          "|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        L.append(f"| {r.model} | {r.acc_mean:.1f} ± {r.acc_std:.1f} | "
                 f"{r.precision_mean:.1f} ± {r.precision_std:.1f} | "
                 f"{r.recall_mean:.1f} ± {r.recall_std:.1f} | "
                 f"{r.f1_mean:.1f} ± {r.f1_std:.1f} | {r.wer_mean:.1f} ± {r.wer_std:.1f} |")
    L += ["", "## Per-fold accuracy (%)", ""]
    piv = fold_df.pivot_table(index=["repeat", "fold"], columns="model", values="acc",
                              sort=False)
    L.append("| Rep | Fold | n_test | " + " | ".join(piv.columns) + " |")
    L.append("|---|---|---|" + "---|" * len(piv.columns))
    ntest = fold_df.groupby(["repeat", "fold"]).n_test.first()
    for (rp, fd), row in piv.iterrows():
        L.append(f"| {rp} | {fd} | {ntest[(rp, fd)]} | " +
                 " | ".join(f"{v:.2f}" for v in row.values) + " |")
    L += ["", "## Statistical comparison (Table 6)", "",
          "| Comparison | n | Mean ΔAcc (pp) | SD | Wilcoxon W | p | r | "
          "Corrected t p | McNemar p |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in st.iterrows():
        L.append(f"| {r.comparison} | {r.n_paired_folds} | {r.mean_dAcc:+.2f} | "
                 f"{r.sd_dAcc:.2f} | {r.wilcoxon_W:.1f} | {fmt_p(r.wilcoxon_p)} | "
                 f"{r.effect_r:.2f} | {fmt_p(r.corrected_t_p)} | {fmt_p(r.mcnemar_p)} |")
    if abl is not None:
        L += ["", "## Ablation (AMTF-KP)", "",
              "| Configuration | Acc (%) | F1 (%) | WER (%) |", "|---|---|---|---|"]
        for _, r in abl.iterrows():
            L.append(f"| {r.model} | {r.acc_mean:.1f} ± {r.acc_std:.1f} | "
                     f"{r.f1_mean:.1f} ± {r.f1_std:.1f} | {r.wer_mean:.1f} ± {r.wer_std:.1f} |")
    L += ["", "Notes: accuracy is sentence-level exact match; WER is corpus-level "
          "(sum of word substitutions+deletions+insertions between predicted and "
          "reference sentence / total reference words). Repeated k-fold folds share "
          "training data, so the Nadeau-Bengio corrected t-test is reported alongside "
          "the Wilcoxon test."]
    open(path, "w").write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="./cv_out")
    ap.add_argument("--signer-map", default=None,
                    help="CSV with columns file,signer for signer-disjoint GroupKFold")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="all", help="comma list or 'all'")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 folds, 3 epochs")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.quick:
        args.folds, args.repeats, args.epochs = 2, 1, 3
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logf = open(os.path.join(args.out, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    log(f"device={device}  args={vars(args)}")
    cache = {}

    def data_cache(pp):
        key = tuple(sorted(pp.items()))
        if key not in cache:
            X, y, classes, names, groups, info = load_dataset(
                args.data, args.T, args.min_per_class, args.signer_map, **pp)
            cache[key] = (X, y, classes, names, groups)
            if not pp:
                cache["info"] = info
        return cache[key]

    data_cache({})
    info = cache["info"]
    info["protocol"] = ("signer-disjoint GroupKFold" if args.signer_map else
                        f"repeated stratified {args.folds}-fold x {args.repeats} "
                        "(video-level; signer IDs not available)")
    log(json.dumps(info, indent=1))

    table = MODELS if args.models == "all" else {k: MODELS[k] for k in args.models.split(",")}
    fold_df, preds = run_cv(table, data_cache, args, device, log, "main")
    fold_df.to_csv(os.path.join(args.out, "fold_metrics.csv"), index=False)
    preds.to_csv(os.path.join(args.out, "predictions.csv"), index=False)
    summ = summarise(fold_df)
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    n = info["n_videos"]
    n_test = n / args.folds
    st = stats_vs(fold_df, preds, "AMTF-KP", n - n_test, n_test) \
        if "AMTF-KP" in table and len(table) > 1 else pd.DataFrame()
    st.to_csv(os.path.join(args.out, "table6_stats.csv"), index=False)

    abl = None
    if args.ablation:
        abl_df, _ = run_cv(ABLATIONS, data_cache, args, device, log, "ablation")
        abl_df.to_csv(os.path.join(args.out, "ablation_folds.csv"), index=False)
        abl = summarise(abl_df)
        abl.to_csv(os.path.join(args.out, "ablation_summary.csv"), index=False)

    json.dump(info, open(os.path.join(args.out, "dataset_info.json"), "w"), indent=1)
    write_markdown(os.path.join(args.out, "RESULTS.md"), info, args, summ, fold_df, st, abl)
    log("\n" + open(os.path.join(args.out, "RESULTS.md")).read())


if __name__ == "__main__":
    main()
