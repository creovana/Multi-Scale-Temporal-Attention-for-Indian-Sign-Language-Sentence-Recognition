#!/usr/bin/env python3
"""
AMTF-Net++ (manuscript v22): improved training strategy + multi-protocol evaluation
==================================================================================
Builds on isl_cv.py (v21).  Everything here is additive: the v21 models, folds and
metrics are imported unchanged so that the new results are paired with the v21 runs.

What is new
  1. Structured landmark tensors (T x 87 joints x 3) instead of a flat feature vector,
     so that augmentation can act on geometry:
       - left/right mirroring with joint re-indexing (pose, face, hands swapped)
       - random in-plane rotation, anisotropic scale, shear, translation
       - temporal crop-and-stretch, hand drop-out spans, coordinate noise
     Features (global coordinates, wrist-local hand shape, hand flags, velocities,
     D = 778 with face / 718 without) are computed on the fly in torch.
  2. Missing-aware temporal resampling (missing hands are not linearly blended with
     zeros when a video is resampled to T frames).
  3. Optional part-wise frame encoder (body / left hand / right hand).
  4. Seed ensembles and test-time augmentation (temporal crops).
  5. Evaluation protocols (see PROTOCOLS below):
       strict   : nested CV (configuration chosen on inner folds only),
                  cross-recording-style hold-out, naming-group (session proxy) hold-out
       standard : repeated stratified 5-fold x 2 (identical folds to v21)
       liberal  : deliberately leaky protocols, run ONLY to quantify how much common
                  evaluation mistakes inflate accuracy.  They are labelled as leaky in
                  every output file and must never be reported as model accuracy.
"""
import math, os, random, re, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import isl_cv as base  # noqa: E402  (v21 library: models, metrics, splits, statistics)

FEAT_DIM = base.FEAT_DIM
FACE_SUBSET = base.FACE_SUBSET
UPPER_POSE = base.UPPER_POSE
NJ_POSE, NJ_FACE, NJ_HAND = 25, 20, 21
SL_POSE = slice(0, 25); SL_FACE = slice(25, 45); SL_LH = slice(45, 66); SL_RH = slice(66, 87)
NJ = 87

# mirror permutation: swap symmetric pose joints, symmetric face-subset joints, and the hands
POSE_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
              (17, 18), (19, 20), (21, 22), (23, 24)]
# positions inside FACE_SUBSET: 33<->263, 61<->291, 70<->300, 78<->308, 105<->334, 133<->362, 37<->267
FACE_PAIRS = [(6, 12), (7, 14), (8, 15), (9, 16), (10, 17), (11, 18), (19, 13)]
MIRROR = np.arange(NJ)
for a, b in POSE_PAIRS:
    MIRROR[a], MIRROR[b] = b, a
for a, b in FACE_PAIRS:
    MIRROR[25 + a], MIRROR[25 + b] = 25 + b, 25 + a
MIRROR[45:66], MIRROR[66:87] = np.arange(66, 87), np.arange(45, 66)


# ----------------------------------------------------------------------------
# Data: structured landmarks
# ----------------------------------------------------------------------------
def video_meta(fname, n_frames):
    """Recording style and naming group from the file name (metadata only, never a model input)."""
    c, v = fname[:-4].split("__", 1)
    vb = re.sub(r"\s*\(\d+\)$", "", v).strip()
    norm = lambda s: re.sub(r"[^a-z ]", "", s.lower().replace("_", " ")).split()
    rec = "fixed-length" if (n_frames % 25 == 0 and norm(vb) == norm(c)) else "natural-length"
    if re.match(r"^MVI_\d+", v):
        naming = "camera-id"
    elif norm(vb) == norm(c):
        naming = "full-sentence"
    elif re.search(r"\(\d+\)$", v):
        naming = "keyword-indexed"
    else:
        naming = "other"
    return rec, naming


def masked_resample(C, M, T_out):
    """C (T,J,3) coords, M (T,J) validity -> resampled to T_out; invalid frames are not blended in."""
    T = C.shape[0]
    if T == 1:
        return np.repeat(C, T_out, 0), np.repeat(M, T_out, 0)
    src = np.linspace(0, T - 1, T_out)
    lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, T - 1); w = (src - lo)[:, None]
    m_lo, m_hi = M[lo].astype(np.float32), M[hi].astype(np.float32)
    wl, wh = (1 - w) * m_lo, w * m_hi
    den = wl + wh
    num = wl[..., None] * C[lo] + wh[..., None] * C[hi]
    Mo = den >= 0.5
    Co = np.where(den[..., None] > 0, num / np.maximum(den, 1e-6)[..., None], 0.0)
    Co[~Mo] = 0.0
    return Co.astype(np.float32), Mo


def structure(arr, T_out, masked=True):
    """(T,1662) MediaPipe vector -> shoulder-normalised coords (T_out,87,3) and joint mask (T_out,87)."""
    T = arr.shape[0]
    pose = arr[:, :132].reshape(T, 33, 4)[:, :, :3]
    face = arr[:, 132:1536].reshape(T, 468, 3)
    lh = arr[:, 1536:1599].reshape(T, 21, 3)
    rh = arr[:, 1599:1662].reshape(T, 21, 3)
    oks = [np.abs(p).sum(axis=(1, 2)) > 0 for p in (pose, face, lh, rh)]
    ls, rs = pose[:, 11], pose[:, 12]
    center = (ls + rs) / 2.0
    scale = np.linalg.norm((ls - rs)[:, :2], axis=1)
    c = base.ffill_scalar(center, oks[0]); s = base.ffill_scalar(scale, oks[0] & (scale > 1e-4))
    if c is None: c = np.full((T, 3), 0.5, np.float32)
    if s is None: s = np.full(T, 0.25, np.float32)
    s = np.maximum(s, 1e-3)
    parts = [pose[:, UPPER_POSE], face[:, FACE_SUBSET], lh, rh]
    C = np.concatenate([(p - c[:, None, :]) / s[:, None, None] for p in parts], 1)
    M = np.concatenate([np.repeat(ok[:, None], p.shape[1], 1) for ok, p in zip(oks, parts)], 1)
    C[~M] = 0.0
    C = np.clip(C, -10, 10).astype(np.float32)
    if masked:
        return masked_resample(C, M, T_out)
    Cr = base.resample(C.reshape(T, -1), T_out).reshape(T_out, NJ, 3).astype(np.float32)
    Mr = base.resample(M.astype(np.float32), T_out) > 0
    return Cr, Mr


def load_struct(data_dir, T_out=64, min_per_class=5, masked=True, keep_raw=False):
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".npy") and "__" in f)
    Cs, Ms, labels, names, meta, raws = [], [], [], [], [], []
    for f in files:
        arr = np.load(os.path.join(data_dir, f))
        if arr.ndim != 2 or arr.shape[1] != FEAT_DIM or arr.shape[0] < 2:
            continue
        C, M = structure(arr.astype(np.float32), T_out, masked)
        Cs.append(C); Ms.append(M); labels.append(f.split("__")[0]); names.append(f)
        rec, naming = video_meta(f, arr.shape[0])
        meta.append(dict(file=f, frames=arr.shape[0], rec=rec, naming=naming))
        if keep_raw:
            raws.append(arr.astype(np.float32))
    counts = pd.Series(labels).value_counts()
    keep = set(counts[counts >= min_per_class].index)
    sel = [i for i, l in enumerate(labels) if l in keep]
    classes = sorted(keep)
    D = dict(C=np.stack([Cs[i] for i in sel]), M=np.stack([Ms[i] for i in sel]),
             y=np.array([classes.index(labels[i]) for i in sel]),
             names=[names[i] for i in sel], classes=classes,
             meta=pd.DataFrame([meta[i] for i in sel]))
    if keep_raw:
        D["raw"] = [raws[i] for i in sel]
    return D


# ----------------------------------------------------------------------------
# Features (torch, on the fly)
# ----------------------------------------------------------------------------
def build_features(C, M, face=True, local=True, vel=True):
    """C (B,T,87,3), M (B,T,87) -> (B,T,D).  Same feature definition as v21."""
    Mf = M.float()
    parts = [C[:, :, SL_POSE]]
    if face:
        parts.append(C[:, :, SL_FACE])
    parts += [C[:, :, SL_LH], C[:, :, SL_RH]]
    B, T = C.shape[:2]
    feats = [torch.cat(parts, 2).reshape(B, T, -1)]
    if local:
        for sl in (SL_LH, SL_RH):
            h = C[:, :, sl]
            size = torch.linalg.norm(h[:, :, 9, :2] - h[:, :, 0, :2], dim=-1).clamp_min(1e-3)
            loc = (h - h[:, :, :1]) / size[..., None, None]
            loc = loc * Mf[:, :, sl][..., None]
            feats.append(loc.reshape(B, T, -1))
    feats.append(torch.stack([Mf[:, :, 45], Mf[:, :, 66]], -1))
    x = torch.cat(feats, -1).clamp(-10, 10)
    if vel:
        v = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1)
        x = torch.cat([x, v], -1)
    return x


def feature_groups(face=True, local=True, vel=True):
    """Index groups (body, left hand, right hand) of the feature vector for the part encoder."""
    nb = (NJ_POSE + (NJ_FACE if face else 0)) * 3
    idx = {"body": list(range(nb)), "lh": list(range(nb, nb + 63)), "rh": list(range(nb + 63, nb + 126))}
    o = nb + 126
    if local:
        idx["lh"] += list(range(o, o + 63)); idx["rh"] += list(range(o + 63, o + 126)); o += 126
    idx["lh"].append(o); idx["rh"].append(o + 1); o += 2
    if vel:
        for k in list(idx):
            idx[k] = idx[k] + [i + o for i in idx[k]]
        o *= 2
    return idx, o


# ----------------------------------------------------------------------------
# Augmentation on landmark geometry
# ----------------------------------------------------------------------------
MIRROR_T = torch.tensor(MIRROR)


def augment_struct(C, M, cfg):
    C = C.clone(); M = M.clone()
    B, T = C.shape[:2]
    dev = C.device
    if cfg.get("mirror", True):
        sel = torch.rand(B, device=dev) < 0.5
        if sel.any():
            Cm = C[sel][:, :, MIRROR_T.to(dev)]; Cm[..., 0] = -Cm[..., 0]
            C[sel] = Cm; M[sel] = M[sel][:, :, MIRROR_T.to(dev)]
    if cfg.get("affine", True):
        ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(cfg.get("rot_deg", 15))
        sx = 1 + 0.1 * torch.randn(B, device=dev); sy = 1 + 0.1 * torch.randn(B, device=dev)
        sh = (torch.rand(B, device=dev) * 2 - 1) * 0.1
        cos, sin = torch.cos(ang), torch.sin(ang)
        R = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
        S = torch.diag_embed(torch.stack([sx, sy], -1))
        Sh = torch.eye(2, device=dev).repeat(B, 1, 1); Sh[:, 0, 1] = sh
        A = R @ S @ Sh                                            # B,2,2
        xy = torch.einsum("btjc,bdc->btjd", C[..., :2], A)
        xy = xy + 0.1 * (torch.rand(B, 1, 1, 2, device=dev) * 2 - 1)
        C = torch.cat([xy, C[..., 2:] * (1 + 0.1 * torch.randn(B, 1, 1, 1, device=dev))], -1)
    if cfg.get("hand_drop", True):
        for sl in (SL_LH, SL_RH):
            for i in torch.nonzero(torch.rand(B) < 0.15).flatten().tolist():
                L = random.randint(1, max(1, int(0.3 * T))); st = random.randint(0, T - L)
                M[i, st:st + L, sl] = False
    C = C + cfg.get("noise", 0.01) * torch.randn_like(C)
    C = C * M[..., None].float()
    if cfg.get("crop", True):
        Co, Mo = torch.empty_like(C), torch.empty_like(M)
        for i in range(B):
            L = random.randint(int(0.8 * T), T); st = random.randint(0, T - L)
            seg = C[i, st:st + L].reshape(L, -1).T.unsqueeze(0)
            Co[i] = F.interpolate(seg, size=T, mode="linear", align_corners=False)[0].T.reshape(T, NJ, 3)
            idx = torch.clamp(torch.round(torch.linspace(st, st + L - 1, T)).long(), 0, T - 1)
            Mo[i] = M[i, idx]
        C, M = Co * Mo[..., None].float(), Mo
    return C, M


def crop_view(C, M, frac, where):
    """Deterministic temporal crop for test-time augmentation."""
    T = C.shape[1]; L = max(2, int(round(frac * T)))
    st = {"start": 0, "mid": (T - L) // 2, "end": T - L}[where]
    seg = C[:, st:st + L].reshape(C.shape[0], L, -1).transpose(1, 2)
    Co = F.interpolate(seg, size=T, mode="linear", align_corners=False).transpose(1, 2).reshape(C.shape)
    idx = torch.clamp(torch.round(torch.linspace(st, st + L - 1, T)).long(), 0, T - 1)
    Mo = M[:, idx]
    return Co * Mo[..., None].float(), Mo


TTA_VIEWS = [(1.0, "mid"), (0.9, "start"), (0.9, "mid"), (0.9, "end"), (0.8, "mid")]


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class PartEncoder(nn.Module):
    """Body, left hand and right hand embedded separately, then merged (fewer cross-part weights)."""

    def __init__(self, groups, d, p=0.2):
        super().__init__()
        self.keys = list(groups)
        for k in self.keys:
            self.register_buffer(f"idx_{k}", torch.tensor(groups[k]))
        self.enc = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(len(groups[k])),
                                                   nn.Linear(len(groups[k]), d), nn.GELU(), nn.Dropout(p))
                                  for k in self.keys})
        self.merge = nn.Sequential(nn.Linear(d * len(self.keys), d), nn.GELU())

    def forward(self, x):
        return self.merge(torch.cat([self.enc[k](x[..., getattr(self, f"idx_{k}")]) for k in self.keys], -1))


class AMTFpp(base.AMTFKP):
    """AMTF-Net with an optional part-wise frame encoder (otherwise identical to v21 AMTF-KP)."""

    def __init__(self, din, n_cls, gated=True, part_groups=None, d=128, **kw):
        super().__init__(din, n_cls, d=d, gated=gated, **kw)
        if part_groups is not None:
            self.enc = PartEncoder(part_groups, d)
        self.word_head = None

    def add_word_head(self, n_words, d=128):
        self.word_head = nn.Linear(d, n_words)

    def embed(self, x):
        h = self.enc(x)
        T = h.size(1)
        outs = []
        for s, dn, br in zip(self.strides, self.down, self.branches):
            z = h if s == 1 else dn(h.transpose(1, 2)).transpose(1, 2)
            z = br(self.pe(z))
            if z.size(1) != T:
                z = F.interpolate(z.transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2)
            outs.append(z)
        S = torch.stack(outs, 2)
        if self.gated and len(outs) > 1:
            g = torch.softmax(self.gate(torch.cat(outs, -1)), -1)
            fused = (S * g.unsqueeze(-1)).sum(2)
        else:
            fused = S.mean(2)
        return self.pool(fused)

    def forward(self, x, with_words=False):
        z = self.embed(x)
        out = self.head(z)
        if with_words and self.word_head is not None:
            return out, self.word_head(z)
        return out


# word composition of every sentence class (set by the runner; used by the auxiliary word loss)
CLASS_WORDS = None


def set_classes(classes):
    global CLASS_WORDS
    CLASS_WORDS = [base.words(c) for c in classes]


# ----------------------------------------------------------------------------
# Configurations (all declared before any v22 run)
# ----------------------------------------------------------------------------
def cfg(**kw):
    c = dict(model="amtf", gated=True, face=True, local=True, vel=True, part=False,
             aug="struct", mirror=False, affine=True, hand_drop=True, crop=True, noise=0.01,
             rot_deg=15, epochs=60, lr=1e-3, wd=1e-2, batch=32, masked=True, word_aux=0.0)
    c.update(kw)
    return c


CONFIGS = {
    # candidate set for nested selection (new augmentation for all)
    "C1 gated+face": cfg(),
    "C2 mean+face": cfg(gated=False),
    "C3 mean+noface": cfg(gated=False, face=False),
    "C4 mean+noface+part": cfg(gated=False, face=False, part=True),
    # reference re-run of the base training strategy on the structured pipeline (v21 augmentation, no masking)
    "base training strategy": cfg(aug="v21", masked=False, epochs=60),
    # baselines trained with the new training strategy (to show the training strategy is not model specific)
    "Transformer+aug": cfg(model="transformer", gated=False, face=False),
    "BiGRU+aug": cfg(model="bigru", gated=False, face=False),
    "TCN+aug": cfg(model="tcn", gated=False, face=False),
    "BiLSTM+aug": cfg(model="bilstm", gated=False, face=False),
    # augmentation ablations of C3
    "C3 -affine": cfg(gated=False, face=False, affine=False),
    "C3 -handdrop": cfg(gated=False, face=False, hand_drop=False),
    "C3 -masked resampling": cfg(gated=False, face=False, masked=False),
    "C3 +mirror": cfg(gated=False, face=False, mirror=True),
}
CANDIDATES = ["C1 gated+face", "C2 mean+face", "C3 mean+noface", "C4 mean+noface+part"]


def make_model(c, din, n_cls):
    if c["model"] == "amtf":
        groups = feature_groups(c["face"], c["local"], c["vel"])[0] if c["part"] else None
        return AMTFpp(din, n_cls, gated=c["gated"], part_groups=groups)
    if c["model"] == "transformer":
        return base.TransformerCls(din, n_cls)
    if c["model"] == "bilstm":
        return base.RNNCls(din, n_cls, cell="lstm")
    if c["model"] == "bigru":
        return base.RNNCls(din, n_cls, cell="gru")
    if c["model"] == "tcn":
        return base.TCNCls(din, n_cls)
    raise ValueError(c["model"])


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def fit_predict(c, Ctr, Mtr, ytr, Cte, Mte, n_cls, seed, device="cpu", tta=False,
                yte=None, eval_every=0, norm_stats=None):
    """Train one model; return test logits (N,K).  If eval_every>0 and yte is given, also return
    the test accuracy after every `eval_every` epochs (used ONLY by the leaky oracle protocol)."""
    base.set_seed(seed)
    fk = dict(face=c["face"], local=c["local"], vel=c["vel"])
    Ctr = torch.as_tensor(Ctr); Mtr = torch.as_tensor(Mtr); Cte = torch.as_tensor(Cte); Mte = torch.as_tensor(Mte)
    with torch.no_grad():
        if norm_stats is None:
            Xtr0 = build_features(Ctr, Mtr, **fk)
            mu = Xtr0.mean((0, 1), keepdim=True); sd = Xtr0.std((0, 1), keepdim=True) + 1e-6
        else:
            mu, sd = norm_stats(fk)
    din = mu.shape[-1]
    model = make_model(c, din, n_cls)
    lam = c.get("word_aux", 0.0)
    if lam > 0:
        vocab = sorted({w for ws in CLASS_WORDS for w in ws})
        Wm = torch.zeros(n_cls, len(vocab))
        for k, ws in enumerate(CLASS_WORDS):
            for w in ws:
                Wm[k, vocab.index(w)] = 1.0
        model.add_word_head(len(vocab))
        Wm = Wm.to(device)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    nb = math.ceil(len(Ctr) / c["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=c["epochs"] * nb, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long)
    mu, sd = mu.to(device), sd.to(device)
    curve = []

    def predict(Cx, Mx, views=None):
        """Mean log-probability over the views; returns (plain_logits, tta_logits)."""
        model.eval(); plain, tt = [], []
        views = TTA_VIEWS if (tta and views is None) else (views or [(1.0, "mid")])
        with torch.no_grad():
            for i in range(0, len(Cx), 128):
                cb, mb = Cx[i:i + 128].to(device), Mx[i:i + 128].to(device)
                outs = []
                for frac, where in views:
                    cv, mv = (cb, mb) if frac == 1.0 else crop_view(cb, mb, frac, where)
                    outs.append(torch.log_softmax(model((build_features(cv, mv, **fk) - mu) / sd), -1))
                plain.append(outs[0].cpu()); tt.append(torch.stack(outs).mean(0).cpu())
        model.train()
        return torch.cat(plain).numpy(), torch.cat(tt).numpy()

    for ep in range(c["epochs"]):
        model.train()
        perm = torch.randperm(len(Ctr))
        for i in range(0, len(Ctr), c["batch"]):
            idx = perm[i:i + c["batch"]]
            cb, mb = Ctr[idx].to(device), Mtr[idx].to(device)
            if c["aug"] == "struct":
                cb, mb = augment_struct(cb, mb, c)
                xb = (build_features(cb, mb, **fk) - mu) / sd
            elif c["aug"] == "hybrid":  # landmark-level hand drop-out, then v21 feature augmentation
                cb, mb = augment_struct(cb, mb, dict(mirror=False, affine=False, hand_drop=True, noise=0.0, crop=False))
                xb = base.augment((build_features(cb, mb, **fk) - mu) / sd)
            else:  # v21 augmentation on standardised features
                xb = base.augment((build_features(cb, mb, **fk) - mu) / sd)
            yb = ytr_t[idx].to(device)
            if lam > 0:
                o, ow = model(xb, with_words=True)
                loss = lossf(o, yb) + lam * F.binary_cross_entropy_with_logits(ow, Wm[yb])
            else:
                loss = lossf(model(xb), yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
        if eval_every and yte is not None and ((ep + 1) % eval_every == 0 or ep + 1 == c["epochs"]):
            curve.append((ep + 1, float((predict(Cte, Mte, [(1.0, "mid")])[0].argmax(1) == yte).mean() * 100)))
    plain, tt = predict(Cte, Mte)
    if eval_every:
        return plain, curve
    return (plain, tt) if tta == "both" else (tt if tta else plain)


def fit_predict_ens(c, Ctr, Mtr, ytr, Cte, Mte, n_cls, seed, n_seeds=1, device="cpu"):
    """Average log-probabilities over n_seeds independently initialised models."""
    """Returns (plain, tta) log-probabilities, each averaged over the seeds."""
    P = T = 0
    for k in range(n_seeds):
        p, t = fit_predict(c, Ctr, Mtr, ytr, Cte, Mte, n_cls, seed + 1000 * k, device, tta="both")
        P, T = P + p, T + t
    return P / n_seeds, T / n_seeds


def standard_splits(y, folds=5, repeats=2, seed=42):
    """Exactly the v21 folds (RepeatedStratifiedKFold, seed 42)."""
    rskf = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    return [(i // folds, i % folds, tr, te) for i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y))]


def inner_select(c_names, C, M, y, n_cls, seed, k_inner=3, device="cpu", log=print, epochs=0):
    """Choose a configuration using ONLY the outer-training data (stratified k_inner-fold)."""
    skf = StratifiedKFold(n_splits=k_inner, shuffle=True, random_state=seed)
    yy = y.copy()
    scores = {}
    for name in c_names:
        accs = []
        for j, (tr, va) in enumerate(skf.split(np.zeros(len(yy)), yy)):
            cc = dict(CONFIGS[name]); cc["epochs"] = epochs or cc["epochs"]
            lg = fit_predict(cc, C[tr], M[tr], yy[tr], C[va], M[va], n_cls, seed + 7 * j, device)
            accs.append(float((lg.argmax(1) == yy[va]).mean() * 100))
        scores[name] = float(np.mean(accs))
        log(f"    inner {name:28s} {scores[name]:.2f}  {['%.1f' % a for a in accs]}")
    best = max(scores, key=scores.get)
    return best, scores
