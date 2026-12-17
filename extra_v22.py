#!/usr/bin/env python3
"""Supplementary v22 analyses: model size / FLOPs, accuracy by recording style, per-sentence F1,
top confusions and the per-fold figure for the headline system.
Usage: extra_v22.py FEATURES_DIR OUTDIR   (OUTDIR = the directory written by analyse_v22.py)"""
import json, os, sys
import numpy as np, pandas as pd, torch
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import isl_cv as base, isl_v22 as v

DATA, OUT = sys.argv[1:3]
N = json.load(open(os.path.join(OUT, "v22_numbers.json")))
PR = pd.read_csv(os.path.join(OUT, "v22_predictions.csv")); FM = pd.read_csv(os.path.join(OUT, "v22_fold_metrics.csv"))
HEAD = "AMTF-Net++ (ensemble of C1-C4 + TTA)"
if HEAD not in set(PR.model): HEAD = "C3 mean+noface + TTA"
N["HEAD"] = HEAD

# ---- size / FLOPs
from torch.utils.flop_counter import FlopCounterMode
for name in ["C1 gated+face", "C2 mean+face", "C3 mean+noface", "C4 mean+noface+part"]:
    c = v.CONFIGS[name]; din = 778 if c["face"] else 658
    net = v.make_model(c, din, 98).eval(); x = torch.randn(1, 64, din)
    with FlopCounterMode(display=False) as fc: net(x)
    N[f"SIZE|{name}|params"] = f"{sum(p.numel() for p in net.parameters()) / 1e6:.3f}"
    N[f"SIZE|{name}|gflops"] = f"{fc.get_total_flops() / 1e9:.3f}"
# timing of one forward pass (CPU, 1 thread) for the ensemble with TTA
torch.set_num_threads(1)
import time
nets = []
for name in ["C1 gated+face", "C2 mean+face", "C3 mean+noface", "C4 mean+noface+part"]:
    c = v.CONFIGS[name]; nets.append((v.make_model(c, 778 if c["face"] else 658, 98).eval(), 778 if c["face"] else 658))
with torch.no_grad():
    for net, din in nets: net(torch.randn(5, 64, din))
    t0 = time.perf_counter()
    for _ in range(20):
        for net, din in nets: net(torch.randn(5, 64, din))
    N["SIZE|ens_tta_ms"] = f"{(time.perf_counter() - t0) / 20 * 1000:.1f}"

# ---- recording style per video
D = v.load_struct(DATA)
meta = D["meta"].set_index("file")
def by_style(model):
    P1 = PR[(PR.model == model) & (PR.repeat == 1)].set_index("file").join(meta)
    return {s: (100 * g.correct.mean(), len(g)) for s, g in P1.groupby("rec")}, P1
for m, k in [("AMTF-Net v21", "base"), (HEAD, "head")]:
    if m in set(PR.model):
        res, P1 = by_style(m)
        for s, (a, n_) in res.items(): N[f"STYLE|{k}|{s}"] = f"{a:.1f}"; N[f"STYLE|{k}|{s}|n"] = n_
        for nm, g in P1.groupby("naming"): N[f"NAMING|{k}|{nm}"] = f"{100 * g.correct.mean():.1f}"; N[f"NAMING|{k}|{nm}|n"] = len(g)
for nm, g in meta.groupby("naming"): N[f"NAMINGCOUNT|{nm}"] = len(g)

# ---- per-sentence F1 and confusions of the headline system (repeat 1)
from sklearn.metrics import precision_recall_fscore_support
P1 = PR[(PR.model == HEAD) & (PR.repeat == 1)]
classes = sorted(set(P1.true))
_, _, f1c, _ = precision_recall_fscore_support(P1.true, P1.pred, labels=classes, zero_division=0)
pc = pd.DataFrame(dict(cls=classes, f1=100 * f1c)).sort_values("f1")
pc.to_csv(os.path.join(OUT, "v22_per_sentence_f1.csv"), index=False)
N["F1|zero"] = int((pc.f1 == 0).sum()); N["F1|ge80"] = int((pc.f1 >= 80).sum()); N["F1|median"] = f"{pc.f1.median():.1f}"
pretty = lambda c: c.replace("_", " ").replace(" .", ".").strip().capitalize()
conf = P1[P1.true != P1.pred].groupby(["true", "pred"]).size().sort_values(ascending=False)
N["CONF|top"] = "; ".join(f"“{pretty(t)}” → “{pretty(p)}” ({n_})" for (t, p), n_ in conf.head(4).items())
P0 = PR[(PR.model == "AMTF-Net v21") & (PR.repeat == 1)]
_, _, f0, _ = precision_recall_fscore_support(P0.true, P0.pred, labels=classes, zero_division=0)
N["F1|base_zero"] = int((f0 == 0).sum()); N["F1|base_median"] = f"{np.median(100 * f0):.1f}"

# ---- figure: per-fold accuracy
fig, ax = plt.subplots(figsize=(8, 3.5)); xs = np.arange(1, 11)
show = [("AMTF-Net v21", "#7F8C8D", "-", 1.2), ("Ensemble of 5 (v21)", "#2874A6", "--", 1.2),
        ("C3 mean+noface", "#E67E22", "-", 1.2), (HEAD, "#B03A2E", "-", 2.4)]
for m, col, ls, lw in show:
    g = FM[FM.model == m].sort_values(["repeat", "fold"])
    if len(g) == 10:
        ax.plot(xs, g.acc.values, marker="o", ms=4, c=col, ls=ls, lw=lw, label=m.replace("AMTF-Net v21", "AMTF-Net (base)").replace("Ensemble of 5 (v21)", "Ensemble of 5 (base strategy)").replace("C3 mean+noface", "AMTF-Net++ C3 (single model)").replace(HEAD, "AMTF-Net++ (ensemble + TTA)"))
ax.set_xticks(xs); ax.set_xticklabels([f"R{r}F{f}" for r in (1, 2) for f in range(1, 6)], fontsize=8)
ax.set_ylabel("Accuracy (%)"); ax.legend(fontsize=7.5, ncol=2, loc="lower right"); ax.set_title("Accuracy on each of the 10 paired folds", fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "F10_per_fold_v22.png"), dpi=220); plt.close()

# ---- figure: per-sentence F1 base vs head
fig, ax = plt.subplots(figsize=(5.5, 3.3))
ax.hist([100 * f0, pc.set_index("cls").loc[classes].f1.values], bins=np.arange(0, 105, 10), label=["AMTF-Net (base)", "AMTF-Net++"], color=["#95A5A6", "#B03A2E"])
ax.set_xlabel("Per-sentence F1 (%)"); ax.set_ylabel("Number of sentences"); ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Per-sentence F1 (repeat 1, each video tested once)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "F11_per_sentence_v22.png"), dpi=220); plt.close()

json.dump(N, open(os.path.join(OUT, "v22_numbers.json"), "w"), indent=0, ensure_ascii=False)
print({k: v_ for k, v_ in N.items() if k.split("|")[0] in ("SIZE", "STYLE", "NAMING", "NAMINGCOUNT", "F1", "CONF", "HEAD")})
