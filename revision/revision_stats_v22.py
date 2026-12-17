#!/usr/bin/env python3
"""
revision_stats_v22.py - analyses added for the second-round revision (IJIES paper 20267503).
Uses only files already in the code package (no retraining):
  results_v22/v22_predictions.csv, results_v22/v22_fold_metrics.csv,
  runs_v22/standard__*/logits_tta_r*f*.npy, runs_v22/{style,naming,nested*,L3*,L4*}/predictions.csv

Produces (printed and written to OUTDIR):
  S1_per_fold_differences.csv   corrected resampled t-test, 95 % CI, Holm (15 comparisons), per-fold differences
  S2_mcnemar_per_repeat.csv     exact McNemar per repeat (each video once), Holm per repeat
  table7_holdouts.csv           scored/excluded videos and classes, class-balanced accuracy,
                                sentence-cluster bootstrap CI, standard-protocol accuracy on the same videos
  equal_budget_ensemble.csv     per-fold metrics of the ensemble of the 4 baselines (++ strategy, TTA)
  leaky_video_aggregation.csv   L3/L4 predictions aggregated to source videos (majority vote)
Usage: python revision_stats_v22.py PACKAGE_DIR OUTDIR
"""
import math, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support

PKG, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
R = os.path.join(PKG, "runs_v22")
P = pd.read_csv(os.path.join(PKG, "results_v22", "v22_predictions.csv"))
HEAD = "AMTF-Net++ (ensemble of C1-C4 + TTA)"
classes = sorted(set(P.true))
rng = np.random.default_rng(0)

def words(c): return c.replace("_", " ").replace(",", " ").replace(".", " ").lower().split()
def edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev = cur
    return d[len(b)]
def holm(ps):
    o = np.argsort(ps); prev = 0; adj = [0] * len(ps)
    for k, i in enumerate(o): prev = max(prev, min(1, (len(ps) - k) * ps[i])); adj[i] = prev
    return adj

# ---------------- equal-budget ensemble of the four ++ baselines (same pooling as MC-LLE)
def logit_ens(names, label):
    rows = []
    preds = {n: pd.read_csv(os.path.join(R, f"standard__{n}", "predictions.csv")) for n in names}
    for (r, f), g in preds[names[0]].groupby(["repeat", "fold"], sort=False):
        S = sum(np.load(os.path.join(R, f"standard__{n}", f"logits_tta_r{r}f{f}.npy")) for n in names)
        for n in names[1:]:
            assert preds[n][(preds[n].repeat == r) & (preds[n].fold == f)].file.tolist() == g.file.tolist()
        for fl, t, k in zip(g.file, g.true, S.argmax(1)):
            rows.append(dict(model=label, repeat=r, fold=f, file=fl, true=t, pred=classes[k], correct=int(classes[k] == t)))
    return pd.DataFrame(rows)
BL = logit_ens(["Transformer+aug", "BiGRU+aug", "BiLSTM+aug", "TCN+aug"], "Equal-budget baseline ensemble")
P = pd.concat([P, BL], ignore_index=True)
fm = []
for (r, f), g in BL.groupby(["repeat", "fold"]):
    pr, rc, f1, _ = precision_recall_fscore_support(g.true, g.pred, average="macro", zero_division=0, labels=np.unique(g.true))
    wer = 100 * sum(edit(words(a), words(b)) for a, b in zip(g.true, g.pred)) / sum(len(words(a)) for a in g.true)
    fm.append(dict(repeat=r, fold=f, acc=g.correct.mean() * 100, precision=pr * 100, recall=rc * 100, f1=f1 * 100, wer=wer, n_correct=g.correct.sum()))
fm = pd.DataFrame(fm); fm.to_csv(os.path.join(OUT, "equal_budget_ensemble.csv"), index=False)
print("Equal-budget baseline ensemble:", fm[["acc", "precision", "recall", "f1", "wer"]].agg(["mean", "std"]).round(1).to_dict(), int(fm.n_correct.sum()), "/ 1360")

# ---------------- S1 / S2
COMPS = [("AMTF-Net (base)", "AMTF-Net v21"), ("Transformer (base strategy)", "Transformer (base strategy)"),
         ("BiGRU (base strategy)", "BiGRU (base strategy)"), ("BiLSTM (base strategy)", "BiLSTM (base strategy)"),
         ("TCN (base strategy)", "TCN (base strategy)"), ("Majority vote of 5 base models", "Ensemble of 5 (v21)"),
         ("Transformer (++ strategy, TTA)", "Transformer+aug + TTA"), ("BiGRU (++ strategy, TTA)", "BiGRU+aug + TTA"),
         ("BiLSTM (++ strategy, TTA)", "BiLSTM+aug + TTA"), ("TCN (++ strategy, TTA)", "TCN+aug + TTA"),
         ("Equal-budget ensemble of the 4 ++ baselines (TTA)", "Equal-budget baseline ensemble"),
         ("C1", "C1 gated+face"), ("C2", "C2 mean+face"), ("C3", "C3 mean+noface"), ("C4", "C4 mean+noface+part")]
cnt = P.groupby(["model", "repeat", "fold"]).correct.sum().unstack("model")
n, f_ = 10, 1 / 10 + 136 / 544; tc = stats.t.ppf(.975, n - 1)
S1, S2 = [], []
for lab, m in COMPS:
    dc = cnt[HEAD] - cnt[m]; d = dc * 100 / 136; se = math.sqrt(f_) * d.std(ddof=1)
    p = 2 * stats.t.sf(abs(d.mean() / se), n - 1)
    wil = stats.wilcoxon(dc, zero_method="wilcox").pvalue if (dc != 0).any() else 1.0
    S1.append(dict(comparison=lab, mean=d.mean(), sd=d.std(ddof=1), ci_lo=d.mean() - tc * se, ci_hi=d.mean() + tc * se,
                   corrected_t_p=p, wins=int((d > 0).sum()), losses=int((d < 0).sum()), wilcoxon_p=wil,
                   **{f"R{r}F{k}": round(v, 2) for (r, k), v in d.items()}))
    rec = dict(comparison=lab)
    for r in (1, 2):
        A = P[(P.model == HEAD) & (P.repeat == r)].set_index("file").correct
        B = P[(P.model == m) & (P.repeat == r)].set_index("file").correct
        A, B = A.align(B, join="inner"); assert len(A) == 680
        n01, n10 = int(((A == 1) & (B == 0)).sum()), int(((A == 0) & (B == 1)).sum())
        rec.update({f"r{r}_only_ref": n01, f"r{r}_only_other": n10, f"r{r}_p": stats.binomtest(min(n01, n10), n01 + n10, .5).pvalue})
    S2.append(rec)
S1 = pd.DataFrame(S1); S1.insert(6, "holm_p", holm(S1.corrected_t_p.values))
S2 = pd.DataFrame(S2); S2["r1_holm"] = holm(S2.r1_p.values); S2["r2_holm"] = holm(S2.r2_p.values)
S1.to_csv(os.path.join(OUT, "S1_per_fold_differences.csv"), index=False); S2.to_csv(os.path.join(OUT, "S2_mcnemar_per_repeat.csv"), index=False)
print(S1.round(4).to_string()); print(S2.round(4).to_string())

# ---------------- Table 7
std = P[(P.model == "C3 mean+noface") & (P.repeat == 1)].set_index("file")
def bal(d): return d.groupby("true").correct.mean().mean() * 100
def boot(d, B=5000):
    g = {s: x.correct.values for s, x in d.groupby("true")}; ss = list(g); v = []
    for _ in range(B):
        v.append(np.concatenate([g[ss[i]] for i in rng.choice(len(ss), len(ss))]).mean() * 100)
    return np.percentile(v, [2.5, 97.5])
norm = lambda s: re.sub(r"[^a-z ]", "", s.lower().replace("_", " ")).split()
def naming(fn):
    c, v = fn[:-4].split("__", 1); vb = re.sub(r"\s*\(\d+\)$", "", v).strip()
    if re.match(r"^MVI_\d+", v): return "camera-id"
    if norm(vb) == norm(c): return "full-sentence"
    if re.search(r"\(\d+\)$", v): return "keyword-indexed"
    return "other"
allv = std.reset_index()[["file", "true"]]
st = pd.read_csv(os.path.join(R, "style__C3_mean+noface", "predictions.csv"))
allv["rec"] = np.where(allv.file.isin(set(st[st.heldout == "fixed-length"].file)), "fixed-length", "natural-length")
allv["naming"] = allv.file.map(naming)
nm = pd.read_csv(os.path.join(R, "naming__C3_mean+noface", "predictions.csv"))
T7 = []
def add(name, d, col=None, grp=None):
    lo, hi = boot(d); ref = std.loc[d.file]
    exc_v = exc_c = 0
    if col:
        te = allv[allv[col] == grp]; tr = allv[allv[col] != grp]; ex = te[~te.true.isin(set(tr.true))]
        exc_v, exc_c = len(ex), ex.true.nunique()
    T7.append(dict(holdout=name, scored=len(d), excluded_videos=exc_v, classes_scored=d.true.nunique(), excluded_classes=exc_c,
                   acc=d.correct.mean() * 100, balanced=bal(d), ci_lo=lo, ci_hi=hi, standard_same_videos=ref.correct.mean() * 100))
for h, g in st.groupby("heldout"): add("T2 test " + h, g, "rec", h)
for h, g in nm.groupby("heldout"): add("T3 " + h, g, "naming", h)
add("T3 pooled", nm)
ns = pd.concat([pd.read_csv(f) for f in sorted(__import__("glob").glob(os.path.join(R, "nested__*", "predictions.csv")))])
ns["correct"] = (ns.pred_tta == ns.true).astype(int); add("T1 nested + TTA", ns)
T7 = pd.DataFrame(T7); T7.to_csv(os.path.join(OUT, "table7_holdouts.csv"), index=False); print(T7.round(1).to_string())

# ---------------- leaky clip / copy predictions aggregated to source videos
rows = []
for d, nmz in [("L3_augsplit__C3_mean+noface", "L3"), ("L4_clipsplit__C3_mean+noface", "L4")]:
    p = pd.read_csv(os.path.join(R, d, "predictions.csv"))
    agg = p.groupby(["fold", "file"]).agg(true=("true", "first"), pred=("pred", lambda s: s.mode().iloc[0]))
    a = agg.groupby("fold").apply(lambda g: (g.true == g.pred).mean() * 100)
    rows.append(dict(protocol=nmz, sample_acc=p.correct.mean() * 100, video_acc_mean=a.mean(), video_acc_sd=a.std()))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "leaky_video_aggregation.csv"), index=False); print(pd.DataFrame(rows).round(2))
