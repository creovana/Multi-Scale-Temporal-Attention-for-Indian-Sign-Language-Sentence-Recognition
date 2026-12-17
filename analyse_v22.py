#!/usr/bin/env python3
"""Merge v21 runs and v22 runs into the v22 manuscript tables, statistics and figures.
Usage: analyse_v22.py V21_RUNS V22_RUNS OUTDIR
  V21_RUNS : results/runs of the v21 package (cv_m_*/, abl_*/)
  V22_RUNS : output directory of run_v22.py / run_all_v22.sh
Writes OUTDIR/v22_numbers.json, OUTDIR/v22_tables.md, CSVs and OUTDIR/figures/*.png"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import isl_cv as base

V21, V22, OUT = sys.argv[1:4]
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
N = {}; MD = []
KEY = ["repeat", "fold", "file"]

# ---------------------------------------------------------------- v21 standard-protocol runs
V21M = {"AMTF-KP": "AMTF-Net v21", "Transformer (single-scale)": "Transformer (base strategy)", "BiLSTM": "BiLSTM (base strategy)",
        "BiGRU": "BiGRU (base strategy)", "TCN": "TCN (base strategy)"}
FM, PR = [], []
for m, lab in V21M.items():
    d = os.path.join(V21, "cv_m_" + re.sub(r"[^A-Za-z0-9-]", "", m))
    f = pd.read_csv(os.path.join(d, "fold_metrics.csv")).assign(model=lab)
    p = pd.read_csv(os.path.join(d, "predictions.csv")).assign(model=lab)
    FM.append(f[["model", "repeat", "fold", "acc", "precision", "recall", "f1", "wer", "n_test", "n_correct"]]); PR.append(p[["model"] + KEY + ["true", "pred", "correct"]])
classes = sorted(set(PR[0].true))
ci = {c: i for i, c in enumerate(classes)}

# ---------------------------------------------------------------- v22 runs
def load(d):
    s = json.load(open(os.path.join(d, "spec.json")))
    f = pd.read_csv(os.path.join(d, "fold_metrics.csv"))
    pp = os.path.join(d, "predictions.csv")
    p = pd.read_csv(pp) if os.path.exists(pp) and os.path.getsize(pp) > 5 else pd.DataFrame()
    return s, f, p

RUNS = {}
for d in sorted(glob.glob(os.path.join(V22, "*__*"))):
    if os.path.exists(os.path.join(d, "spec.json")) and os.path.exists(os.path.join(d, "fold_metrics.csv")):
        s, f, p = load(d); RUNS[os.path.basename(d)] = (s, f, p, d)

# merge nested runs that were split over several jobs (…__from5)
parts = [k for k in RUNS if RUNS[k][0]["protocol"] == "nested"]
if len(parts) > 1:
    s0, f0, p0, d0 = RUNS[parts[0]]
    f0 = pd.concat([RUNS[k][1] for k in parts], ignore_index=True); p0 = pd.concat([RUNS[k][2] for k in parts], ignore_index=True)
    dirs = [RUNS[k][3] for k in parts]
    for k in parts: del RUNS[k]
    RUNS["nested__merged"] = (s0, f0, p0, dirs)

LOGITS = {}   # (label) -> {(r,f): (plain, tta)}
std_labels = []
for name, (s, f, p, d) in RUNS.items():
    if s["protocol"] not in ("standard", "nested"):
        continue
    lab = s["config"] if s["protocol"] == "standard" else "Nested selection"
    if len(f) < 10:
        print(f"note: {name} has {len(f)} folds")
    std_labels.append(lab)
    FM.append(f.assign(model=lab)[["model", "repeat", "fold", "acc", "precision", "recall", "f1", "wer", "n_test", "n_correct"]])
    PR.append(p.assign(model=lab)[["model"] + KEY + ["true", "pred", "correct"]])
    if "tta_acc" in f:
        g = f.assign(model=lab + " + TTA")
        g = g.assign(acc=g.tta_acc, precision=g.tta_precision, recall=g.tta_recall, f1=g.tta_f1, wer=g.tta_wer, n_correct=g.tta_n_correct)
        FM.append(g[["model", "repeat", "fold", "acc", "precision", "recall", "f1", "wer", "n_test", "n_correct"]])
        q = p.assign(model=lab + " + TTA", pred=p.pred_tta); q["correct"] = (q.pred == q.true).astype(int)
        PR.append(q[["model"] + KEY + ["true", "pred", "correct"]])
    LOGITS[lab] = {}
    for r_, f_ in zip(f.repeat, f.fold):
        dd = [x for x in (d if isinstance(d, list) else [d]) if os.path.exists(os.path.join(x, f"logits_r{r_}f{f_}.npy"))]
        if not dd: continue
        a = os.path.join(dd[0], f"logits_r{r_}f{f_}.npy"); b = os.path.join(dd[0], f"logits_tta_r{r_}f{f_}.npy")
        if os.path.exists(a):
            LOGITS[lab][(r_, f_)] = (np.load(a), np.load(b) if os.path.exists(b) else None)
    LOGITS[lab]["files"] = {k: g.file.tolist() for k, g in p.groupby(["repeat", "fold"], sort=False)}
    LOGITS[lab]["true"] = {k: g.true.tolist() for k, g in p.groupby(["repeat", "fold"], sort=False)}

FM = pd.concat(FM, ignore_index=True); PR = pd.concat(PR, ignore_index=True)


def fold_metrics_from_preds(P, lab):
    rows = []
    for (r_, f_), g in P.groupby(["repeat", "fold"]):
        m = base.metrics(g.true.map(ci).values, g.pred.map(ci).values, classes); m.update(model=lab, repeat=r_, fold=f_); rows.append(m)
    return pd.DataFrame(rows)


def logit_ensemble(labels, lab, use_tta=True):
    """Average log-probabilities of several pre-declared configurations (no selection)."""
    labels = [l for l in labels if l in LOGITS and len([k for k in LOGITS[l] if isinstance(k, tuple)]) == 10]
    if len(labels) < 2:
        return None
    rows = []
    for k in [k for k in LOGITS[labels[0]] if isinstance(k, tuple)]:
        L = sum((LOGITS[l][k][1] if (use_tta and LOGITS[l][k][1] is not None) else LOGITS[l][k][0]) for l in labels)
        files, true = LOGITS[labels[0]]["files"][k], LOGITS[labels[0]]["true"][k]
        for fl, t, pi in zip(files, true, L.argmax(1)):
            rows.append(dict(model=lab, repeat=k[0], fold=k[1], file=fl, true=t, pred=classes[pi], correct=int(classes[pi] == t)))
    P = pd.DataFrame(rows)
    return P, labels


ENS_DEF = {
    "AMTF-Net++ (ensemble of C1-C4 + TTA)": ["C1 gated+face", "C2 mean+face", "C3 mean+noface", "C4 mean+noface+part"],
    "Heterogeneous ensemble (C1-C4 + 4 baselines, new training strategy, TTA)": ["C1 gated+face", "C2 mean+face", "C3 mean+noface", "C4 mean+noface+part",
                                                                     "Transformer+aug", "BiGRU+aug", "BiLSTM+aug", "TCN+aug"],
}
for lab, members in ENS_DEF.items():
    out = logit_ensemble(members, lab)
    if out is not None and lab.startswith("Heterogeneous") and len(out[1]) <= 4:
        out = None
    if out is not None:
        P, used = out
        PR = pd.concat([PR, P], ignore_index=True); FM = pd.concat([FM, fold_metrics_from_preds(P, lab)], ignore_index=True)
        N[f"ENSMEMBERS|{lab}"] = ", ".join(used)

# v21 majority-vote ensemble for reference
P21 = PR[PR.model.isin(V21M.values())]
W = P21.pivot_table(index=KEY, columns="model", values="pred", aggfunc="first").reset_index()
from collections import Counter
def vote(r):
    cc = Counter(r[m] for m in V21M.values()); top = max(cc.values()); best = [k for k, v_ in cc.items() if v_ == top]
    return r["AMTF-Net v21"] if r["AMTF-Net v21"] in best else best[0]
W["pred"] = W.apply(vote, axis=1); W = W.merge(P21[P21.model == "AMTF-Net v21"][KEY + ["true"]], on=KEY)
W["model"] = "Ensemble of 5 (v21)"; W["correct"] = (W.pred == W.true).astype(int)
PR = pd.concat([PR, W[["model"] + KEY + ["true", "pred", "correct"]]], ignore_index=True)
FM = pd.concat([FM, fold_metrics_from_preds(W, "Ensemble of 5 (v21)")], ignore_index=True)

# ---------------------------------------------------------------- main table (standard protocol)
summ = FM.groupby("model")[["acc", "precision", "recall", "f1", "wer"]].agg(["mean", "std"])
cnt = FM.groupby("model")[["n_correct", "n_test"]].sum()
nf = FM.groupby("model").size()
summ = summ.sort_values(("acc", "mean"))
MD += ["## Table A. Standard protocol (the 10 v21 folds), mean ± SD over folds", "",
       "| Method | Folds | Acc | Precision | Recall | F1 | WER | Correct/tested |", "|---|---|---|---|---|---|---|---|"]
for m in summ.index:
    r = summ.loc[m]
    MD.append(f"| {m} | {nf[m]} | {r[('acc','mean')]:.1f} ± {r[('acc','std')]:.1f} | {r[('precision','mean')]:.1f} ± {r[('precision','std')]:.1f} | "
              f"{r[('recall','mean')]:.1f} ± {r[('recall','std')]:.1f} | {r[('f1','mean')]:.1f} ± {r[('f1','std')]:.1f} | "
              f"{r[('wer','mean')]:.1f} ± {r[('wer','std')]:.1f} | {int(cnt.loc[m,'n_correct'])}/{int(cnt.loc[m,'n_test'])} |")
    for c in ["acc", "precision", "recall", "f1", "wer"]:
        N[f"STD|{m}|{c}"] = f"{r[(c,'mean')]:.1f}"; N[f"STD|{m}|{c}_sd"] = f"{r[(c,'std')]:.1f}"
    N[f"STD|{m}|correct"] = int(cnt.loc[m, "n_correct"]); N[f"STD|{m}|tested"] = int(cnt.loc[m, "n_test"]); N[f"STD|{m}|folds"] = int(nf[m])
summ.to_csv(os.path.join(OUT, "v22_standard_summary.csv"))
FM.to_csv(os.path.join(OUT, "v22_fold_metrics.csv"), index=False); PR.to_csv(os.path.join(OUT, "v22_predictions.csv"), index=False)

# ---------------------------------------------------------------- paired statistics
n_train, n_test = 544, 136
def paired(ref, others, title):
    """Paired tests of ref vs each other method on the folds both have (10, or the 5 folds of repeat 1)."""
    if ref not in nf.index:
        return
    MD.extend(["", f"## {title}", "", "| Comparison | Folds | ΔAcc (pp) mean ± SD | Wins/Losses | Wilcoxon p | Corrected t p | McNemar (ref only / other only) p |", "|---|---|---|---|---|---|---|"])
    allst = []
    for o in others:
        if o not in nf.index or o == ref:
            continue
        ka = set(map(tuple, FM[FM.model == ref][["repeat", "fold"]].values)); kb = set(map(tuple, FM[FM.model == o][["repeat", "fold"]].values))
        common = ka & kb
        if len(common) < 5:
            continue
        sel = lambda D_: D_[[ (r_, f_) in common for r_, f_ in zip(D_.repeat, D_.fold)]]
        Fs = sel(FM[FM.model.isin([ref, o])]); Ps = sel(PR[PR.model.isin([ref, o])])
        st = base.stats_vs(Fs, Ps, ref, n_train, n_test); r = st.iloc[0]
        a_ = Fs[Fs.model == ref].sort_values(["repeat", "fold"]).n_correct.values; b_ = Fs[Fs.model == o].sort_values(["repeat", "fold"]).n_correct.values
        w, l = int((a_ > b_).sum()), int((a_ < b_).sum())
        MD.append(f"| {r.comparison} | {len(common)} | {r.mean_dAcc:+.2f} ± {r.sd_dAcc:.2f} | {w}/{l} | {base.fmt_p(r.wilcoxon_p)} | {base.fmt_p(r.corrected_t_p)} | "
                  f"{r.mcnemar_ref_only}/{r.mcnemar_other_only} {base.fmt_p(r.mcnemar_p)} |")
        k = f"PT|{ref}|{o}"
        N[k + "|d"] = f"{r.mean_dAcc:+.2f}"; N[k + "|sd"] = f"{r.sd_dAcc:.2f}"; N[k + "|wins"] = f"{w}/{l}"; N[k + "|n"] = len(common)
        N[k + "|wil_p"] = base.fmt_p(r.wilcoxon_p); N[k + "|ct_p"] = base.fmt_p(r.corrected_t_p); N[k + "|mc_p"] = base.fmt_p(r.mcnemar_p)
        N[k + "|mc"] = f"{r.mcnemar_ref_only}/{r.mcnemar_other_only}"
        allst.append(st)
    if allst:
        pd.concat(allst).to_csv(os.path.join(OUT, f"v22_stats_{re.sub(r'[^A-Za-z0-9]+', '_', ref)}.csv"), index=False)

HEAD = "AMTF-Net++ (ensemble of C1-C4 + TTA)"
if HEAD not in nf.index:
    HEAD = "C3 mean+noface + TTA" if "C3 mean+noface + TTA" in nf.index else None
if HEAD:
    paired(HEAD, list(V21M.values()) + ["Ensemble of 5 (v21)", "Nested selection + TTA", "Nested selection",
                                        "C1 gated+face", "C2 mean+face", "C3 mean+noface", "C4 mean+noface+part",
                                        "Transformer+aug + TTA", "BiGRU+aug + TTA", "BiLSTM+aug + TTA", "TCN+aug + TTA",
                                        "Heterogeneous ensemble (C1-C4 + 4 baselines, new training strategy, TTA)"], f"Table B. Paired tests: {HEAD} vs each method")
paired("C1 gated+face", ["AMTF-Net v21"], "Table B2. Same architecture, new training strategy (C1) vs base training strategy")
paired("C3 mean+noface", ["C3 +mirror", "C3 -affine", "C3 -handdrop", "C3 -masked resampling", "AMTF-Net v21"], "Table B3. Training-strategy ablation (remove-one from C3, repeat 1)")
paired("Nested selection + TTA", list(V21M.values()) + ["Ensemble of 5 (v21)", "AMTF-Net++ (ensemble of C1-C4 + TTA)"], "Table B5. Nested selection (repeat 1) vs v21 models")
for lab in ["Transformer+aug", "BiGRU+aug", "BiLSTM+aug", "TCN+aug"]:
    v21lab = {"Transformer+aug": "Transformer (base strategy)", "BiGRU+aug": "BiGRU (base strategy)", "BiLSTM+aug": "BiLSTM (base strategy)", "TCN+aug": "TCN (base strategy)"}[lab]
    paired(lab, [v21lab], f"Table B4. {lab} vs same model with base training strategy")

# ---------------------------------------------------------------- nested selection record
for name, (s, f, p, d) in RUNS.items():
    if s["protocol"] == "nested":
        MD += ["", "## Nested selection: configuration chosen in each outer fold (inner 3-fold CV on training data only)", "",
               "| Repeat | Fold | Selected | Inner accuracies | Outer acc | Outer acc + TTA |", "|---|---|---|---|---|---|"]
        for _, r in f.sort_values(["repeat", "fold"]).iterrows():
            inner = json.loads(r.inner); MD.append(f"| {r['repeat']} | {r['fold']} | {r.selected} | " + ", ".join(f"{k.split()[0]} {v_:.1f}" for k, v_ in inner.items()) + f" | {r.acc:.1f} | {r.tta_acc:.1f} |")
        N["NEST|selected"] = "; ".join(f"{k} ×{v_}" for k, v_ in f.selected.value_counts().items())

# ---------------------------------------------------------------- protocol ladder
LADDER = []
def add(level, name, desc, f, col="acc", unit="video"):
    LADDER.append(dict(level=level, protocol=name, description=desc, acc=f[col].mean(), sd=f[col].std() if len(f) > 1 else np.nan, n=len(f), unit=unit,
                       correct=int(f.n_correct.sum()) if "n_correct" in f else None, tested=int(f.n_test.sum()) if "n_test" in f else None))
for name, (s, f, p, d) in RUNS.items():
    pr_ = s["protocol"]
    if pr_ == "style":
        for _, r in f.iterrows():
            add("strict", f"Cross-style: test on {r.heldout}", f"train on the other recording style ({s['config']})", f[f.heldout == r.heldout])
    elif pr_ == "naming":
        f[["heldout", "acc", "n_correct", "n_test", "n_heldout_total", "n_train"]].to_csv(os.path.join(OUT, "v22_naming_groups.csv"), index=False)
        add("strict", "Leave-one-naming-group-out", f"session proxy, {len(f)} groups, pooled ({s['config']})",
            pd.DataFrame(dict(acc=[100 * f.n_correct.sum() / f.n_test.sum()], n_correct=[f.n_correct.sum()], n_test=[f.n_test.sum()])))
    elif pr_ == "L1_globalnorm":
        add("liberal", "L1 global normalisation", "standardisation statistics include test videos", f)
    elif pr_ == "L2_oracle":
        add("liberal", "L2 oracle epoch", "best test accuracy over epochs (every 5)", f, "oracle_acc")
    elif pr_ == "L3_augsplit":
        add("liberal", "L3 augment-then-split", "5 augmented copies made before the split", f, unit="copy")
    elif pr_ == "L4_clipsplit":
        add("liberal", "L4 clip-level split", "5 overlapping clips per video split at random", f, unit="clip")
    elif pr_ == "L5_framesplit":
        add("liberal", "L5 frame-level split", "single frames split at random", f, unit="frame")
    elif pr_ == "L6_resub":
        add("liberal", "L6 resubstitution", "trained and tested on the same videos", f)
if "Nested selection + TTA" in nf.index:
    add("strict", f"Nested CV ({int(nf['Nested selection + TTA'])} outer folds)", "configuration chosen on inner folds only; + TTA", FM[FM.model == "Nested selection + TTA"])
if "C3 mean+noface" in nf.index:
    add("standard", "Repeated stratified 5-fold × 2", "C3, single model, no TTA", FM[FM.model == "C3 mean+noface"])
# post-hoc best-of-candidates chosen on the test fold (leaky)
cand = [l for l in ["C1 gated+face", "C2 mean+face", "C3 mean+noface", "C4 mean+noface+part"] if nf.get(l, 0) == 10]
if len(cand) >= 2:
    piv = FM[FM.model.isin(cand)].pivot_table(index=["repeat", "fold"], columns="model", values="acc")
    add("liberal", "L2b best configuration per test fold", f"max over {len(cand)} candidates chosen on test", pd.DataFrame(dict(acc=piv.max(1).values)))
LD = pd.DataFrame(LADDER)
if len(LD):
    order = {"strict": 0, "standard": 1, "liberal": 2}
    LD = LD.sort_values(["level", "acc"], key=lambda s_: s_.map(order) if s_.name == "level" else s_).reset_index(drop=True)
    LD.to_csv(os.path.join(OUT, "v22_protocol_ladder.csv"), index=False)
    MD += ["", "## Table C. Same recognition pipeline under strict, standard and liberal (LEAKY) protocols", "",
           "| Level | Protocol | What is done | Unit | Accuracy (%) | n |", "|---|---|---|---|---|---|"]
    for _, r in LD.iterrows():
        sd = "" if r.sd != r.sd else f" ± {r.sd:.1f}"
        MD.append(f"| {r.level} | {r.protocol} | {r.description} | {r.unit} | {r.acc:.1f}{sd} | {r.n} |")
        N[f"LAD|{r.protocol}|acc"] = f"{r.acc:.1f}"; N[f"LAD|{r.protocol}|sd"] = "" if r.sd != r.sd else f"{r.sd:.1f}"
    # figure
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(LD) + 1.2))
    col = {"strict": "#1F618D", "standard": "#7D3C98", "liberal": "#B03A2E"}
    yy = np.arange(len(LD))[::-1]
    ax.barh(yy, LD.acc, xerr=LD.sd.fillna(0), color=[col[l] for l in LD.level], capsize=2)
    ax.set_yticks(yy); ax.set_yticklabels(LD.protocol, fontsize=8)
    for y_, a_ in zip(yy, LD.acc): ax.text(a_ + 1.5, y_, f"{a_:.1f}", va="center", fontsize=8)
    ax.set_xlim(0, 110); ax.set_xlabel("Accuracy (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col[k], label=k + (" (leaky — not valid accuracy)" if k == "liberal" else "")) for k in col], fontsize=8, loc="lower right")
    ax.set_title("One pipeline, three evaluation regimes", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "F8_protocol_ladder.png"), dpi=220); plt.close()

# ---------------------------------------------------------------- figure: standard-protocol comparison
show = [m for m in ["TCN (base strategy)", "BiLSTM (base strategy)", "BiGRU (base strategy)", "Transformer (base strategy)", "AMTF-Net v21", "Ensemble of 5 (v21)",
                    "C1 gated+face", "C3 mean+noface", "Nested selection + TTA", "AMTF-Net++ (ensemble of C1-C4 + TTA)",
                    "Heterogeneous ensemble (C1-C4 + 4 baselines, new training strategy, TTA)"] if nf.get(m, 0) == 10]
if show:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    mu = [summ.loc[m, ("acc", "mean")] for m in show]; sd = [summ.loc[m, ("acc", "std")] for m in show]
    colors = ["#95A5A6" if ("v21" in m or "base strategy" in m) else "#B03A2E" for m in show]
    ax.bar(range(len(show)), mu, yerr=sd, capsize=3, color=colors)
    for i, v_ in enumerate(mu): ax.text(i, v_ + sd[i] + 0.8, f"{v_:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(show))); ax.set_xticklabels([m.replace(" (", "\n(").replace("Heterogeneous ensemble\n", "Heterog. ens.\n") for m in show], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Accuracy (%)"); ax.set_title("Standard protocol: base training strategy (grey) vs AMTF-Net++ training strategy (red), mean ± SD over 10 folds", fontsize=9.5)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "F9_v22_comparison.png"), dpi=220); plt.close()

json.dump(N, open(os.path.join(OUT, "v22_numbers.json"), "w"), indent=0, ensure_ascii=False)
open(os.path.join(OUT, "v22_tables.md"), "w").write("\n".join(MD) + "\n")
print("\n".join(MD))
