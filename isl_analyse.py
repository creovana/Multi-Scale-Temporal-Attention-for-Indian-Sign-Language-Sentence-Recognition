"""Merge per-model and per-ablation CV runs into all paper tables, statistics, figures and numbers.json.
Usage: isl_analyse.py RUNS_DIR OUTDIR [FEATURES_DIR]   (RUNS_DIR contains cv_m_*/ and abl_*/ written by run_all.sh)"""
import os, sys, re, json, math, glob, numpy as np, pandas as pd, torch
from scipy import stats
from collections import Counter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patches as mp

S, OUT = sys.argv[1:3]; FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "isl_cv.py")).read(); src = src[:src.index('if __name__')] if 'if __name__' in src else src
ns = {"__name__": "isl"}; exec(compile(src, "isl_cv", "exec"), ns)
DATA = sys.argv[3] if len(sys.argv) > 3 else os.path.join(S, "results_extracted/dataset/extracted_features")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
N = {}
def put(k, v, d=None):
    if isinstance(v, (float, np.floating)):
        if v != v: N[k] = "—"
        elif k.endswith("_p"): N[k] = "<0.001" if v < 0.001 else f"{v:.3f}"
        else: N[k] = f"{v:.{d}f}" if d is not None else repr(float(v))
    else: N[k] = str(v)

MODELS = ["AMTF-KP", "Transformer (single-scale)", "BiLSTM", "BiGRU", "TCN"]
LABEL = {"AMTF-KP": "AMTF-Net (proposed)", "Transformer (single-scale)": "Transformer (single-scale)", "BiLSTM": "BiLSTM", "BiGRU": "BiGRU", "TCN": "TCN",
         "Ensemble": "Ensemble (5 deep models)", "kNN-1": "1-NN (pooled keypoints)", "Logistic": "Logistic regression (pooled)"}
tag = lambda m: re.sub(r"[^A-Za-z0-9-]", "", m)

# ── data, splits, metadata ─────────────────────────────────────────────
class A: pass
args = A(); args.folds, args.repeats, args.seed, args.T, args.min_per_class = 5, 2, 42, 64, 5
X, y, classes, names, groups, info = ns["load_dataset"](DATA, args.T, args.min_per_class)
splits = ns["make_splits"](y, None, args)
n_train = int(np.mean([len(tr) for _, _, tr, _ in splits])); n_test = int(np.mean([len(te) for _, _, _, te in splits]))
norm = lambda s: re.sub(r"[^a-z ]", "", s.lower().replace("_", " ")).split()
meta = []
for f in names:
    a = np.load(os.path.join(DATA, f)); c, v = f[:-4].split("__", 1); vb = re.sub(r"\s*\(\d+\)$", "", v).strip()
    lh = np.abs(a[:, 1536:1599]).sum(1) == 0; rh = np.abs(a[:, 1599:1662]).sum(1) == 0
    meta.append(dict(file=f, cls=c, frames=len(a), rec="fixed-length" if (len(a) % 25 == 0 and norm(vb) == norm(c)) else "natural-length",
                     lh_miss=lh.mean(), rh_miss=rh.mean(), both_miss=(lh & rh).mean()))
M = pd.DataFrame(meta).set_index("file")

# ── load deep-model runs ───────────────────────────────────────────────
F, P = [], []
for m in MODELS:
    d = os.path.join(S, f"cv_m_{tag(m)}")
    F.append(pd.read_csv(os.path.join(d, "fold_metrics.csv"))); P.append(pd.read_csv(os.path.join(d, "predictions.csv")))
F = pd.concat(F); P = pd.concat(P)
key = ["repeat", "fold", "file"]
# ensemble: majority vote of the 5 deep models (ties -> AMTF-KP)
W = P.pivot_table(index=key, columns="model", values="pred", aggfunc="first").reset_index()
def vote(r):
    c = Counter(r[m] for m in MODELS); top = max(c.values()); best = [k for k, v in c.items() if v == top]
    return r["AMTF-KP"] if r["AMTF-KP"] in best else best[0]
W["pred"] = W.apply(vote, axis=1); W = W.merge(P[P.model == "AMTF-KP"][key + ["true"]], on=key)
W["model"] = "Ensemble"; W["correct"] = (W.pred == W.true).astype(int)
EP = W[["model"] + key + ["true", "pred", "correct"]]
# non-deep baselines on identical folds
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
Fe = np.concatenate([X.mean(1), X.std(1), X[:, ::8].reshape(len(X), -1)], 1)
BP = []
for nm, mk in [("kNN-1", lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1))), ("Logistic", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)))]:
    for rep, fold, tr, te in splits:
        p = mk().fit(Fe[tr], y[tr]).predict(Fe[te])
        BP += [dict(model=nm, repeat=rep + 1, fold=fold + 1, file=names[i], true=classes[y[i]], pred=classes[pi], correct=int(y[i] == pi)) for i, pi in zip(te, p)]
BP = pd.DataFrame(BP)
ci = {c: i for i, c in enumerate(classes)}
def fold_metrics(PP):
    rows = []
    for (m, r, f), g in PP.groupby(["model", "repeat", "fold"]):
        mm = ns["metrics"](g.true.map(ci).values, g.pred.map(ci).values, classes); mm.update(model=m, repeat=r, fold=f); rows.append(mm)
    return pd.DataFrame(rows)
F = pd.concat([F, fold_metrics(EP), fold_metrics(BP)], ignore_index=True)
P = pd.concat([P, EP, BP], ignore_index=True)
ALL = MODELS + ["Ensemble", "kNN-1", "Logistic"]

# ── Table 3: summary ───────────────────────────────────────────────────
summ = F.groupby("model")[["acc", "precision", "recall", "f1", "wer"]].agg(["mean", "std"])
for m in ALL:
    for c in ["acc", "precision", "recall", "f1", "wer"]:
        put(f"T3|{m}|{c}", summ.loc[m, (c, "mean")], 1); put(f"T3|{m}|{c}_sd", summ.loc[m, (c, "std")], 1)
    g = F[F.model == m]; put(f"T3|{m}|correct", int(g.n_correct.sum())); put(f"T3|{m}|tested", int(g.n_test.sum()))
    put(f"T3|{m}|acc_min", g.acc.min(), 1); put(f"T3|{m}|acc_max", g.acc.max(), 1)

# ── Table 6: per-fold + statistics (AMTF-KP vs each) ───────────────────
order = F[F.model == "AMTF-KP"].sort_values(["repeat", "fold"])[["repeat", "fold"]].values.tolist()
for m in ALL:
    g = F[F.model == m].set_index(["repeat", "fold"]).acc
    for i, (r, f) in enumerate(order, 1): put(f"T6|{m}|f{i}", g.loc[(r, f)], 1)
st = ns["stats_vs"](F[F.model.isin(ALL)], P[P.model.isin(ALL)], "AMTF-KP", n_train, n_test)
for _, r in st.iterrows():
    o = r.comparison.split(" vs ", 1)[1]
    for c in ["mean_dAcc", "sd_dAcc", "wilcoxon_W", "effect_r", "corrected_t"]: put(f"ST|{o}|{c}", float(r[c]), 2)
    for c in ["wilcoxon_p", "corrected_t_p", "mcnemar_p"]: put(f"ST|{o}|{c.replace('_p', '')}_p", float(r[c]))
    put(f"ST|{o}|wins", int((F[F.model == "AMTF-KP"].sort_values(["repeat", "fold"]).acc.values.round(2) > F[F.model == o].sort_values(["repeat", "fold"]).acc.values.round(2)).sum()))
    put(f"ST|{o}|losses", int((F[F.model == "AMTF-KP"].sort_values(["repeat", "fold"]).acc.values.round(2) < F[F.model == o].sort_values(["repeat", "fold"]).acc.values.round(2)).sum()))
    put(f"ST|{o}|ref_only", int(r.mcnemar_ref_only)); put(f"ST|{o}|other_only", int(r.mcnemar_other_only))
st.to_csv(os.path.join(OUT, "table6_stats.csv"), index=False)
# ensemble vs AMTF-KP (ensemble as reference)
st2 = ns["stats_vs"](F[F.model.isin(["Ensemble", "AMTF-KP"])], P[P.model.isin(["Ensemble", "AMTF-KP"])], "Ensemble", n_train, n_test)
r = st2.iloc[0]; put("ENS|dAcc", float(r.mean_dAcc), 2); put("ENS|wilcoxon_p", float(r.wilcoxon_p)); put("ENS|corrected_t_p", float(r.corrected_t_p))

# ── Table 4: ablations ─────────────────────────────────────────────────
ABL = ["single scale (stride 1 only)", "no gated fusion (mean)", "no velocity features", "no face landmarks", "no wrist-local hand shape"]
AF, AP = [F[F.model == "AMTF-KP"].assign(model="full")], [P[P.model == "AMTF-KP"].assign(model="full")]
avail = []
for c in ABL:
    d = os.path.join(S, f"abl_{tag(c)}")
    if os.path.exists(os.path.join(d, "predictions.csv")):
        AF.append(pd.read_csv(os.path.join(d, "fold_metrics.csv"))); pp = pd.read_csv(os.path.join(d, "predictions.csv")); pp["correct"] = (pp.true == pp.pred).astype(int); AP.append(pp); avail.append(c)
AF = pd.concat(AF, ignore_index=True); AP = pd.concat(AP, ignore_index=True)
sa = ns["stats_vs"](AF, AP, "full", n_train, n_test) if avail else pd.DataFrame()
for c in ["full"] + avail:
    g = AF[AF.model == c]; put(f"T4|{c}|acc", g.acc.mean(), 1); put(f"T4|{c}|acc_sd", g.acc.std(), 1); put(f"T4|{c}|f1", g.f1.mean(), 1); put(f"T4|{c}|f1_sd", g.f1.std(), 1); put(f"T4|{c}|wer", g.wer.mean(), 1)
for _, r in sa.iterrows():
    o = r.comparison.split(" vs ", 1)[1]; put(f"T4|{o}|dacc", -float(r.mean_dAcc), 2); put(f"T4|{o}|wilcoxon_p", float(r.wilcoxon_p)); put(f"T4|{o}|corrected_t_p", float(r.corrected_t_p))
    put(f"T4|{o}|wins", int((AF[AF.model == "full"].sort_values(["repeat", "fold"]).acc.values.round(2) > AF[AF.model == o].sort_values(["repeat", "fold"]).acc.values.round(2)).sum()))
N["abl_avail"] = "|".join(avail)

# ── Table 5: complexity (real) ─────────────────────────────────────────
from torch.utils.flop_counter import FlopCounterMode
din = X.shape[2]
for m in MODELS:
    net = ns["MODELS"][m](din, len(classes)).eval(); x = torch.randn(1, args.T, din)
    with FlopCounterMode(display=False) as fc: net(x)
    put(f"T5|{m}|params", f"{sum(p.numel() for p in net.parameters()) / 1e6:.3f}"); put(f"T5|{m}|gflops", fc.get_total_flops() / 1e9, 3)
net = ns["MODELS"]["AMTF-KP"](din, len(classes))
parts = dict(enc=net.enc, branches=net.branches, down=net.down, gate=net.gate, pool=net.pool, head=net.head)
for k, mod in parts.items(): put(f"T5p|{k}", f"{sum(p.numel() for p in mod.parameters()) / 1e6:.3f}")
put("din", din); put("n_classes", len(classes)); put("n_videos", len(y)); put("n_train", n_train); put("n_test", n_test)

# ── dataset descriptives + error analysis (AMTF-KP, repeat 1: every video tested once) ──
P1 = P[(P.model == "AMTF-KP") & (P.repeat == 1)].set_index("file").join(M)
put("D|fixed", int((M["rec"] == "fixed-length").sum())); put("D|natural", int((M["rec"] == "natural-length").sum()))
put("D|frames_med", M.frames.median(), 0); put("D|frames_q1", M.frames.quantile(.25), 0); put("D|frames_q3", M.frames.quantile(.75), 0)
put("D|lh", 100 * M.lh_miss.mean(), 1); put("D|rh", 100 * M.rh_miss.mean(), 1); put("D|both", 100 * M.both_miss.mean(), 1); put("D|both50", int((M.both_miss > .5).sum()))
vc = pd.Series([n.split("__")[0] for n in names]).value_counts(); put("D|frames_max", int(M.frames.max())); put("D|frames_fixed_med", M[M["rec"]=="fixed-length"].frames.median(), 0); put("D|frames_nat_med", M[M["rec"]=="natural-length"].frames.median(), 0)
put("D|per_class_med", vc.median(), 0); put("D|per_class_min", vc.min()); put("D|per_class_max", vc.max())
for s_ in ["fixed-length", "natural-length"]:
    g = P1[P1["rec"] == s_]; put(f"D|acc_{s_}", 100 * g.correct.mean(), 1); put(f"D|n_{s_}", len(g))
P1["hand_bin"] = pd.qcut(P1.both_miss.rank(method="first"), 3, labels=["low", "medium", "high"])
for b in ["low", "medium", "high"]:
    g = P1[P1.hand_bin == b]; put(f"D|acc_hand_{b}", 100 * g.correct.mean(), 1); put(f"D|hand_{b}_range", f"{100*g.both_miss.min():.0f}–{100*g.both_miss.max():.0f}")
chi = stats.chi2_contingency(pd.crosstab(P1["rec"], P1.correct)); put("D|style_chi_p", chi[1])
rho = stats.spearmanr(P1.both_miss, P1.correct); put("D|hand_rho", rho[0], 3); put("D|hand_rho_p", rho[1])
for s_, k in [("fixed-length", "fixed"), ("natural-length", "nat")]:
    g = P1[P1["rec"] == s_]; put(f"D|both_med_{k}", 100 * g.both_miss.median(), 1)
    r_ = stats.spearmanr(g.both_miss, g.correct); put(f"D|hand_rho_{k}", r_[0], 3); put(f"D|hand_rho_{k}_p", r_[1])
from sklearn.metrics import precision_recall_fscore_support
pr, rc, f1c, sp = precision_recall_fscore_support(P1.true, P1.pred, labels=classes, zero_division=0)
pc = pd.DataFrame(dict(cls=classes, f1=100 * f1c, support=sp)).sort_values("f1")
put("D|f1_zero", int((pc.f1 == 0).sum())); put("D|f1_ge80", int((pc.f1 >= 80).sum())); put("D|f1_median", pc.f1.median(), 1)
pretty = lambda c: c.replace("_", " ").replace(" .", ".").strip().capitalize()
N["D|best5"] = "; ".join(f"{pretty(r.cls)} ({r.f1:.0f} %)" for _, r in pc.sort_values("f1", ascending=False).head(5).iterrows())
conf = P1[P1.true != P1.pred].groupby(["true", "pred"]).size().sort_values(ascending=False)
N["D|top_conf"] = "; ".join(f"“{pretty(t)}” → “{pretty(p)}” ({n})" for (t, p), n in conf.head(4).items())
# word overlap between confused pairs
ov = [len(set(norm(t)) & set(norm(p))) > 0 for (t, p) in conf.index for _ in range(conf[(t, p)])]
put("D|conf_shared_word", 100 * np.mean(ov), 1)

# ── figures ────────────────────────────────────────────────────────────
C_P, C_B, C_E = "#B03A2E", "#7F8C8D", "#2874A6"
def save(n): plt.tight_layout(); plt.savefig(os.path.join(FIG, n + ".png"), dpi=220, bbox_inches="tight"); plt.close()
# F1 architecture
fig, ax = plt.subplots(figsize=(10, 4.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.4)
def B(x, y_, w, h, t, fc): ax.add_patch(mp.FancyBboxPatch((x, y_), w, h, boxstyle="round,pad=0.03", fc=fc, ec="#34495E", lw=1)); ax.text(x + w / 2, y_ + h / 2, t, ha="center", va="center", fontsize=8)
def Ar(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#34495E", lw=1))
B(0.05, 1.6, 1.25, 1.2, "Sign video\n(RGB frames)", "#EAECEE"); B(1.55, 1.6, 1.45, 1.2, "MediaPipe\npose + face +\nleft/right hand\nlandmarks", "#FDEDEC")
B(3.25, 1.6, 1.45, 1.2, "Shoulder-centred\nnormalisation,\nwrist-local hands,\nvelocities, T = 64", "#FEF9E7")
B(4.95, 1.65, 1.0, 1.1, "Frame\nencoder\n(MLP, d=128)", "#EBF5FB")
for i, (s_, yy) in enumerate([(1, 3.2), (2, 2.0), (4, 0.8)]): B(6.25, yy, 1.35, 0.85, (f"stride {s_}\n2-layer Transformer" if s_ == 1 else f"stride {s_}\nconv ↓ + 2-layer\nTransformer, ↑ T"), "#D6EAF8")
B(7.9, 1.55, 0.95, 1.3, "Gated\nfusion\nsoftmax(W[·])", "#F9E79F"); B(9.0, 1.55, 0.95, 1.3, "Attention\npooling →\nclassifier\n(98 sentences)", "#D5F5E3")
Ar(1.3, 2.2, 1.55, 2.2); Ar(3.0, 2.2, 3.25, 2.2); Ar(4.7, 2.2, 4.95, 2.2)
for yy in (3.62, 2.42, 1.22): Ar(5.95, 2.2, 6.25, yy); Ar(7.6, yy, 7.9, 2.2)
Ar(8.85, 2.2, 9.0, 2.2)
ax.text(5, 0.1, "Hierarchical temporal attention: three resolutions (strides 1, 2, 4) fused by a content-adaptive gate", ha="center", fontsize=8.5, style="italic"); save("F1_architecture")
# F2 model comparison
order_m = ["kNN-1", "Logistic", "TCN", "BiLSTM", "BiGRU", "Transformer (single-scale)", "AMTF-KP", "Ensemble"]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, c, t in [(axs[0], "acc", "(a) Accuracy (%)"), (axs[1], "f1", "(b) Macro-F1 (%)"), (axs[2], "wer", "(c) WER (%) — lower is better")]:
    mu = [summ.loc[m, (c, "mean")] for m in order_m]; sd = [summ.loc[m, (c, "std")] for m in order_m]
    ax.bar(range(len(order_m)), mu, yerr=sd, capsize=3, color=[C_P if m == "AMTF-KP" else (C_E if m == "Ensemble" else C_B) for m in order_m])
    ax.set_xticks(range(len(order_m))); ax.set_xticklabels([LABEL[m].replace(" (proposed)", "").replace(" (pooled keypoints)", "").replace(" (pooled)", "").replace(" (single-scale)", "\n(single-scale)").replace(" (5 deep models)", "") for m in order_m], rotation=50, ha="right", fontsize=7.5); ax.set_title(t)
save("F2_model_comparison")
# F3 per-fold
fig, ax = plt.subplots(figsize=(8, 3.6)); xs = np.arange(1, 11)
for m in MODELS + ["Ensemble"]:
    g = F[F.model == m].sort_values(["repeat", "fold"]).acc.values
    OC = {"AMTF-KP": C_P, "Ensemble": C_E, "Transformer (single-scale)": "#8E44AD", "BiLSTM": "#E67E22", "BiGRU": "#27AE60", "TCN": "#7F8C8D"}
    ax.plot(xs, g, marker="o", ms=4, lw=2.4 if m == "AMTF-KP" else 1.1, ls="--" if m == "Ensemble" else "-", c=OC[m], label=LABEL[m])
ax.set_xticks(xs); ax.set_xticklabels([f"R{r}F{f}" for r, f in order], fontsize=8); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(28, 60); ax.legend(fontsize=7.5, ncol=3, loc="upper right"); ax.set_title("Accuracy on each of the 10 paired folds (repeat R, fold F)"); save("F3_per_fold")
# F4 ablation
if avail:
    labs = ["full"] + avail; mu = [AF[AF.model == c].acc.mean() for c in labs]; sd = [AF[AF.model == c].acc.std() for c in labs]
    fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar(range(len(labs)), mu, yerr=sd, capsize=3, color=[C_P] + [C_B] * len(avail))
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(["Full AMTF-Net"] + [a.replace(" (", "\n(") for a in avail], fontsize=8, rotation=20, ha="right"); ax.set_ylabel("Accuracy (%)"); ax.set_title("Remove-one ablation (mean ± SD over 10 folds)"); save("F4_ablation")
# F5 confusion among most-confused classes
top = list(dict.fromkeys([c for pair in conf.head(8).index for c in pair]))[:12]
cm = pd.crosstab(P1[P1.true.isin(top)].true, P1[P1.true.isin(top)].pred).reindex(index=top, columns=top, fill_value=0)
fig, ax = plt.subplots(figsize=(7.5, 6.2)); rown = P1[P1.true.isin(top)].groupby("true").size().reindex(top)
im = ax.imshow(cm.values / rown.values[:, None], cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(top))); ax.set_yticks(range(len(top))); short = [pretty(c)[:28] for c in top]
ax.set_xticklabels(short, rotation=60, ha="right", fontsize=7); ax.set_yticklabels(short, fontsize=7); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
for i in range(len(top)):
    for j in range(len(top)):
        if cm.values[i, j]: ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=7, color="white" if cm.values[i, j] / rown.values[i] > .5 else "black")
ax.set_title("Confusions among the most frequently confused sentences\n(AMTF-Net, repeat 1: each video tested once)", fontsize=9); save("F5_confusion")
# F6 per-sentence F1
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
axs[0].hist(pc.f1, bins=np.arange(0, 105, 10), color=C_P, edgecolor="white"); axs[0].set_xlabel("Per-sentence F1 (%)"); axs[0].set_ylabel("Number of sentences"); axs[0].set_title(f"(a) Distribution over the {len(classes)} sentences")
bw = pd.concat([pc.head(8), pc.tail(8)]); axs[1].barh(range(len(bw)), bw.f1, color=[C_B] * 8 + [C_P] * 8); axs[1].set_yticks(range(len(bw))); axs[1].set_yticklabels([pretty(c)[:34] for c in bw.cls], fontsize=7)
axs[1].set_xlabel("F1 (%)"); axs[1].set_title("(b) Eight lowest and eight highest"); save("F6_per_sentence")
# F7 dataset characteristics
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
be = np.arange(0, 205, 8)
for s_, c in [("fixed-length", C_B), ("natural-length", C_E)]: axs[0].hist(M[M["rec"] == s_].frames.clip(upper=200), bins=be, alpha=.7, color=c, label=s_)
axs[0].legend(fontsize=8); axs[0].set_xlabel("Frames per video (values > 200 shown at 200)"); axs[0].set_title("(a) Video length by recording style")
axs[1].hist(100 * M.both_miss, bins=20, color=C_P, edgecolor="white"); axs[1].set_xlabel("% of frames with no hand detected"); axs[1].set_title("(b) Missing-hand fraction per video")
bins = ["low", "medium", "high"]; xx = np.arange(3); w = .38
for j, (s_, c) in enumerate([("fixed-length", C_B), ("natural-length", C_E)]):
    vals = [P1[(P1.hand_bin == b) & (P1["rec"] == s_)].correct.mean() * 100 for b in bins]
    ns_ = [int(((P1.hand_bin == b) & (P1["rec"] == s_)).sum()) for b in bins]
    axs[2].bar(xx + (j - .5) * w, np.nan_to_num(vals), w, color=c, label=s_)
    for xi, vv, nn in zip(xx + (j - .5) * w, vals, ns_): axs[2].text(xi, (0 if np.isnan(vv) else vv) + 1, f"n={nn}", ha="center", fontsize=7)
axs[2].set_xticks(xx); axs[2].set_xticklabels(bins); axs[2].legend(fontsize=8); axs[2].set_xlabel("Missing-hand tercile"); axs[2].set_ylabel("AMTF-Net accuracy (%)"); axs[2].set_title("(c) Accuracy by missing hands and style")
save("F7_dataset")
json.dump(N, open(os.path.join(OUT, "numbers.json"), "w"), indent=0)
F.to_csv(os.path.join(OUT, "all_fold_metrics.csv"), index=False); P.to_csv(os.path.join(OUT, "all_predictions.csv"), index=False); pc.to_csv(os.path.join(OUT, "per_sentence_f1.csv"), index=False)
print(summ.round(1)); print(st.round(3).to_string()); print(sa.round(3).to_string() if len(sa) else "no ablations yet"); print({k: v for k, v in N.items() if k.startswith(("D|", "T5", "ENS"))})
