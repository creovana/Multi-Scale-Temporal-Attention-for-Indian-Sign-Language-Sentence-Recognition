#!/usr/bin/env python3
"""Run one (protocol, configuration) pair of the v22 study.  Resumable: finished units are skipped.

Protocols
  STRICT
    nested        outer = the 10 v21 folds; configuration chosen among CANDIDATES by 3-fold CV
                  inside the outer-training data only; selected config retrained, tested once.
    style         train on one recording style, test on the other (both directions).
    naming        leave-one-naming-group-out (camera-id / full-sentence / keyword-indexed / other),
                  a proxy for recording session; only test videos whose sentence occurs in training.
  STANDARD
    standard      the 10 v21 folds (repeated stratified 5-fold x 2, seed 42); paired with v21.
  LIBERAL (LEAKY - for quantifying evaluation errors only, never model accuracy)
    L1_globalnorm feature standardisation statistics computed on train+test.
    L2_oracle     test accuracy monitored every 5 epochs and the best epoch reported.
    L3_augsplit   5 augmented copies of every video made BEFORE splitting; copies of one video
                  end up in both training and test.
    L4_clipsplit  5 overlapping clips cut from every video, clips split at random.
    L5_framesplit single frames split at random (frame classifier).
    L6_resub      trained and tested on the same videos.

Usage: run_v22.py --data FEATURES --out RUNS --protocol standard --config "C3 mean+noface" [--seeds 1 --tta]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import isl_cv as base
import isl_v22 as v

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--protocol", required=True)
ap.add_argument("--config", default="C3 mean+noface")
ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--tta", action="store_true")
ap.add_argument("--max_folds", type=int, default=10); ap.add_argument("--fold_start", type=int, default=0); ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--epochs", type=int, default=0, help="override epochs of the configuration")
ap.add_argument("--leak_epochs", type=int, default=20, help="epochs for the enlarged leaky data sets")
a = ap.parse_args()
torch.set_num_threads(a.threads)
dev = "cuda" if torch.cuda.is_available() else "cpu"
LEAKY = a.protocol.startswith("L")
tag = f"{a.protocol}__{a.config if a.protocol != 'nested' else 'nested-selection'}" + (f"__s{a.seeds}" if a.seeds > 1 else "")
if a.protocol == "nested" and a.fold_start:
    tag += f"__from{a.fold_start}"
tag = "".join(ch if ch.isalnum() or ch in "-_+" else "_" for ch in tag)
OUT = os.path.join(a.out, tag); os.makedirs(OUT, exist_ok=True)
logf = open(os.path.join(OUT, "log.txt"), "a")
def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()

c = dict(v.CONFIGS[a.config]) if a.config in v.CONFIGS else None
if c is not None and a.epochs: c["epochs"] = a.epochs
masked = c["masked"] if c is not None else True
D = v.load_struct(a.data, 64, 5, masked=masked, keep_raw=a.protocol in ("L4_clipsplit",))
C, M, y, names, classes, meta = D["C"], D["M"], D["y"], D["names"], D["classes"], D["meta"]
K = len(classes)
v.set_classes(classes)
json.dump(dict(protocol=a.protocol, config=a.config, cfg=c, seeds=a.seeds, tta=a.tta, leaky=LEAKY,
               n_videos=len(y), n_classes=K), open(os.path.join(OUT, "spec.json"), "w"), indent=1)
fm_path, pr_path = os.path.join(OUT, "fold_metrics.csv"), os.path.join(OUT, "predictions.csv")
rows = pd.read_csv(fm_path).to_dict("records") if os.path.exists(fm_path) else []
preds = pd.read_csv(pr_path).to_dict("records") if os.path.exists(pr_path) else []
done = {(r["repeat"], r["fold"]) for r in rows}


def save(unit_rows, unit_preds, logits=None, key=None):
    rows.extend(unit_rows); preds.extend(unit_preds)
    pd.DataFrame(rows).to_csv(fm_path + ".tmp", index=False); os.replace(fm_path + ".tmp", fm_path)
    pd.DataFrame(preds).to_csv(pr_path + ".tmp", index=False); os.replace(pr_path + ".tmp", pr_path)
    if logits is not None:
        np.save(os.path.join(OUT, f"logits_{key}.npy"), logits.astype(np.float32))


def video_rows(rep, fold, te, p, extra=None):
    return [dict(repeat=rep, fold=fold, file=names[i], true=classes[y[i]], pred=classes[pi],
                 correct=int(y[i] == pi), **(extra or {})) for i, pi in zip(te, p)]


def metric_row(rep, fold, yt, p, **extra):
    m = base.metrics(yt, p, classes); m.update(repeat=rep, fold=fold, protocol=a.protocol,
                                               config=a.config, leaky=int(LEAKY), **extra)
    return m


t0 = time.time()
splits = v.standard_splits(y)

# ---------------------------------------------------------------- standard / L1 / L2 / nested
if a.protocol in ("standard", "L1_globalnorm", "L2_oracle", "nested"):
    nf = a.max_folds if a.protocol in ("standard", "nested") else min(a.max_folds, 5)
    for k, (rep, fold, tr, te) in enumerate(splits[:nf]):
        if k < a.fold_start or (rep + 1, fold + 1) in done: continue
        seed = 42 + 100 * rep + fold
        extra = {}
        if a.protocol == "standard":
            lg, lt = v.fit_predict_ens(c, C[tr], M[tr], y[tr], C[te], M[te], K, seed, a.seeds, device=dev)
        elif a.protocol == "L1_globalnorm":
            def stats_all(fk):
                X = v.build_features(torch.as_tensor(C), torch.as_tensor(M), **fk)
                return X.mean((0, 1), keepdim=True), X.std((0, 1), keepdim=True) + 1e-6
            lg = v.fit_predict(c, C[tr], M[tr], y[tr], C[te], M[te], K, seed, dev, norm_stats=stats_all)
        elif a.protocol == "L2_oracle":
            lg, curve = v.fit_predict(c, C[tr], M[tr], y[tr], C[te], M[te], K, seed, dev, yte=y[te], eval_every=5)
            best_ep, best_acc = max(curve, key=lambda t: t[1])
            extra = dict(oracle_epoch=best_ep, oracle_acc=best_acc, final_acc=curve[-1][1])
            json.dump(curve, open(os.path.join(OUT, f"curve_r{rep+1}f{fold+1}.json"), "w"))
        else:  # nested
            best, scores = v.inner_select(v.CANDIDATES, C[tr], M[tr], y[tr], K, seed, 3, dev, log, a.epochs)
            cb = dict(v.CONFIGS[best]); cb["epochs"] = a.epochs or cb["epochs"]
            lg, lt = v.fit_predict_ens(cb, C[tr], M[tr], y[tr], C[te], M[te], K, seed, a.seeds, device=dev)
            extra = dict(selected=best, inner=json.dumps(scores))
        p = lg.argmax(1)
        if a.protocol in ("standard", "nested"):   # test-time augmentation evaluated alongside
            pt = lt.argmax(1); mt = base.metrics(y[te], pt, classes)
            extra.update({f"tta_{k}": mt[k] for k in ("acc", "precision", "recall", "f1", "wer", "n_correct")})
            np.save(os.path.join(OUT, f"logits_tta_r{rep+1}f{fold+1}.npy"), lt.astype(np.float32))
        m = metric_row(rep + 1, fold + 1, y[te], p, **extra)
        if a.protocol == "L2_oracle":   # the leaky number is the oracle accuracy
            m["acc_reported"] = extra["oracle_acc"]
        vr = video_rows(rep + 1, fold + 1, te, p, {"selected": extra.get("selected", "")})
        if a.protocol in ("standard", "nested"):
            for d_, pti in zip(vr, pt): d_["pred_tta"] = classes[pti]
        save([m], vr, lg, f"r{rep+1}f{fold+1}")
        log(f"[{tag}] r{rep+1} f{fold+1}: acc={m['acc']:.2f} ({m['n_correct']}/{m['n_test']}) F1={m['f1']:.2f} "
            f"WER={m['wer']:.2f} {extra if extra else ''} [{time.time()-t0:.0f}s]")

# ---------------------------------------------------------------- strict: recording style / naming group
elif a.protocol in ("style", "naming"):
    col = "rec" if a.protocol == "style" else "naming"
    groups = sorted(meta[col].unique())
    for gi, g in enumerate(groups):
        if (1, gi + 1) in done: continue
        te_all = np.where(meta[col].values == g)[0]; tr = np.where(meta[col].values != g)[0]
        seen = set(y[tr]); te = np.array([i for i in te_all if y[i] in seen])
        if len(te) == 0: continue
        lg, _ = v.fit_predict_ens(c, C[tr], M[tr], y[tr], C[te], M[te], K, 42 + gi, a.seeds, device=dev)
        p = lg.argmax(1)
        m = metric_row(1, gi + 1, y[te], p, heldout=g, n_heldout_total=len(te_all), n_train=len(tr),
                       chance=100.0 / len(seen))
        save([m], video_rows(1, gi + 1, te, p, {"heldout": g}), lg, f"g{gi+1}")
        log(f"[{tag}] held-out {col}={g}: acc={m['acc']:.2f} ({m['n_correct']}/{m['n_test']}, "
            f"{len(te_all)-len(te)} unseen-sentence videos excluded) train={len(tr)} [{time.time()-t0:.0f}s]")

# ---------------------------------------------------------------- leaky: copies / clips split at random
elif a.protocol in ("L3_augsplit", "L4_clipsplit"):
    from sklearn.model_selection import StratifiedKFold
    cl = dict(c); cl["epochs"] = a.leak_epochs
    base.set_seed(0)
    srcs, Cx, Mx = [], [], []
    if a.protocol == "L3_augsplit":
        Ct, Mt = torch.as_tensor(C), torch.as_tensor(M)
        for k in range(5):
            ca, ma = v.augment_struct(Ct, Mt, c)
            Cx.append(ca.numpy()); Mx.append(ma.numpy()); srcs.append(np.arange(len(y)))
        Cx.append(C); Mx.append(M); srcs.append(np.arange(len(y)))
    else:
        for i, raw in enumerate(D["raw"]):
            T = len(raw); L = max(2, int(0.6 * T))
            for off in np.linspace(0, T - L, 5).astype(int):
                ci, mi = v.structure(raw[off:off + L], 64, masked)
                Cx.append(ci[None]); Mx.append(mi[None]); srcs.append(np.array([i]))
    Cx, Mx, src = np.concatenate(Cx), np.concatenate(Mx), np.concatenate(srcs)
    yx = y[src]
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for f, (tr, te) in enumerate(skf.split(np.zeros(len(yx)), yx)):
        if f >= a.max_folds or (1, f + 1) in done: continue
        lg = v.fit_predict(cl, Cx[tr], Mx[tr], yx[tr], Cx[te], Mx[te], K, 42 + f, dev)
        p = lg.argmax(1)
        overlap = float(np.isin(src[te], src[tr]).mean() * 100)
        m = metric_row(1, f + 1, yx[te], p, n_samples=len(yx), pct_test_with_source_in_train=overlap)
        save([m], [dict(repeat=1, fold=f + 1, file=names[src[i]], true=classes[yx[i]], pred=classes[pi],
                        correct=int(yx[i] == pi)) for i, pi in zip(te, p)])
        log(f"[{tag}] fold {f+1}: acc={m['acc']:.2f} ({m['n_correct']}/{m['n_test']}) "
            f"test samples whose source video is also in training: {overlap:.1f}% [{time.time()-t0:.0f}s]")

# ---------------------------------------------------------------- leaky: random frame split
elif a.protocol == "L5_framesplit":
    from sklearn.model_selection import StratifiedKFold
    fk = dict(face=c["face"], local=c["local"], vel=False)
    X = v.build_features(torch.as_tensor(C), torch.as_tensor(M), **fk)   # N,T,D
    N, T, Dd = X.shape
    Xf = X.reshape(N * T, Dd); yf = np.repeat(y, T); src = np.repeat(np.arange(N), T)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for f, (tr, te) in enumerate(skf.split(np.zeros(len(yf)), yf)):
        if f >= a.max_folds or (1, f + 1) in done: continue
        base.set_seed(42 + f)
        mu, sd = Xf[tr].mean(0, keepdim=True), Xf[tr].std(0, keepdim=True) + 1e-6
        net = nn.Sequential(nn.Linear(Dd, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.GELU(),
                            nn.Dropout(0.2), nn.Linear(256, K))
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
        Xtr, ytr = (Xf[tr] - mu) / sd, torch.as_tensor(yf[tr])
        for ep in range(a.leak_epochs):
            perm = torch.randperm(len(tr))
            for i in range(0, len(tr), 256):
                idx = perm[i:i + 256]
                loss = nn.functional.cross_entropy(net(Xtr[idx]), ytr[idx], label_smoothing=0.1)
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): p = net((Xf[te] - mu) / sd).argmax(1).numpy()
        overlap = float(np.isin(src[te], src[tr]).mean() * 100)
        m = metric_row(1, f + 1, yf[te], p, n_samples=len(yf), unit="frame", pct_test_with_source_in_train=overlap)
        save([m], [])
        log(f"[{tag}] fold {f+1}: frame acc={m['acc']:.2f} ({m['n_correct']}/{m['n_test']}) "
            f"test frames whose video is also in training: {overlap:.1f}% [{time.time()-t0:.0f}s]")

# ---------------------------------------------------------------- leaky: resubstitution
elif a.protocol == "L6_resub":
    if (1, 1) not in done:
        idx = np.arange(len(y))
        lg = v.fit_predict(c, C, M, y, C, M, K, 42, dev)
        p = lg.argmax(1)
        m = metric_row(1, 1, y, p)
        save([m], video_rows(1, 1, idx, p))
        log(f"[{tag}] train = test: acc={m['acc']:.2f} ({m['n_correct']}/{m['n_test']}) [{time.time()-t0:.0f}s]")
else:
    sys.exit(f"unknown protocol {a.protocol}")
log(f"DONE {tag} [{time.time()-t0:.0f}s]")
