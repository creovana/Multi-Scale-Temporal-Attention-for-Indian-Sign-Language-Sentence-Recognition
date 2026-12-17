"""Resumable single-model / single-ablation run on the 10 shared folds. Saves after every fold; on restart skips finished folds.
Usage: run_one.py --kind model|ablation --name NAME --out DIR"""
import argparse, os, time, numpy as np, torch, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "isl_cv.py")).read(); src = src[:src.index('if __name__')] if 'if __name__' in src else src
ns = {"__name__": "isl"}; exec(compile(src, "isl_cv", "exec"), ns)
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--kind", choices=["model", "ablation"], required=True); ap.add_argument("--name", required=True); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--max_folds", type=int, default=10)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(1)
class A: pass
args = A(); args.folds, args.repeats, args.seed, args.epochs, args.batch, args.lr, args.wd, args.T, args.min_per_class = 5, 2, 42, a.epochs, 32, 1e-3, 1e-2, 64, 5
if a.kind == "model": make, pp, label = ns["MODELS"][a.name], {}, a.name
else: spec = ns["ABLATIONS"][a.name]; make, pp, label = spec["model"], spec["pp"], a.name
X, y, classes, names, groups, info = ns["load_dataset"](a.data, args.T, args.min_per_class, **pp)
fm, pr = os.path.join(a.out, "fold_metrics.csv"), os.path.join(a.out, "predictions_partial.csv")
rows = pd.read_csv(fm).to_dict("records") if os.path.exists(fm) else []
preds = pd.read_csv(pr).to_dict("records") if os.path.exists(pr) else []
done = {(r["repeat"], r["fold"]) for r in rows}; t0 = time.time()
for k, (rep, fold, tr, te) in enumerate(ns["make_splits"](y, None, args)):
    if k >= a.max_folds: break
    if (rep + 1, fold + 1) in done: continue
    seed = args.seed + 100 * rep + fold
    p = ns["train_eval"](make, X[tr], y[tr], X[te], len(classes), args, seed, torch.device("cpu"))
    m = ns["metrics"](y[te], p, classes); m.update(model=label, repeat=rep + 1, fold=fold + 1); rows.append(m)
    preds += [dict(model=label, repeat=rep + 1, fold=fold + 1, file=names[i], true=classes[y[i]], pred=classes[pi], correct=int(y[i] == pi)) for i, pi in zip(te, p)]
    pd.DataFrame(preds).to_csv(pr + ".tmp", index=False); os.replace(pr + ".tmp", pr)
    pd.DataFrame(rows).to_csv(fm + ".tmp", index=False); os.replace(fm + ".tmp", fm)
    print(f"[{label}] r{rep+1} f{fold+1}: acc={m['acc']:.2f} F1={m['f1']:.2f} WER={m['wer']:.2f} [{time.time()-t0:.0f}s]", flush=True)
if len(rows) == 10:
    import shutil; shutil.copy(pr, os.path.join(a.out, "predictions.csv")); print("DONE", label)
