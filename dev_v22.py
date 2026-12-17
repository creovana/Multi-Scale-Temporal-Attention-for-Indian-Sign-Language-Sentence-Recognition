#!/usr/bin/env python3
"""Training-strategy development on a separate development split (StratifiedKFold, 5 folds, seed 2026; first
--n_folds folds).  Used only to choose which training-strategy components enter the pre-declared configurations;
reported in the paper as the development record.  Usage:
  dev_v22.py --data FEATURES --out DEVDIR --variants D0,D1 [--n_folds 3 --epochs 60]"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import isl_cv as base, isl_v22 as v

DEV = {
    "D0 v21-aug": v.cfg(gated=False, face=False, aug="v21"),
    "D1 struct -mirror": v.cfg(gated=False, face=False, mirror=False),
    "D2 struct -mirror -handdrop": v.cfg(gated=False, face=False, mirror=False, hand_drop=False),
    "D3 struct full": v.cfg(gated=False, face=False),
    "D4 struct -mirror +words": v.cfg(gated=False, face=False, mirror=False, word_aux=0.5),
    "D5 v21-aug +words": v.cfg(gated=False, face=False, aug="v21", word_aux=0.5),
    "D6 hybrid (v21-aug + handdrop)": v.cfg(gated=False, face=False, aug="hybrid"),
    "D7 struct -mirror small-affine": v.cfg(gated=False, face=False, mirror=False, rot_deg=5),
    "D8 v21 model+strategy": v.cfg(aug="v21", masked=False),
    "D9 hybrid gated+face": v.cfg(aug="hybrid"),
    "D10 v21-aug unmasked": v.cfg(gated=False, face=False, aug="v21", masked=False),
}
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--variants", required=True); ap.add_argument("--n_folds", type=int, default=3); ap.add_argument("--epochs", type=int, default=60)
a = ap.parse_args(); torch.set_num_threads(1); os.makedirs(a.out, exist_ok=True)
DATA = {m: v.load_struct(a.data, masked=m) for m in (True, False)}
D = DATA[True]; y, classes = D["y"], D["classes"]; v.set_classes(classes)
splits = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))[:a.n_folds]
for key in a.variants.split(","):
    name = [k for k in DEV if k.startswith(key + " ")][0]; c = dict(DEV[name]); c["epochs"] = a.epochs
    C, M = DATA[c["masked"]]["C"], DATA[c["masked"]]["M"]
    path = os.path.join(a.out, name.replace(" ", "_") + ".json")
    res = json.load(open(path)) if os.path.exists(path) else []
    for f, (tr, te) in enumerate(splits):
        if f < len(res): continue
        t0 = time.time()
        lg = v.fit_predict(c, C[tr], M[tr], y[tr], C[te], M[te], len(classes), 2026 + f)
        res.append(float((lg.argmax(1) == y[te]).mean() * 100)); json.dump(res, open(path, "w"))
        print(f"{name}: fold {f+1} acc={res[-1]:.2f} [{time.time()-t0:.0f}s]", flush=True)
    print(f"{name}: mean {np.mean(res):.2f} {['%.1f' % r for r in res]}", flush=True)
