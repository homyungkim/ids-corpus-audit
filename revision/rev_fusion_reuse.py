"""Second revision (Reviewer 2, comment 3): share of held-out cyber rows whose
physical partner is also paired with a training row, for the time, uniform
random and class-block pairings of rev_fusion.py, over the five usable seeds
it uses (the random pairing is redrawn per seed exactly as rev_fusion.py does)."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
from rev_fusion import build
from sklearn.model_selection import GroupShuffleSplit
d = build(sys.argv[1])
y = np.concatenate(d["Cy"]); g = np.concatenate(d["Cs"])
Pt = np.concatenate(d["Pt"]); o = np.argsort(Pt); ts = Pt[o]
q = np.concatenate(d["Ct"])
j = np.clip(np.searchsorted(ts, q), 1, len(ts) - 1)
j = np.where(np.abs(ts[j-1]-q) <= np.abs(ts[j]-q), j-1, j)
time_idx = o[j]                       # global physical row index per cyber row
# class-block stretch index (published arm)
off = np.cumsum([0]+[len(p) for p in d["P"]])
cb = np.concatenate([off[i] + np.clip(np.round(np.linspace(0, len(d["P"][i])-1, len(d["C"][i]))).astype(int), 0, len(d["P"][i])-1) for i in range(len(d["C"]))])
out = {}
nP = len(Pt)
for name, fixed in (("time", time_idx), ("random", None), ("class_block", cb)):
    shares = []
    for seed in range(50):
        idx = fixed if fixed is not None else np.random.default_rng(seed).integers(0, nP, len(y))
        tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(y, y, g))
        if len(set(y[te])) < len(set(y)): continue
        used = set(idx[tr].tolist())
        shares.append(float(np.mean([k in used for k in idx[te]])))
        if len(shares) == 5: break
    out[name] = {"share_test_rows_partner_also_in_train": float(np.mean(shares)), "n": len(shares)}
print(json.dumps(out, indent=1))
