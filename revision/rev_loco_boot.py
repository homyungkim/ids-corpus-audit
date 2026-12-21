"""Leave-one-capture-out with saved out-of-fold predictions and a stratified
capture bootstrap (second revision, Reviewer 2, comment 1).

The first revision computed the 95 % interval of the pooled balanced accuracy
by resampling captures with replacement and dropping only resamples that held
fewer than two classes; a resample that omitted some classes was scored over
the classes it contained. This script stores the out-of-fold predictions and
recomputes the interval with captures resampled within strata defined by the
set of classes each capture contains, so every resample contains every class.
Both intervals are conditional on the fitted out-of-fold models: predictions
are fixed and only captures are resampled.

Outputs (per corpus and model): pooled accuracy and balanced accuracy, which
must equal split_cost.json; the first-revision interval; the stratified
interval; and, for the first-revision bootstrap, the share of resamples that
missed a class but were scored and the share that held a single class and
were discarded.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_common import fit_predict, hassler_sessions, load, metrics  # noqa: E402
from rev_split_cost import cluster_boot  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("boot")
MODELS = ("lr", "rf", "xgb", "mlp", "cnn")


def strata_boot(y, p, cap, B=1000, seed=0):
    """Resample captures within strata of identical class sets."""
    rng = np.random.default_rng(seed)
    caps = np.unique(cap)
    idx_of = {c: np.where(cap == c)[0] for c in caps}
    key = {c: tuple(sorted(map(str, np.unique(y[idx_of[c]])))) for c in caps}
    strata = {}
    for c in caps:
        strata.setdefault(key[c], []).append(c)
    vals = []
    for _ in range(B):
        pick = []
        for members in strata.values():
            pick.extend(rng.choice(members, len(members), replace=True))
        ii = np.concatenate([idx_of[c] for c in pick])
        vals.append(metrics(y[ii], p[ii])["bal"])
    return ([float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            {"|".join(k): len(v) for k, v in strata.items()})


def omitted_share(y, cap, B=1000, seed=0):
    """How the plain capture bootstrap of the first revision (cluster_boot)
    treated resamples that miss a class. Returns two shares of all B
    resamples: those that kept at least two classes but missed one and were
    scored over the classes present, and those that contained a single class
    and were discarded."""
    rng = np.random.default_rng(seed)
    caps = np.unique(cap)
    idx_of = {c: np.where(cap == c)[0] for c in caps}
    k = len(np.unique(y))
    scored = single = 0
    for _ in range(B):
        pick = rng.choice(caps, len(caps), replace=True)
        ii = np.concatenate([idx_of[c] for c in pick])
        n = len(np.unique(y[ii]))
        if n < 2:
            single += 1
        elif n < k:
            scored += 1
    return scored / B, single / B


def loco(r, capture, m):
    classes = np.unique(r.y)
    pred = np.empty(len(r), dtype=object)
    done = np.zeros(len(r), bool)
    for i, c in enumerate(np.unique(capture)):
        te = np.where(capture == c)[0]
        tr = np.where(capture != c)[0]
        if len(np.unique(r.y[tr])) < len(classes):
            continue
        pred[te] = fit_predict(m, r.X, r.y, tr, te, i)
        done[te] = True
    return pred, done


def main():
    ap = argparse.ArgumentParser()
    for k in ("hassler", "mavlink", "uavcan", "lumi", "shadow", "hai"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--gap", type=float, default=60.0)
    a = ap.parse_args()
    outp, pdir = Path(a.out), Path(a.preds)
    pdir.mkdir(parents=True, exist_ok=True)
    out = json.loads(outp.read_text()) if outp.exists() else {}
    for key in ("hassler", "mavlink", "hai", "uavcan", "lumi", "shadow"):
        path = getattr(a, key)
        if not path:
            continue
        r = load(key, path)
        cap = hassler_sessions(r, a.gap) if key == "hassler" else r.capture
        variants = [(key, cap)]
        if key == "hai":
            variants.append(("hai_merged", np.where(
                np.isin(cap, ["train1", "test3"]), "train1+test3", cap).astype(object)))
        for name, cp in variants:
            for m in a.models.split(","):
                k = f"{name}/{m}"
                if k in out:
                    continue
                t0 = time.time()
                f = pdir / f"{name}__{m}.npz"
                if f.exists():
                    z = np.load(f, allow_pickle=True)
                    pred, done = z["pred"], z["done"]
                else:
                    pred, done = loco(r, cp, m)
                    np.savez_compressed(f, pred=pred.astype(str), done=done,
                                        y=r.y.astype(str), cap=np.asarray(cp).astype(str))
                yy = r.y[done].astype(str)
                pp = pred[done].astype(str)
                cc = np.asarray(cp)[done].astype(str)
                mm = metrics(yy, pp)
                strat, strata = strata_boot(yy, pp, cc)
                om_scored, om_single = omitted_share(yy, cc)
                out[k] = {"acc": mm["acc"], "bal": mm["bal"],
                          "ci_plain": cluster_boot(yy, pp, cc),
                          "ci_strat": strat, "strata": strata,
                          "omitted_share": om_scored,
                          "single_class_share": om_single,
                          "seconds": round(time.time() - t0, 1)}
                outp.write_text(json.dumps(out, indent=1))
                log.info("%-22s bal %.4f plain %s strat %s omit %.3f single %.3f", k, mm["bal"],
                         np.round(out[k]["ci_plain"], 3), np.round(strat, 3),
                         om_scored, om_single)


if __name__ == "__main__":
    main()
