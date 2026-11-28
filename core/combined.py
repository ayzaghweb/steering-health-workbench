"""Identification with combined-fault classes (extension of Sec. 7.8).
python -m core.combined --res results"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np

from .model import make_params
from .analysis import CLASSES, COMBINED, population, run, RNG_SEED
from . import indices as ix


def lda_fit(tr, names, F):
    scale = np.concatenate([tr[c] for c in names]).std(0); scale[scale == 0] = 1
    M = np.array([tr[c].mean(0) / scale for c in names])
    Sw = sum(np.cov((tr[c] / scale).T) * (len(tr[c]) - 1) for c in names) / (sum(len(tr[c]) for c in names) - len(names))
    Swi = np.linalg.pinv(Sw + 1e-6 * np.eye(F))
    return scale, M, Swi


def lda_predict(X, scale, M, Swi):
    Z = X / scale
    D = Z[:, None, :] - M[None]
    return np.einsum("nki,ij,nkj->nk", D, Swi, D).argmin(1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results"); ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    path = os.path.join(a.res, "results.json"); R = json.load(open(path))
    d = make_params(); w = run("weave", d); s = run("step600", d)
    base = (ix.peak_torque(w, 4.0), ix.peak_torque(s))
    specs = dict(CLASSES); specs.update(COMBINED)
    with Pool() as pool:
        pops = {c: population(f, a.n, 2_000_000 + 10_000 * k, base, pool) for k, (c, f) in enumerate(specs.items())}
    names = list(specs)
    rng = np.random.default_rng(RNG_SEED)
    tr, te = {}, {}
    for c in names:
        X = pops[c]; idx = rng.permutation(len(X)); h = len(X) // 2
        tr[c], te[c] = X[idx[:h]], X[idx[h:]]
    scale, M, Swi = lda_fit(tr, names, len(ix.FEATURES))
    conf = np.array([np.bincount(lda_predict(te[c], scale, M, Swi), minlength=len(names)) for c in names])
    acc = float(np.trace(conf) / conf.sum())
    n_single = len(CLASSES)
    acc_single = float(np.trace(conf[:n_single, :n_single]) / conf[:n_single].sum())
    acc_comb = float(np.trace(conf[n_single:, n_single:]) / conf[n_single:].sum())
    R["combined_classes"] = dict(labels=names, confusion=conf.tolist(), accuracy=acc, accuracy_single=acc_single,
                                 accuracy_combined=acc_comb, n=a.n)
    R["classifier11"] = dict(labels=names, scale=scale.tolist(), means=M.tolist(), Swi=Swi.tolist())
    json.dump(R, open(path, "w"), indent=1, default=float)
    print("accuracy", acc, "single", acc_single, "combined", acc_comb)
    for c, row in zip(names, conf.tolist()):
        print(f"{c:22s}", row)


if __name__ == "__main__":
    main()
