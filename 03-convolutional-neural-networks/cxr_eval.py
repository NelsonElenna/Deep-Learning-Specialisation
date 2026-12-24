"""
Shared evaluation helpers for my chest X-ray experiments in Course 4.
Task: COVID-19 (1) vs other pneumonia (0), frontal films only, folds made by patient.
"""
import sys, os
import numpy as np
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
import chest_xray_data


def task():
    """Returns images (n,128,128) in 0..1, y (1 = COVID-19), patient ids, view, and 5 patient-level fold ids."""
    d = chest_xray_data.load()
    use = d["label"] < 2
    images = d["images"][use] / 255.0
    y = (d["label"][use] == 0).astype(float)
    patient, view = d["patient"][use], d["view"][use]
    rng = np.random.default_rng(0)
    pats = np.unique(patient); rng.shuffle(pats)
    where = {p: i % 5 for i, p in enumerate(pats)}
    fold = np.array([where[p] for p in patient])
    return images, y, patient, view, fold


def auc(y, s):
    """Area under the ROC curve from ranks (ties get the average rank)."""
    y = np.asarray(y); s = np.asarray(s, float)
    order = np.argsort(s, kind="mergesort"); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks); ranks = (sums / cnt)[inv]
    n1, n0 = y.sum(), (1 - y).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def sens_spec(y, pred):
    tp = np.sum((pred == 1) & (y == 1)); tn = np.sum((pred == 0) & (y == 0))
    return dict(accuracy=float(np.mean(pred == y)), sensitivity=float(tp / max(1, np.sum(y == 1))), specificity=float(tn / max(1, np.sum(y == 0))))


def patient_bootstrap(y, score, patient, n=300, seed=0):
    """95% range of the AUC when whole patients are resampled."""
    rng = np.random.default_rng(seed)
    pats = np.unique(patient); idx_of = {p: np.where(patient == p)[0] for p in pats}
    out = []
    for _ in range(n):
        idx = np.concatenate([idx_of[p] for p in rng.choice(pats, len(pats))])
        if 0 < y[idx].sum() < len(idx):
            out.append(auc(y[idx], score[idx]))
    return tuple(np.percentile(out, [2.5, 97.5]))


def view_only_auc(y, view, fold):
    """AUC of a 'model' that only knows which view the film was taken in."""
    s = np.zeros(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        rate = {v: (y[tr & (view == v)].mean() if np.any(tr & (view == v)) else y[tr].mean()) for v in np.unique(view)}
        s[te] = [rate[v] for v in view[te]]
    return auc(y, s)


def fit_logreg(X, y, l2=1e-2, iters=300, lr=0.05, seed=0):
    """L2-regularised logistic regression trained with Adam. X (n, d) already standardised."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(X.shape[1]) * 0.01; b = 0.0
    vw, sw, vb, sb = np.zeros_like(w), np.zeros_like(w), 0.0, 0.0
    for t in range(1, iters + 1):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        gw = X.T @ (p - y) / len(y) + l2 * w; gb = np.mean(p - y)
        vw = 0.9 * vw + 0.1 * gw; sw = 0.999 * sw + 0.001 * gw ** 2
        vb = 0.9 * vb + 0.1 * gb; sb = 0.999 * sb + 0.001 * gb ** 2
        w -= lr * (vw / (1 - 0.9 ** t)) / (np.sqrt(sw / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (vb / (1 - 0.9 ** t)) / (np.sqrt(sb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def predict_logreg(X, w, b):
    return 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))


def cv_logreg(F, y, fold, patient, l2_grid=(1e-3, 1e-2, 1e-1, 1.0)):
    """Patient-level 5-fold CV. The L2 strength is chosen inside each training part (patient-level 75/25 split)."""
    oof = np.zeros(len(y)); chosen = []
    for k in range(5):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        Z = (F - mu) / sd
        pats = np.unique(patient[tr]); np.random.default_rng(k).shuffle(pats)
        vp = set(pats[: len(pats) // 4]); isv = np.array([patient[i] in vp for i in tr])
        a, b = tr[~isv], tr[isv]
        scores = []
        for l2 in l2_grid:
            w, bb = fit_logreg(Z[a], y[a], l2=l2)
            scores.append(auc(y[b], predict_logreg(Z[b], w, bb)))
        l2 = l2_grid[int(np.argmax(scores))]; chosen.append(l2)
        w, bb = fit_logreg(Z[tr], y[tr], l2=l2)
        oof[te] = predict_logreg(Z[te], w, bb)
    return oof, chosen
