"""Lagged causal discovery for multivariate time series (a lean PCMCI implementation).

Stage 1 (PC1): for each target X_j(t), start with every lagged candidate X_i(t-tau) and
remove those that become conditionally independent of X_j(t) given the strongest other
candidates. Stage 2 (MCI): test each X_i(t-tau) -> X_j(t) conditioning on the parents of
both ends, which removes autocorrelation and common-driver artefacts that fool plain
correlation. Tests use partial correlation with a Fisher-z p-value.
"""
import math

import numpy as np
from scipy.stats import chi2, norm


def _partial_corr(x, y, Z):
    if Z is None or Z.shape[1] == 0:
        rx, ry = x - x.mean(), y - y.mean()
        k = 0
    else:
        Z1 = np.column_stack([np.ones(len(x)), Z])
        XY = np.column_stack([x, y])
        beta = np.linalg.lstsq(Z1, XY, rcond=None)[0]
        R = XY - Z1 @ beta
        rx, ry = R[:, 0], R[:, 1]
        k = Z.shape[1]
    denom = math.sqrt(float(rx @ rx) * float(ry @ ry))
    if denom < 1e-12:
        return 0.0, 1.0
    r = float(rx @ ry) / denom
    r = max(-0.999999, min(0.999999, r))
    dof = len(x) - k - 3
    z = math.atanh(r) * math.sqrt(max(dof, 1))
    return r, float(2 * norm.sf(abs(z)))


def _logit_loglik(D, y, iters=30, lam=1e-3):
    w = np.zeros(D.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(D @ w, -30, 30)))
        W = p * (1 - p) + 1e-9
        grad = D.T @ (y - p) - lam * w
        H = (D * W[:, None]).T @ D + lam * np.eye(D.shape[1])
        step = np.linalg.solve(H, grad)
        w += step
        if np.abs(step).max() < 1e-7:
            break
    p = np.clip(1.0 / (1.0 + np.exp(-np.clip(D @ w, -30, 30))), 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), w


def _logit_test(x, y, Z):
    """Conditional independence test for a binary target: likelihood-ratio test of a logistic model."""
    n = len(x)
    base = np.ones((n, 1)) if Z is None else np.column_stack([np.ones(n), Z])
    ll0, _ = _logit_loglik(base, y)
    ll1, w = _logit_loglik(np.column_stack([base, x]), y)
    lr = max(0.0, 2 * (ll1 - ll0))
    effect = math.copysign(math.sqrt(1 - math.exp(-lr / n)), w[-1])
    return effect, float(chi2.sf(lr, 1))


class _Lagged:
    def __init__(self, X, max_lag):
        self.X, self.L, self.T = X, max_lag, X.shape[0]

    def get(self, i, tau):
        return self.X[self.L - tau : self.T - tau, i]

    def stack(self, conds):
        if not conds:
            return None
        return np.column_stack([self.get(i, tau) for i, tau in conds])


def discover(
    X,
    tau_max=1,
    alpha_pc=0.05,
    alpha_mci=0.001,
    alpha_sink=0.005,
    min_effect=0.04,
    max_cond=3,
    max_px=3,
    binary=(),
    sinks=(),
):
    """Return (links, parents). links: list of dicts i, j, tau, val, pval, significant.

    binary: column indices of 0/1 event series (tested with a logistic likelihood-ratio test).
    sinks: column indices that may not cause anything (background knowledge, e.g. a failure outcome).
    """
    X = np.asarray(X, dtype=float)
    raw = X
    std = X.std(axis=0)
    std[std < 1e-9] = 1.0
    X = (X - X.mean(axis=0)) / std
    T, N = X.shape
    lag = _Lagged(X, 2 * tau_max)
    raw_lag = _Lagged(raw, 2 * tau_max)
    cands = [(i, tau) for i in range(N) for tau in range(1, tau_max + 1) if i not in sinks]

    def test(c, j, conds):
        if j in binary:
            return _logit_test(lag.get(*c), raw_lag.get(j, 0), lag.stack(conds))
        return _partial_corr(lag.get(*c), lag.get(j, 0), lag.stack(conds))

    parents = {}
    for j in range(N):
        strength = {c: float("inf") for c in cands}
        current = list(cands)
        for p in range(max_cond + 1):
            if len(current) - 1 < p:
                break
            current.sort(key=lambda c: -strength[c])
            keep = []
            for c in current:
                others = [o for o in current if o != c][:p]
                r, pv = test(c, j, others)
                if pv <= alpha_pc:
                    strength[c] = min(strength[c], abs(r))
                    keep.append(c)
            current = keep
        parents[j] = sorted(current, key=lambda c: -strength[c])

    links = []
    for j in range(N):
        for c in cands:
            i, tau = c
            if j in sinks:
                # A sink's parents are its whole Markov blanket, so test each candidate given all others.
                cond = [q for q in cands if q != c]
            else:
                cond = [q for q in parents[j] if q != c]
            # A sink outcome (e.g. failure events) has no memory of its own given its causes, so the
            # MCI correction for autocorrelation is not needed there and only costs power.
            for k, t2 in ([] if j in sinks else parents[i][:max_px]):
                q = (k, t2 + tau)
                if q[1] <= 2 * tau_max and q not in cond and q != c:
                    cond.append(q)
            r, pv = test(c, j, cond)
            links.append(
                dict(
                    i=i,
                    j=j,
                    tau=tau,
                    val=r,
                    pval=pv,
                    significant=bool(pv < (alpha_sink if j in sinks else alpha_mci) and abs(r) > min_effect),
                )
            )
    sig_parents = {
        j: [(l["i"], l["tau"]) for l in links if l["j"] == j and l["significant"]] for j in range(N)
    }
    return links, sig_parents


def summarize_edges(links, names):
    """Collapse lagged links to one edge per (cause, effect) pair, excluding self-loops."""
    best = {}
    for l in links:
        if not l["significant"] or l["i"] == l["j"]:
            continue
        key = (l["i"], l["j"])
        if key not in best or abs(l["val"]) > abs(best[key]["val"]):
            best[key] = l
    return {
        (names[i], names[j]): dict(val=l["val"], lag=l["tau"], pval=l["pval"]) for (i, j), l in best.items()
    }


def bootstrap_confidence(X, names, runs=8, frac=0.6, seed=0, **kw):
    """Edge confidence = share of random contiguous sub-windows in which the edge is rediscovered."""
    rng = np.random.default_rng(seed)
    T = len(X)
    w = int(T * frac)
    counts = {}
    for _ in range(runs):
        s = int(rng.integers(0, T - w + 1))
        links, _ = discover(X[s : s + w], **kw)
        for e in summarize_edges(links, names):
            counts[e] = counts.get(e, 0) + 1
    return {e: c / runs for e, c in counts.items()}


def correlation_graph(X, names, threshold=0.3, tau_max=2):
    """The naive baseline: any pair whose lagged correlation exceeds the threshold is an 'edge'."""
    X = np.asarray(X, dtype=float)
    N = X.shape[1]
    edges = {}
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            best = 0.0
            for tau in range(0, tau_max + 1):
                a = X[: len(X) - tau, i]
                b = X[tau:, j]
                if a.std() < 1e-9 or b.std() < 1e-9:
                    continue
                r = float(np.corrcoef(a, b)[0, 1])
                if abs(r) > abs(best):
                    best = r
            if abs(best) >= threshold:
                key = tuple(sorted((names[i], names[j])))
                if key not in edges or abs(best) > abs(edges[key]):
                    edges[key] = best
    return edges


def score_against_truth(found_edges, true_edges, directed=True):
    found = set(found_edges) if directed else {tuple(sorted(e)) for e in found_edges}
    truth = set(true_edges) if directed else {tuple(sorted(e)) for e in true_edges}
    tp = len(found & truth)
    fp = len(found - truth)
    fn = len(truth - found)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        false_edges=sorted(found - truth),
        missed_edges=sorted(truth - found),
    )
