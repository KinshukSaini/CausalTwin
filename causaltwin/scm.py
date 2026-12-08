"""Structural causal model fitted on the discovered graph, with do()-interventions.

Each variable gets a mechanism fitted only on its discovered causes (plus its own past).
A what-if is a Monte Carlo rollout of these mechanisms where intervened variables are
held at the chosen value: Pearl's do-operator, so downstream effects propagate only
along causal edges. Correlated-but-not-causal variables therefore show no effect.
"""
import math

import numpy as np

from .discovery import _logit_loglik


class CausalModel:
    def __init__(self, names, outcome, controls):
        self.names = list(names)
        self.idx = {n: k for k, n in enumerate(self.names)}
        self.outcome = self.idx[outcome]
        self.controls = controls  # name -> dict(lo, hi, cost)
        self.models = {}

    # ---------------------------------------------------------------- fitting
    def fit(self, X, parents):
        X = np.asarray(X, dtype=float)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        Z = (X - self.mu) / self.sd
        self.max_lag = max([1] + [tau for ps in parents.values() for _, tau in ps])
        L, T = self.max_lag, len(Z)
        self.parents = {}
        for j in range(len(self.names)):
            ps = [p for p in parents.get(j, []) if p[0] != self.outcome]
            if j == self.outcome:
                ps = [p for p in ps if p[0] != j]
            elif (j, 1) not in ps:
                ps = [(j, 1)] + ps
            self.parents[j] = ps
            external = [p for p in ps if p[0] != j]
            y = Z[L:, j]
            if j == self.outcome:
                if not external:
                    self.models[j] = dict(kind="const", p=float(X[:, j].mean()))
                    continue
                F = self._features(Z, external, L, T, squares=False)
                D = np.column_stack([np.ones(len(F)), F])
                _, w = _logit_loglik(D, X[L:, j], lam=1e-2)
                self.models[j] = dict(kind="logit", ps=external, w=w)
            elif not external:
                # Exogenous driver or operator setpoint: held at its current value over the horizon.
                self.models[j] = dict(kind="persist")
            else:
                F = self._features(Z, ps, L, T, squares=True, j=j)
                D = np.column_stack([np.ones(len(F)), F])
                lam = 1e-3 * len(D)
                w = np.linalg.solve(D.T @ D + lam * np.eye(D.shape[1]), D.T @ y)
                resid = y - D @ w
                self.models[j] = dict(kind="linear", ps=ps, w=w, sigma=float(resid.std()), r2=float(1 - resid.var() / y.var()))
        return self

    # Squared terms (for non-linear mechanisms) only on causes, never on a variable's own past,
    # which would make the fitted dynamics explosive.
    def _features(self, Z, ps, L, T, squares, j=None):
        cols = []
        for i, tau in ps:
            x = Z[L - tau : T - tau, i]
            cols.append(x)
            if squares and i != j:
                cols.append(x * x)
        return np.column_stack(cols)

    def _step_features(self, S, t, ps, squares, j=None, own=None):
        cols = []
        for i, tau in ps:
            x = (own if (own is not None and i == j) else S)[:, t - tau, i]
            cols.append(x)
            if squares and i != j:
                cols.append(x * x)
        return np.column_stack(cols)

    # ---------------------------------------------------------------- rollouts
    def rollout(self, history, shifts=None, horizon=30, samples=256, seed=0, adds=None):
        """Simulate the next `horizon` steps from the last rows of `history` (raw units).

        shifts: {name: d} soft intervention do(name := natural_value * (1 + d)) at every step; the
                variable keeps its own dynamics but runs d% higher or lower ("reduce X by 7%").
        adds:   {name: a} the same with an additive offset in raw units.
        Effects propagate only along learned causal edges. Returns cumulative failure-probability
        curves (one per Monte Carlo sample) and the mean path of every variable.
        """
        shifts, adds = shifts or {}, adds or {}
        rng = np.random.default_rng(seed)
        L = self.max_lag
        hist = (np.asarray(history[-L:], dtype=float) - self.mu) / self.sd
        N = len(self.names)
        S = np.zeros((samples, L + horizon, N))
        S[:, :L, :] = hist[None]
        Nat = S.copy()  # natural (pre-intervention) values of intervened variables
        mul = {self.idx[k]: 1.0 + d for k, d in shifts.items()}
        add = {self.idx[k]: a for k, a in adds.items()}
        targets = set(mul) | set(add)
        # Exogenous drivers follow a damped version of their recent trend (early warning for drifts).
        slope = self._significant_trend(history)
        survive = np.ones(samples)
        curves = np.zeros((samples, horizon))
        means = np.zeros((horizon, N))
        for h in range(horizon):
            t = L + h
            for j in range(N):
                m = self.models[j]
                if j == self.outcome:
                    continue
                own = Nat if j in targets else None
                src = Nat if j in targets else S
                if m["kind"] == "persist":
                    val = src[:, t - 1, j] + slope[j] * (0.9**h)
                else:
                    F = self._step_features(S, t, m["ps"], squares=True, j=j, own=own)
                    val = m["w"][0] + F @ m["w"][1:] + rng.normal(0, m["sigma"], samples)
                val = np.clip(val, -8.0, 8.0)
                if j in targets:
                    Nat[:, t, j] = val
                    raw = (val * self.sd[j] + self.mu[j]) * mul.get(j, 1.0) + add.get(j, 0.0)
                    val = np.clip((raw - self.mu[j]) / self.sd[j], -8.0, 8.0)
                S[:, t, j] = val
            om = self.models[self.outcome]
            if om["kind"] == "logit":
                F = self._step_features(S, t, om["ps"], squares=False)
                p = 1.0 / (1.0 + np.exp(-np.clip(om["w"][0] + F @ om["w"][1:], -30, 30)))
            else:
                p = np.full(samples, om["p"])
            S[:, t, self.outcome] = (p - self.mu[self.outcome]) / self.sd[self.outcome]
            survive *= 1 - p
            curves[:, h] = 1 - survive
            means[h] = S[:, t, :].mean(axis=0) * self.sd + self.mu
        return curves, means

    def _significant_trend(self, history, window=30, t_min=4.0):
        """Per-variable linear slope over the last `window` steps, kept only where it clearly
        exceeds the noise (|t| > t_min), so random wiggles are not extrapolated."""
        N = len(self.names)
        recent = (np.asarray(history[-window:], dtype=float) - self.mu) / self.sd
        if len(recent) < 10:
            return np.zeros(N)
        tt = np.arange(len(recent)) - (len(recent) - 1) / 2
        centered = recent - recent.mean(axis=0)
        slope = (tt @ centered) / (tt @ tt)
        resid = centered - np.outer(tt, slope)
        se = np.sqrt((resid**2).sum(axis=0) / (len(recent) - 2) / (tt @ tt)) + 1e-12
        return np.where(np.abs(slope / se) > t_min, slope, 0.0)

    def risk(self, history, shifts=None, horizon=30, samples=256, seed=0, adds=None):
        curves, means = self.rollout(history, shifts, horizon, samples, seed, adds)
        final = curves[:, -1]
        return dict(
            risk=float(final.mean()),
            lo=float(np.percentile(final, 10)),
            hi=float(np.percentile(final, 90)),
            curve=curves.mean(axis=0).tolist(),
            curve_lo=np.percentile(curves, 10, axis=0).tolist(),
            curve_hi=np.percentile(curves, 90, axis=0).tolist(),
            trajectories={n: means[:, k].tolist() for k, n in enumerate(self.names)},
        )

    # ---------------------------------------------------------------- recommendations
    def recommend(self, history, horizon=30, target=0.10, samples=160, step=0.02):
        """For every controllable variable, find the smallest relative change that brings the
        failure risk under `target`; if none does, report the change with the largest effect."""
        current = {n: float(history[-1][self.idx[n]]) for n in self.controls}
        base = self.risk(history, None, horizon, samples)["risk"]
        options = []
        for name, c in self.controls.items():
            grid = sorted(
                [d for d in np.arange(-0.60, 0.81, step) if c["lo"] - 1e-9 <= d <= c["hi"] + 1e-9 and abs(d) > 1e-9],
                key=abs,
            )
            best, reached = None, False
            for d in grid:
                r = self.risk(history, {name: float(d)}, horizon, samples)["risk"]
                if best is None or r < best[1] - 1e-4:
                    best = (d, r)
                if r <= target:
                    best, reached = (d, r), True
                    break
            d, r = best
            options.append(
                dict(
                    var=name,
                    delta=float(d),
                    from_value=current[name],
                    to_value=current[name] * (1 + d),
                    risk_before=base,
                    risk_after=r,
                    reduction=base - r,
                    reaches_target=reached,
                    cost=abs(d) * 100 * c["cost"],
                    negligible=(base - r) < max(0.02, 0.1 * base),
                )
            )
        useful = [o for o in options if not o["negligible"]]
        reaching = [o for o in useful if o["reaches_target"]]
        if reaching:
            best = min(reaching, key=lambda o: o["cost"])
        elif useful:
            best = max(useful, key=lambda o: o["reduction"])
        else:
            best = None
        combo = None
        if best is None or not best["reaches_target"]:
            combo = self._search_combo(history, current, horizon, target, samples, base, options)
        options.sort(key=lambda o: -o["reduction"])
        return dict(baseline=base, target=target, best=best, combo=combo, options=options)

    def _search_combo(self, history, current, horizon, target, samples, base, options):
        """Two-knob search over the effective controls: the cheapest pair reaching the target,
        or failing that the pair with the lowest risk."""
        names = [o["var"] for o in options if not o["negligible"]]
        hit, low = None, None
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                na, nb = names[a], names[b]
                ca, cb = self.controls[na], self.controls[nb]
                da_grid = [d for d in np.arange(-0.4, 0.41, 0.1) if ca["lo"] - 1e-9 <= d <= ca["hi"] + 1e-9 and abs(d) > 1e-9]
                db_grid = [d for d in np.arange(-0.4, 0.41, 0.1) if cb["lo"] - 1e-9 <= d <= cb["hi"] + 1e-9 and abs(d) > 1e-9]
                for xa in da_grid:
                    for xb in db_grid:
                        cost = abs(xa) * 100 * ca["cost"] + abs(xb) * 100 * cb["cost"]
                        if hit is not None and cost >= hit["cost"]:
                            continue
                        r = self.risk(history, {na: float(xa), nb: float(xb)}, horizon, 96)["risk"]
                        cand = dict(
                            changes=[
                                dict(var=na, delta=float(xa), from_value=current[na], to_value=current[na] * (1 + xa)),
                                dict(var=nb, delta=float(xb), from_value=current[nb], to_value=current[nb] * (1 + xb)),
                            ],
                            risk_before=base,
                            risk_after=r,
                            cost=cost,
                        )
                        if r <= target:
                            hit = dict(cand, reaches_target=True)
                        elif low is None or r < low["risk_after"]:
                            low = dict(cand, reaches_target=False)
        return hit or low


def causal_paths(edges, source, target, max_len=6):
    """All directed paths source -> ... -> target in an edge set {(a, b): ...}."""
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
    out, stack = [], [(source, [source])]
    while stack:
        node, path = stack.pop()
        if node == target:
            out.append(path)
            continue
        if len(path) > max_len:
            continue
        for nxt in adj.get(node, []):
            if nxt not in path:
                stack.append((nxt, path + [nxt]))
    return out
