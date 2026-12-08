"""The live CausalTwin: streams the factory simulator, keeps re-learning the causal graph on a
sliding window, and serves risk forecasts, what-if simulations and recommendations."""
import threading
import time
from collections import deque

import numpy as np

from .discovery import bootstrap_confidence, correlation_graph, discover, score_against_truth, summarize_edges
from .scm import CausalModel, causal_paths
from .simulator import CONTROLS, FAULTS, MAX_CUSTOM, META, REF, generate_history, true_edges

OUTCOME = "failure"
HORIZON = 30


def _fmt_delta(d):
    return f"{'+' if d > 0 else '−'}{abs(d) * 100:.0f}%"


class Twin:
    def __init__(self, seed=2, history_steps=4000, window=3000, rediscover_every=120):
        self.seed = seed
        self.window = window
        self.rediscover_every = rediscover_every
        self.history_steps = history_steps
        self.lock = threading.RLock()
        self.analytics_lock = threading.Lock()  # held while analytics run, so a rebuild never interleaves
        self.speed = 4.0  # simulated minutes per real second
        self.running = True
        self.custom = []  # user-installed sensors with hidden causal links (Custom Lab)
        self.custom_controls = {}  # var -> dict(lo, hi, cost): extra variables the operator may adjust
        self._init(seed, history_steps)
        threading.Thread(target=self._sim_loop, daemon=True).start()
        threading.Thread(target=self._analytics_loop, daemon=True).start()

    # ------------------------------------------------------------------ setup
    def _init(self, seed, history_steps, note=None):
        sim, X, events = generate_history(history_steps, seed, self.custom)
        self.sim = sim
        self.vars = sim.vars
        self.fi = self.vars.index(OUTCOME)
        self.meta_map = dict(META)
        for c in self.custom:
            self.meta_map[c["id"]] = dict(label=c["label"], unit=c["unit"], kind="custom", custom=True)
        self.controls = {**CONTROLS, **self.custom_controls}
        self.true_edges = true_edges(self.custom)
        sim.load_range = (60.0, 75.0)  # steady production in the live demo; the "Heavy job" fault spikes it
        sim.load_target = 68.0
        self.rows = deque((list(r) for r in X), maxlen=8000)
        self.t = len(X)
        self.events = deque(maxlen=200)
        self.events.append(dict(t=self.t, type="info", text=f"Loaded {len(X)} minutes of historical sensor + event logs"))
        if note:
            self.events.append(dict(t=self.t, type="graph", text=note))
        self.risk_log = deque(maxlen=2000)  # (t, predicted risk) for calibration
        self.risk_history = deque(maxlen=240)  # (t, smoothed risk) for the chart
        self.calibration = dict(n=0, predicted=0.0, observed=0.0, brier=None)
        # Keep the previous graph across a Custom Lab rebuild, so newly found links are flagged NEW.
        self.graph = getattr(self, "graph", None)
        self.graph_version = getattr(self, "graph_version", 0)
        self.edge_history = getattr(self, "edge_history", {})
        self.lab_version = getattr(self, "lab_version", 0) + 1
        self.risk = None
        self.rec = None
        self.corr_vs_causal = None
        self.last_discovery_t = self.t
        self._rediscover()
        self._update_risk()
        self._update_recommendation()

    def reset(self):
        with self.lock:
            for f in FAULTS:
                self.sim.set_fault(f, False)
            self.sim.overrides = {}
            self._event("info", "Reset: all faults cleared and interventions released")

    # ------------------------------------------------------------------ loops
    def _sim_loop(self):
        while self.running:
            time.sleep(1.0 / max(0.5, self.speed))
            with self.lock:
                self.sim.step()
                self.rows.append(self.sim.row())
                self.t += 1
                if self.sim.state["failure"]:
                    last = next((e for e in reversed(self.events) if e["type"] == "failure"), None)
                    if last is None or self.t - last["t"] > 30:
                        self._event("failure", "Failure alarm: spindle fault tripped")

    def _analytics_loop(self):
        k = 0
        while self.running:
            time.sleep(0.5)
            with self.analytics_lock:
                try:
                    self._update_risk()
                    self._update_calibration()
                    if k % 4 == 0:
                        self._update_recommendation()
                    if self.t - self.last_discovery_t >= self.rediscover_every:
                        self._rediscover()
                except Exception as exc:  # keep the demo alive; surface the error in the event log
                    self._event("info", f"Analytics error: {exc!r}")
            k += 1

    def _snapshot(self, n=None):
        with self.lock:
            rows = list(self.rows)[-(n or self.window) :]
        return np.array(rows, dtype=float)

    def _event(self, kind, text, **extra):
        with self.lock:
            self.events.append(dict(t=self.t, type=kind, text=text, **extra))

    # ------------------------------------------------------------------ discovery
    def _rediscover(self):
        X = self._snapshot(self.window)
        t0 = time.time()
        V, fi = self.vars, self.fi
        links, parents = discover(X, binary=(fi,), sinks=(fi,))
        edges = summarize_edges(links, V)
        conf = bootstrap_confidence(X, V, runs=6, frac=0.75, seed=self.graph_version, binary=(fi,), sinks=(fi,))
        model = CausalModel(V, OUTCOME, self.controls).fit(X, parents)
        corr = correlation_graph(X, V)
        TE = self.true_edges
        elapsed = time.time() - t0

        prev = set(self.graph["edges_set"]) if self.graph else set()
        now = set(edges)
        added, removed = sorted(now - prev), sorted(prev - now)
        for e in now:
            self.edge_history.setdefault(e, []).append(abs(edges[e]["val"]))
            self.edge_history[e] = self.edge_history[e][-20:]

        graph = dict(
            version=self.graph_version + 1,
            t=self.t,
            window=len(X),
            elapsed=elapsed,
            edges_set=list(now),
            edges=[
                dict(
                    source=a,
                    target=b,
                    strength=abs(v["val"]),
                    sign=1 if v["val"] > 0 else -1,
                    lag=v["lag"],
                    pval=v["pval"],
                    confidence=conf.get((a, b), 0.0),
                    true=(a, b) in TE,
                    trend=self.edge_history.get((a, b), []),
                )
                for (a, b), v in edges.items()
            ],
            corr_edges=[dict(source=a, target=b, r=r, true=((a, b) in TE or (b, a) in TE)) for (a, b), r in corr.items()],
            scores=dict(
                causal=score_against_truth(now, TE),
                correlation=score_against_truth(corr.keys(), TE, directed=False),
            ),
            fit={V[j]: m.get("r2") for j, m in model.models.items() if m["kind"] == "linear"},
            added=added,
            removed=removed,
        )
        with self.lock:
            self.graph = graph
            self.model = model
            self.graph_version += 1
            self.last_discovery_t = self.t
        msg = f"Causal graph v{graph['version']} re-learned on last {len(X)} min in {elapsed:.1f}s"
        if self.graph_version > 1 and (added or removed):
            msg += f" ({len(added)} new, {len(removed)} dropped links)"
        self._event("graph", msg)

    # ------------------------------------------------------------------ risk + recommendation
    def _update_risk(self):
        H = self._snapshot(60)
        r = self.model.risk(H, None, HORIZON, 256, seed=int(self.t))
        with self.lock:
            prev = self.risk["smooth"] if self.risk else r["risk"]
            smooth = 0.6 * prev + 0.4 * r["risk"]
            self.risk = dict(t=self.t, smooth=smooth, **{k: r[k] for k in ("risk", "lo", "hi", "curve", "curve_lo", "curve_hi")})
            self.risk_log.append((self.t, r["risk"]))
            self.risk_history.append((self.t, smooth))

    def _update_calibration(self):
        """Compare past predictions 'failure within 30 min' with what actually happened."""
        with self.lock:
            fails = np.array([row[self.fi] for row in self.rows])
            t_last = self.t
            n0 = len(self.rows)
            resolved = [(t, p) for t, p in self.risk_log if t + HORIZON <= t_last]
        if not resolved:
            return
        ys = []
        for t, p in resolved:
            a = n0 - (t_last - t)
            ys.append(1.0 if fails[a : a + HORIZON].max() > 0 else 0.0)
        ps = np.array([p for _, p in resolved])
        ys = np.array(ys)
        self.calibration = dict(
            n=len(ys), predicted=float(ps.mean()), observed=float(ys.mean()), brier=float(((ps - ys) ** 2).mean())
        )

    def _update_recommendation(self):
        H = self._snapshot(60)
        rec = self.model.recommend(H, HORIZON)
        rec["explanation"] = self._explain(rec)
        rec["t"] = self.t
        cvc = self._correlation_vs_causation(H)
        with self.lock:
            self.rec = rec
            self.corr_vs_causal = cvc

    def _explain(self, rec):
        edges = {(e["source"], e["target"]): e for e in self.graph["edges"]}
        solid = [k for k, e in edges.items() if e["confidence"] >= 0.5]
        lines = []
        for o in rec["options"]:
            paths = sorted(causal_paths(solid, o["var"], OUTCOME), key=len)
            o["paths"] = paths
            o["path_confidence"] = (
                max(min(edges[(p[k], p[k + 1])]["confidence"] for k in range(len(p) - 1)) for p in paths) if paths else 0.0
            )
            label = self.meta_map[o["var"]]["label"]
            if not paths:
                o["why"] = (
                    f"{label} has no causal path to failure in the learned graph: it is an effect of the problem, "
                    f"not a cause. Changing it does not move the risk."
                )
            else:
                chain = " → ".join(self.meta_map[n]["label"] for n in paths[0])
                o["why"] = f"Acts through {chain} (path confidence {o['path_confidence'] * 100:.0f}%)."
        best = rec["best"]
        if rec["baseline"] < 0.05:
            lines.append("System healthy: predicted failure risk in the next 30 min is below 5%. No action needed.")
        elif best:
            M = self.meta_map
            lines.append(
                f"{_fmt_delta(best['delta'])} {M[best['var']]['label']} ({best['from_value']:.1f} → {best['to_value']:.1f} "
                f"{M[best['var']]['unit']}) is predicted to cut 30-min failure risk from "
                f"{best['risk_before'] * 100:.0f}% to {best['risk_after'] * 100:.0f}%."
            )
            for o in rec["options"]:
                if o["negligible"] and o["var"] != best["var"]:
                    lines.append(f"Changing {self.meta_map[o['var']]['label']} produces negligible improvement.")
        return lines

    def _correlation_vs_causation(self, H):
        """For every variable: its correlation with upcoming failure vs the causal effect of a 1σ do()-shift."""
        X = self._snapshot(self.window)
        fails = X[:, self.fi]
        future = np.array([fails[k + 1 : k + 1 + HORIZON].max() if k + 1 < len(fails) else 0 for k in range(len(fails))])
        base = self.model.risk(H, None, HORIZON, 160, seed=1)["risk"]
        out = []
        for j, name in enumerate(self.vars):
            if j == self.fi:
                continue
            x = X[:, j]
            r = float(np.corrcoef(x, future)[0, 1]) if x.std() > 1e-9 else 0.0
            shift = -np.sign(r) * x.std()
            r_do = self.model.risk(H, None, HORIZON, 160, seed=1, adds={name: float(shift)})["risk"]
            out.append(dict(var=name, corr=r, effect=base - r_do, baseline=base))
        out.sort(key=lambda d: -abs(d["corr"]))
        return out

    # ------------------------------------------------------------------ API helpers
    def state(self, points=240):
        with self.lock:
            rows = list(self.rows)[-points:]
            arr = np.array(rows, dtype=float)
            series = {v: arr[:, k].round(3).tolist() for k, v in enumerate(self.vars)}
            return dict(
                t=self.t,
                speed=self.speed,
                series=series,
                current={v: float(arr[-1, k]) for k, v in enumerate(self.vars)},
                faults=dict(self.sim.faults),
                overrides={k: float(v) for k, v in self.sim.overrides.items()},
                risk=self.risk,
                events=list(self.events)[-40:],
                graph_version=self.graph_version,
                lab_version=self.lab_version,
                next_discovery_in=max(0, self.rediscover_every - (self.t - self.last_discovery_t)),
                calibration=self.calibration,
                risk_history=list(self.risk_history),
            )

    def graph_payload(self):
        with self.lock:
            g = dict(self.graph)
        g.pop("edges_set", None)
        return g

    def recommendation(self):
        with self.lock:
            return dict(rec=self.rec, corr_vs_causal=self.corr_vs_causal)

    def whatif(self, changes):
        H = self._snapshot(60)
        interventions = {v: float(d) for v, d in changes.items() if abs(d) > 1e-9}
        base = self.model.risk(H, None, HORIZON, 256, seed=7)
        alt = self.model.risk(H, interventions, HORIZON, 256, seed=7)
        keys = ("risk", "lo", "hi", "curve", "curve_lo", "curve_hi")
        show = ["bearing_temp", "vibration", "motor_current", "fan_speed"]
        return dict(
            baseline={k: base[k] for k in keys},
            intervened={k: alt[k] for k in keys},
            trajectories=dict(
                baseline={k: base["trajectories"][k] for k in show},
                intervened={k: alt["trajectories"][k] for k in show},
            ),
            interventions=interventions,
        )

    def set_fault(self, name, on):
        with self.lock:
            self.sim.set_fault(name, on)
        self._event("fault" if on else "info", f"{'Injected' if on else 'Cleared'}: {FAULTS[name]}")

    def intervene(self, changes):
        with self.lock:
            for v, d in changes.items():
                cur = self.sim.state[v]
                self.sim.overrides[v] = self.sim.overrides.get(v, 1.0) * (1 + d)
                M = self.meta_map[v]
                self._event(
                    "intervention",
                    f"Intervention applied: {M['label']} {_fmt_delta(d)} ({cur:.1f} → ~{cur * (1 + d):.1f} {M['unit']})",
                )

    def release(self):
        with self.lock:
            self.sim.overrides = {}
        self._event("info", "Interventions released: controls back on automatic")

    def meta(self):
        meta = {}
        for v in self.vars:
            m = dict(self.meta_map[v])
            if v in self.controls:
                m["kind"] = "control"
            if v in REF:
                m["ref"] = REF[v]
            meta[v] = m
        for c in self.custom:
            meta[c["id"]]["ref"] = (c["mean"], c["sd"])
        return dict(
            vars=self.vars,
            meta=meta,
            controls=self.controls,
            builtin_controls=list(CONTROLS),
            custom=self.custom,
            max_custom=MAX_CUSTOM,
            faults=FAULTS,
            outcome=OUTCOME,
            horizon=HORIZON,
            true_edges=self.true_edges,
        )

    # ------------------------------------------------------------------ Custom Lab
    def _rebuild(self, note):
        """Replay the machine's history with the current custom sensors installed and re-learn everything.
        Both live loops are blocked meanwhile, so nothing reads half-swapped state."""
        with self.analytics_lock, self.lock:
            self._init(self.seed, self.history_steps, note)

    def add_sensor(self, label, unit, mean, sd, causes, effects):
        if len(self.custom) >= MAX_CUSTOM:
            raise ValueError(f"At most {MAX_CUSTOM} custom sensors")
        base = "c_" + "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")[:24]
        cid, k = base, 2
        while cid in self.vars:
            cid, k = f"{base}_{k}", k + 1
        known = set(self.vars)
        for l in causes:
            if l["var"] not in known or l["var"] == OUTCOME:
                raise ValueError(f"Invalid cause {l['var']}")
        for l in effects:
            if l["var"] not in known:
                raise ValueError(f"Invalid effect {l['var']}")
        if not causes and not effects:
            raise ValueError("Give the sensor at least one hidden cause or effect")
        spec = dict(id=cid, label=label, unit=unit, mean=float(mean), sd=float(sd), causes=causes, effects=effects)
        self.custom.append(spec)
        M = {**self.meta_map, cid: dict(label=label)}
        links = [f"{M[l['var']]['label']} → {label} ({l['strength']:+.1f})" for l in causes]
        links += [f"{label} → {M[l['var']]['label']} ({l['strength']:+.1f})" for l in effects]
        self._rebuild(
            f"Installed sensor '{label}' with hidden links: {'; '.join(links)}. History replayed; the AI was not told."
        )
        return spec

    def remove_sensor(self, cid):
        spec = next((c for c in self.custom if c["id"] == cid), None)
        if spec is None:
            raise ValueError("Unknown sensor")
        self.custom = [c for c in self.custom if c["id"] != cid]
        self.custom = [
            dict(c, causes=[l for l in c["causes"] if l["var"] != cid], effects=[l for l in c["effects"] if l["var"] != cid])
            for c in self.custom
        ]
        self.custom_controls.pop(cid, None)
        self._rebuild(f"Removed sensor '{spec['label']}'. History replayed without it.")

    def add_control(self, var, lo, hi, cost):
        if var not in self.vars or var == OUTCOME:
            raise ValueError("Unknown variable")
        if var in CONTROLS:
            raise ValueError("Already a built-in control")
        if not (-0.9 <= lo < 0 < hi <= 2.0):
            raise ValueError("Range must include 0 (e.g. -30% to +30%)")
        with self.analytics_lock, self.lock:
            self.custom_controls[var] = dict(lo=float(lo), hi=float(hi), cost=float(cost))
            self.controls = {**CONTROLS, **self.custom_controls}
            self.model.controls = self.controls
            self.lab_version += 1
        self._event(
            "graph",
            f"New control: {self.meta_map[var]['label']} may be adjusted {lo * 100:+.0f}% to {hi * 100:+.0f}% (cost {cost:g}/1%)",
        )
        self._update_recommendation()

    def remove_control(self, var):
        with self.analytics_lock, self.lock:
            self.custom_controls.pop(var, None)
            self.controls = {**CONTROLS, **self.custom_controls}
            self.model.controls = self.controls
            self.sim.overrides.pop(var, None)
            self.lab_version += 1
        self._event("info", f"{self.meta_map[var]['label']} is no longer a control")
        self._update_recommendation()

    def reset_lab(self):
        self.custom, self.custom_controls = [], {}
        self._rebuild("Custom Lab cleared: back to the original machine.")
