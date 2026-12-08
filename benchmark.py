"""Reproducible evidence for the pitch: `python benchmark.py` (about 1-2 minutes).

1. Causal discovery vs ground truth, over several independent histories, against a correlation baseline.
2. Calibration of the 30-minute failure forecast on an unseen stream.
3. Intervention effects predicted by the twin vs what the real simulator does when the action is taken.
"""
import copy
import sys
import time

import numpy as np

from causaltwin.discovery import correlation_graph, discover, score_against_truth, summarize_edges
from causaltwin.scm import CausalModel
from causaltwin.simulator import CONTROLS, TRUE_EDGES, VARS, generate_history

FI = VARS.index("failure")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def section(title):
    print("\n" + title + "\n" + "-" * len(title))


def discovery_benchmark(seeds=range(1, 11)):
    section("1. Causal discovery vs ground truth (13 true links, 110 candidate links)")
    rows = []
    for seed in seeds:
        _, X, _ = generate_history(4000, seed)
        t = time.time()
        links, _ = discover(X[-3000:], binary=(FI,), sinks=(FI,))
        dt = time.time() - t
        c = score_against_truth(summarize_edges(links, VARS).keys(), TRUE_EDGES)
        k = score_against_truth(correlation_graph(X[-3000:], VARS).keys(), TRUE_EDGES, directed=False)
        rows.append((c["precision"], c["recall"], k["precision"], k["recall"], dt))
        print(
            f"  history {seed:2d}: causal P={c['precision']:.2f} R={c['recall']:.2f} | "
            f"correlation P={k['precision']:.2f} R={k['recall']:.2f} ({k['fp']} spurious) | {dt:.2f}s"
        )
    a = np.array(rows)
    print(
        f"  MEAN       : causal P={a[:, 0].mean():.2f} R={a[:, 1].mean():.2f} | "
        f"correlation P={a[:, 2].mean():.2f} R={a[:, 3].mean():.2f} | {a[:, 4].mean():.2f}s per run"
    )


def fitted_model(seed=2):
    sim, X, _ = generate_history(4000, seed)
    _, parents = discover(X[-3000:], binary=(FI,), sinks=(FI,))
    return sim, X, CausalModel(VARS, "failure", CONTROLS).fit(X[-3000:], parents)


def calibration_benchmark(model):
    section("2. Calibration of 'failure within 30 min' on an unseen stream")
    _, Y, _ = generate_history(3000, 99)
    fails = Y[:, FI]
    ps, ys = [], []
    for t in range(100, len(Y) - 31, 10):
        ps.append(model.risk(Y[t - 60 : t + 1], None, 30, 128, seed=t)["risk"])
        ys.append(fails[t + 1 : t + 31].max())
    ps, ys = np.array(ps), np.array(ys)
    print(f"  {len(ps)} forecasts · mean predicted {ps.mean():.2f} vs observed {ys.mean():.2f} · Brier {((ps - ys) ** 2).mean():.3f}")
    print(f"  (always predicting the base rate would score Brier {((ys.mean() - ys) ** 2).mean():.3f})")
    for lo, hi in [(0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.01)]:
        k = (ps >= lo) & (ps < hi)
        if k.sum():
            print(f"    predicted {lo:.1f}-{min(hi, 1):.1f}: n={k.sum():3d}  mean predicted {ps[k].mean():.2f}  observed {ys[k].mean():.2f}")


def true_risk(sim0, overrides=None, reps=120):
    fails = 0
    for r in range(reps):
        s = copy.deepcopy(sim0)
        s.rng = np.random.default_rng(5000 + r)
        if overrides:
            s.overrides = dict(overrides)
        hit = 0
        for _ in range(30):
            s.step()
            hit = hit or s.state["failure"]
        fails += hit
    return fails / reps


def intervention_benchmark(sim, X, model):
    section("3. Predicted vs actual effect of interventions (actual = re-running the simulator with the action)")
    sim.load_range, sim.load_target = (60.0, 75.0), 68.0
    rows = list(X[-60:])
    for _ in range(60):
        sim.step()
        rows.append(sim.row())
    sim.set_fault("coolant_degradation", True)
    errs = []
    for k in range(1, 141):
        sim.step()
        rows.append(sim.row())
        if k not in (90, 110, 125, 140):
            continue
        H = np.array(rows[-60:])
        line = []
        for var, d in [("coolant_flow", 0.3), ("spindle_speed", -0.2), ("feed_rate", -0.2), ("fan_speed", 0.5)]:
            pred = model.risk(H, {var: d}, 30, 192)["risk"]
            act = true_risk(sim, {var: 1 + d})
            errs.append(abs(pred - act))
            line.append(f"{var.split('_')[0]} {d:+.0%}: {pred:.2f}/{act:.2f}")
        base_p, base_a = model.risk(H, None, 30, 192)["risk"], true_risk(sim)
        errs.append(abs(base_p - base_a))
        print(f"  t+{k:3d}  no action {base_p:.2f}/{base_a:.2f} | " + " | ".join(line) + "   (predicted/actual)")
    print(f"  mean absolute error of predicted risk: {np.mean(errs):.3f}")


if __name__ == "__main__":
    t0 = time.time()
    discovery_benchmark()
    sim, X, model = fitted_model()
    calibration_benchmark(model)
    intervention_benchmark(sim, X, model)
    print(f"\nDone in {time.time() - t0:.0f}s")
