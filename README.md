# CausalTwin: AI that discovers *why* a system is failing

**Problem statement SNH-AI-01.** Most AI predicts *that* a machine will fail. CausalTwin learns a
**causal digital twin** of the machine from its sensor and event logs. It separates real causes from
mere correlations, simulates "what-if" interventions, and recommends the **smallest change that
prevents the failure**:

> "Increase coolant flow by 30% → 30-min failure risk 69% → 5%. Changing the cabinet fan:
> negligible effect (it is correlated with failure, but it is an effect, not a cause)."

## Run it

```powershell
python -m venv C:\Users\<you>\.venvs\causaltwin
C:\Users\<you>\.venvs\causaltwin\Scripts\pip install -r requirements.txt
C:\Users\<you>\.venvs\causaltwin\Scripts\python server.py      # → http://localhost:8000
C:\Users\<you>\.venvs\causaltwin\Scripts\python benchmark.py   # reproducible evidence, about 5 s
```

No GPU or internet is needed; the dashboard has zero external dependencies, so it works offline at the venue.

## What is inside (maps to the Expected Output list)

| Requirement | Where | How |
|---|---|---|
| Ingest heterogeneous time series + events | `simulator.py`, `engine.py` | 10 continuous sensors/controls plus binary failure events, streamed live; 4000 min of historical logs with fault episodes |
| Working causal AI engine | `discovery.py` | Lagged **PCMCI-style** discovery: PC condition selection, then MCI tests that remove autocorrelation and common-driver artefacts. Partial-correlation tests for sensors, **logistic likelihood-ratio tests** for the binary failure outcome, which is treated as a sink |
| Dynamic causal graph | `engine.py` | Re-learned every 120 min on a sliding 3000-min window (about 1 s); new/dropped links are flagged; **bootstrap confidence** per edge |
| Separate correlation from causation | dashboard | "Correlation (naive)" view (40-link hairball, about 34% real) vs "Causal" view; a correlation-vs-do()-effect chart per variable |
| What-if simulator | `scm.py` | Structural causal model fitted on the learned graph; **Monte-Carlo rollouts under soft interventions** do(X := X·(1+δ)); effects travel only along causal edges |
| Intervention recommendation engine | `scm.py` | For each control, searches the smallest δ (cost-weighted) that brings 30-min risk under 10%; falls back to the best two-knob combination |
| Confidence / explanation layer | `engine.py`, UI | Causal path in plain words + path confidence, 80% risk band, mechanism fit R², p-values, **live calibration** (predicted vs observed) |
| Demo on simulated data | `simulator.py` | CNC spindle cell with a hidden ground-truth causal graph, so the AI can be scored |

### The machine

```
Job Load → Spindle Speed → Motor Current → Bearing Temp → FAILURE
        ↘ Feed Rate ↗        Coolant Flow ↗  Ambient ↗    ↑
          Spindle Speed → Vibration ────────────────────────┘ → Acoustic
          Bearing Temp → Cabinet Fan   (the decoy: reacts to heat, cools nothing)
```

The **cabinet fan** is the decoy. It speeds up when the bearing is hot, so it is strongly correlated
with failures (r ≈ 0.6, more than spindle speed). A predictive model will happily use it. CausalTwin
shows it has no causal path to failure, and that changing it does nothing.

## Custom Lab: challenge the AI live

The panel at the bottom of the dashboard lets anyone, including the judges, change the machine:

- **Install a sensor with hidden links.** Give it a name, typical value and variability, plus hidden
  causes ("Spindle Speed → Oil Pressure, −0.6") and hidden effects ("Oil Pressure → Failure, −0.6").
  CausalTwin replays its history with the sensor fitted, *without being told the links*, and re-learns the
  graph. Discovered links appear with **NEW** badges, the lab card shows "✓ found" for each hidden link, and
  "vs Ground truth" scores the whole graph. Up to 4 sensors; presets: Humidity, Oil pressure, Dust (a decoy
  that is only an effect of vibration).
- **Make any variable controllable** with your own range and cost. It gets a what-if slider and joins the
  recommendation search. Making a pure symptom such as Acoustic Level a control is a good trap: the engine
  answers "no causal path to failure".

How a lab sensor behaves: it reads its causes one minute later (value = typical + Σ strength × the cause's
deviation, plus noise sized so its spread matches the variability you entered). A sensor without causes drifts
on its own. Tested: every preset link is found in 6 of 6 runs, and the built-in links stay at 96–100% recall.
Honest limit: causes that change slowly (ambient temperature, job load) need a strength of about 0.7 or more
to be detectable in 3,000 minutes of data, just as with real data.

## Benchmark (`python benchmark.py`)

| | Result |
|---|---|
| Causal discovery, 10 independent histories | **precision 0.98, recall 0.96**, 0.15 s per run |
| Correlation baseline (\|r\| ≥ 0.3) | precision 0.34 (about 25 spurious links per run) |
| 30-min failure forecast, 287 unseen windows | Brier **0.093** (base-rate guess: 0.250); predicted 49% vs observed 50% |
| Predicted vs actual risk after an intervention | mean absolute error **0.074** |

"Actual" means re-running the real simulator 120 times with the action applied: a genuine counterfactual check.

## 3-minute demo script

1. **(0:00) Hook.** "AI can tell you a machine will fail. It can't tell you what to change. Ours can."
2. **(0:20) Graph.** Point at the live causal graph: "Learned from raw logs in one second, with no hand-coded physics."
   Click **Correlation (naive)**: "This is what a correlation-based system sees: 40 links, two-thirds fake."
   Click **vs Ground truth**: "We built the machine, so we can score it: 13 of 13 real links, 0 fake."
3. **(0:50) Fault.** Click **Coolant pump degradation** at 2× speed. Coolant drops, the bearing glows, and the
   risk gauge climbs. The gold path lights up: Coolant Flow → Bearing Temp → Failure.
4. **(1:20) Recommendation.** The panel shows the smallest fix and its predicted risk drop. Point out
   **Cabinet Fan: "correlated, not causal"**: "A predictive model would tell you to look at the fan. Wrong."
5. **(1:45) What-if.** Click **Preview in what-if** and drag a slider; the risk curve and bearing-temp path respond.
6. **(2:10) Act.** Click **Apply intervention**. Watch temperature and vibration fall and the risk drop.
   "The model predicted it before we did it."
7. **(2:35) Trust.** Point at the live calibration line and the benchmark numbers. Close.

Tips: use **2×** speed (1× if you're talking slowly). **Reset** clears faults and interventions. If the risk
goes too high before you act, the engine falls back to a two-knob fix ("Apply both").

## Honest limitations (good answers for judges)

- The data is simulated (as the brief allows). Real deployments would need domain constraints, such as
  "ambient temperature can't be caused", which the engine already supports as `sinks`/background knowledge.
- The discovery tests are mostly linear (partial correlation) plus a logistic test for events; strongly
  non-linear plants would need kernel or mutual-information tests (drop-in replacements for `_partial_corr`).
- Causal sufficiency is assumed (no hidden confounders); a FCI/latent-variable extension is the natural next step.
- Sudden external changes (a new job arriving) can't be foreseen; the forecast reacts within minutes.
