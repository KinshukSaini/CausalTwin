# CausalTwin demo video script (target 4:30, limit 5:00)

## Before you record

- **Start fresh:** run `python server.py`, open http://localhost:8000 in Chrome, press **F11** for full screen,
  then click **Reset** and **Clear lab**. Wait about 30 s so the risk is low and steady.
- **Speed:** leave it on **2×**.
- **Recorder:** Windows **Win + Alt + R** (Xbox Game Bar) records the window. OBS works too. Record at 1080p.
- **Voice:** record the voiceover live, or record the screen first and add the voice afterwards. Doing them
  separately is easier: you can cut out the waiting parts.
- **Practice once.** The live risk takes 20–40 s to climb after you inject the fault. Fill that time by
  talking, or cut it out in editing.
- **Optional opener:** start with slide 1 of the deck for 5 seconds.

---

## Scene 1 · Hook (0:00 – 0:20)

**Show:** the title slide, or the dashboard with risk low and the graph animating.

**Say:**
> "AI can tell you a machine is about to fail. It can't tell you *why*, or what to change.
> This is CausalTwin: an AI that learns the cause-and-effect structure of a machine from its sensor logs,
> finds the root cause of a failure, and recommends the smallest fix that prevents it."

## Scene 2 · The problem (0:20 – 0:40)

**Show:** the dashboard. Hover over the **Cabinet Fan** node.

**Say:**
> "Here's why prediction isn't enough. This cabinet fan is strongly correlated with failures,
> more than spindle speed. A normal predictive model would flag it. But the fan only *reacts*
> to heat. Changing it does nothing. You need causation, not correlation."

## Scene 3 · The learned causal graph (0:40 – 1:25)

**Show and do:**
1. Point at the **Live causal graph** in the **Causal (learned)** view. Point at the "Re-learned 1.0 s" metric.
2. Click **Correlation (naive)**: the graph turns into a tangle of links.
3. Click **vs Ground truth**: the links are scored as correct or wrong.
4. Click back to **Causal (learned)**.

**Say:**
> "This graph was learned from raw sensor logs in about one second, with no physics coded in.
> Each arrow is a cause, and its thickness shows how confident the AI is.
> Here's what a correlation-based system sees instead: dozens of links, most of them fake.
> Because we built this simulated machine, we know its real wiring, so we can score the AI.
> It finds the real causal links with 98% precision, compared with 34% for correlation."

## Scene 4 · A failure starts (1:25 – 2:05)

**Do:** click **Coolant pump degradation** at the top.

**Show:** coolant flow drops, the bearing-temperature node glows, and the **Failure risk** gauge climbs.
Then the gold path lights up: **Coolant Flow → Bearing Temp → Failure**.

**Say:**
> "Now let's break something. The coolant pump starts degrading. Watch the left panel:
> coolant flow drops, the bearing heats up, and the 30-minute failure risk climbs.
> CausalTwin doesn't just raise an alarm. It traces the cause. The gold path is its diagnosis:
> coolant flow, through bearing temperature, to failure. It also keeps re-learning the graph
> as new data arrives, so the graph stays up to date as the machine changes."

## Scene 5 · The recommendation (2:05 – 2:40)

**Show:** the **Intervention engine** panel on the right. Zoom in or point at the top card, for example
"+X% Coolant Flow, risk 100% → 16%". Then scroll to the **Cabinet Fan: correlated, not causal** card.
Optionally scroll down to the **Correlation ≠ causation** chart.

**Say:**
> "On the right is the intervention engine. It simulates every possible change and picks the
> smallest one that brings the risk under target: increase coolant flow. It shows how much the
> risk drops, the causal path it works through, and how confident it is.
> And look: the cabinet fan is marked 'correlated, not causal'. A predictive model would
> send you to check the fan. That would be the wrong fix."

*If the risk is very high, the engine also shows a combined fix ("Apply both"). Mention it:
"when one change isn't enough, it finds the best combination."*

## Scene 6 · What-if simulator (2:40 – 3:10)

**Do:** click **Preview in what-if**, then drag the **Coolant Flow** slider up and down slowly.
Optionally drag the **Cabinet Fan** slider to show that the risk curve doesn't move.

**Say:**
> "Before touching the real machine, an operator can test any change here. The digital twin
> runs hundreds of simulated futures. Blue is doing nothing, green is with the change.
> Raise coolant flow and the risk curve and bearing temperature drop. Move the fan and nothing
> happens, because it isn't a cause."

## Scene 7 · Apply the fix (3:10 – 3:35)

**Do:** go back to the recommendation and click **Apply intervention** (or **Apply both**).

**Show:** bearing temperature and vibration fall, and the risk gauge drops into the green.
Point at the calibration line at the top of the **Event stream**.

**Say:**
> "Now we apply it to the machine. Temperature falls, vibration falls, and the risk drops,
> just as the model predicted before we acted. The event stream checks every forecast
> against what actually happened, so you can see how far to trust the AI."

## Scene 8 · Custom Lab: challenge the AI (3:35 – 4:15)

**Do:**
1. Click **Reset**, then scroll down to **Custom Lab**.
2. Click the **🛢 Oil pressure** preset. Point at the hidden links: Spindle Speed → Oil Pressure and
   Oil Pressure → Failure.
3. Click **Install & replay history** and wait a few seconds.
4. Show the **✓ found** marks on the installed-sensor card, and the new oil-pressure node with
   **NEW** badges in the graph.
5. *(Optional)* Under "Make a variable controllable", pick **Acoustic Level** and click **Add control**.
   The engine answers that it has no causal path to failure.

**Say:**
> "Don't just trust our machine. In the Custom Lab, anyone, including you, can add a new sensor
> and secretly wire it into the machine. Here, oil pressure depends on spindle speed and affects
> failure. We don't tell the AI any of that. It replays the history, re-learns the graph,
> and finds both hidden links. You can also make any variable controllable. Make a pure symptom
> like acoustic noise a control, and the engine correctly says changing it won't help."

## Scene 9 · Results and close (4:15 – 4:40)

**Show:** slide 5 of the deck (the four numbers), or the dashboard.

**Say:**
> "Everything is measured, not claimed: 98% causal-link precision, a calibrated failure forecast,
> and the predicted risk after a fix within about 7 points of the real outcome.
> It runs on a CPU, offline, using zero LLM tokens.
> CausalTwin: not just *when* a system will fail, but *why*, and the smallest fix that prevents it."

---

## Checklist: what the judges must see

- [ ] Causal graph vs the correlation tangle vs the ground-truth score
- [ ] Fault injected → risk rises → gold causal path
- [ ] The recommendation: change, risk before and after, causal path, confidence
- [ ] The cabinet fan flagged as **correlated, not causal**
- [ ] The what-if slider moving the risk curve
- [ ] **Apply intervention** → risk actually falls
- [ ] The Custom Lab finding hidden links (✓ found, NEW badges)
- [ ] The benchmark numbers

## Editing and upload

- Speed up or cut the waits (the risk climbing, the lab replay). Keep the total under 5:00.
- Upload to YouTube as **Unlisted**, or to Google Drive with sharing set to "Anyone with the link".
  Open the link in a private window to check that it plays before you submit.
