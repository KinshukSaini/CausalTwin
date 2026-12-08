"""Factory machine digital twin: a CNC spindle cell simulated as a structural causal model.

Every causal effect acts with a one-step lag (1 step = 1 simulated minute), so the
ground-truth graph below is exactly what a lagged causal discovery method should recover.
The cabinet fan is a deliberate decoy: it reacts to bearing temperature (so it is strongly
correlated with failures) but has no effect on the bearing at all.
"""
import math

import numpy as np

VARS = [
    "ambient_temp",
    "load",
    "spindle_speed",
    "feed_rate",
    "coolant_flow",
    "motor_current",
    "bearing_temp",
    "vibration",
    "fan_speed",
    "acoustic",
    "failure",
]

META = {
    "ambient_temp": dict(label="Ambient Temp", unit="°C", kind="environment"),
    "load": dict(label="Job Load", unit="%", kind="environment"),
    "spindle_speed": dict(label="Spindle Speed", unit="RPM", kind="control"),
    "feed_rate": dict(label="Feed Rate", unit="mm/min", kind="control"),
    "coolant_flow": dict(label="Coolant Flow", unit="L/min", kind="control"),
    "motor_current": dict(label="Motor Current", unit="A", kind="sensor"),
    "bearing_temp": dict(label="Bearing Temp", unit="°C", kind="sensor"),
    "vibration": dict(label="Vibration", unit="mm/s", kind="sensor"),
    "fan_speed": dict(label="Cabinet Fan", unit="%", kind="control"),
    "acoustic": dict(label="Acoustic Level", unit="dB", kind="sensor"),
    "failure": dict(label="Failure", unit="", kind="outcome"),
}

# Variables an operator can change, with the allowed relative range and a cost weight
# (how expensive a 1% change is: slowing the spindle costs throughput, the fan is cheap).
CONTROLS = {
    "spindle_speed": dict(lo=-0.40, hi=0.10, cost=1.6),
    "feed_rate": dict(lo=-0.40, hi=0.10, cost=1.4),
    "coolant_flow": dict(lo=-0.10, hi=0.80, cost=1.0),
    "fan_speed": dict(lo=-0.50, hi=0.80, cost=0.4),
}

TRUE_EDGES = [
    ("ambient_temp", "bearing_temp"),
    ("load", "spindle_speed"),
    ("load", "feed_rate"),
    ("spindle_speed", "motor_current"),
    ("feed_rate", "motor_current"),
    ("motor_current", "bearing_temp"),
    ("coolant_flow", "bearing_temp"),
    ("spindle_speed", "vibration"),
    ("bearing_temp", "vibration"),
    ("bearing_temp", "fan_speed"),
    ("vibration", "acoustic"),
    ("bearing_temp", "failure"),
    ("vibration", "failure"),
]

# Typical level and spread of each built-in variable (measured on a long run). Used to scale custom links.
REF = {
    "ambient_temp": (26.2, 3.9),
    "load": (70.0, 15.3),
    "spindle_speed": (3246.0, 392.0),
    "feed_rate": (409.0, 46.5),
    "coolant_flow": (38.0, 4.6),
    "motor_current": (26.2, 2.5),
    "bearing_temp": (68.3, 5.7),
    "vibration": (5.15, 1.7),
    "fan_speed": (36.5, 13.0),
    "acoustic": (70.4, 5.7),
}
# Per-step noise of each built-in mechanism ("failure" is in logit units). A custom link of strength s
# adds LINK_GAIN * s * NOISE[target] per standard deviation of its cause, every minute; so strength 1
# is about as strong as the built-in links, and 0.1 is subtle but still detectable.
NOISE = {
    "ambient_temp": 0.5,
    "load": 1.5,
    "spindle_speed": 60.0,
    "feed_rate": 6.0,
    "coolant_flow": 0.6,
    "motor_current": 0.4,
    "bearing_temp": 0.4,
    "vibration": 0.4,
    "fan_speed": 5.0,
    "acoustic": 2.5,
    "failure": 1.0,
}
LINK_GAIN = 1.5
# A custom sensor with causes *reads* them: value = mean + sd * sum(strength * z(cause, 1 min ago)) + noise,
# with the noise sized so the total spread stays at the sd the user entered. Without causes it drifts
# smoothly on its own (AR memory below).
CUSTOM_MEMORY = 0.8
MAX_CUSTOM = 4


def custom_links(custom):
    """All hidden links of user-defined sensors as (cause, effect, strength)."""
    out = []
    for c in custom or []:
        out += [(l["var"], c["id"], float(l["strength"])) for l in c.get("causes", [])]
        out += [(c["id"], l["var"], float(l["strength"])) for l in c.get("effects", [])]
    return out


def true_edges(custom=None):
    return TRUE_EDGES + [(a, b) for a, b, _ in custom_links(custom)]


FAULTS = {
    "coolant_degradation": "Coolant pump degradation",
    "heat_wave": "Heat wave (+9 °C ambient)",
    "heavy_job": "Heavy job (load 97%)",
}


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


class FactorySim:
    def __init__(self, seed=0, custom=None):
        self.rng = np.random.default_rng(seed)
        self.custom = list(custom or [])
        self.vars = VARS[:-1] + [c["id"] for c in self.custom] + ["failure"]
        self.links = custom_links(self.custom)
        self.cref = {c["id"]: (float(c["mean"]), float(c["sd"])) for c in self.custom}
        self.ccauses = {c["id"]: [(l["var"], float(l["strength"])) for l in c.get("causes", [])] for c in self.custom}
        self.t = 0
        self.state = dict(
            ambient_temp=24.0,
            load=70.0,
            spindle_speed=3250.0,
            feed_rate=410.0,
            coolant_flow=40.0,
            motor_current=26.2,
            bearing_temp=65.0,
            vibration=4.0,
            fan_speed=45.0,
            acoustic=67.0,
            failure=0.0,
        )
        for k, (mean, _) in self.cref.items():
            self.state[k] = mean
        self.faults = {k: False for k in FAULTS}
        self.pump_health = 1.0
        self.heat = 0.0
        self.load_target = 70.0
        self.load_range = (45.0, 90.0)  # random job sizes; the live demo narrows this to steady jobs
        self.overrides = {}  # var -> multiplier: an operator runs this control d% above/below its natural value
        self.latent = {}  # natural (pre-intervention) state of adjusted controls
        self.last_p_fail = 0.0

    def set_fault(self, name, on):
        self.faults[name] = bool(on)

    def step(self):
        s, n = self.state, self.rng.normal

        def own(v):  # a variable's own past evolves on its natural (un-adjusted) value
            return self.latent.get(v, s[v])

        def z(v):
            mean, sd = self.cref.get(v) or REF[v]
            return (s[v] - mean) / sd

        def extra(target):  # contribution of user-defined hidden links into a built-in variable
            if not self.links:
                return 0.0
            return sum(LINK_GAIN * k * z(a) * NOISE[target] for a, b, k in self.links if b == target)

        self.pump_health += ((0.55 if self.faults["coolant_degradation"] else 1.0) - self.pump_health) * 0.015
        self.heat += ((9.0 if self.faults["heat_wave"] else 0.0) - self.heat) * 0.04
        if self.rng.random() < 0.01:
            self.load_target = float(self.rng.uniform(*self.load_range))
        load_target = 97.0 if self.faults["heavy_job"] else self.load_target

        new = {}
        day = 24 + 3 * math.sin(2 * math.pi * self.t / 720)
        new["ambient_temp"] = 0.95 * own("ambient_temp") + 0.05 * (day + self.heat) + n(0, 0.5) + extra("ambient_temp")
        new["load"] = 0.9 * own("load") + 0.1 * load_target + n(0, 1.5) + extra("load")
        new["spindle_speed"] = 0.8 * own("spindle_speed") + 0.2 * (1500 + 25 * s["load"]) + n(0, 60) + extra("spindle_speed")
        new["feed_rate"] = 0.8 * own("feed_rate") + 0.2 * (200 + 3 * s["load"]) + n(0, 6) + extra("feed_rate")
        new["coolant_flow"] = 0.85 * own("coolant_flow") + 0.15 * (40 * self.pump_health) + n(0, 0.6) + extra("coolant_flow")
        new["motor_current"] = (
            0.5 * own("motor_current")
            + 0.5 * (5 + 0.004 * s["spindle_speed"] + 0.02 * s["feed_rate"])
            + n(0, 0.4)
            + extra("motor_current")
        )
        new["bearing_temp"] = (
            0.85 * own("bearing_temp")
            + 0.15 * (s["ambient_temp"] + 1.6 * s["motor_current"] - 0.9 * s["coolant_flow"] + 34.4)
            + n(0, 0.4)
            + extra("bearing_temp")
        )
        new["vibration"] = (
            0.6 * own("vibration")
            + 0.4 * (0.002 * (s["spindle_speed"] - 1300) + 0.25 * max(0.0, s["bearing_temp"] - 64))
            + n(0, 0.4)
            + extra("vibration")
        )
        new["fan_speed"] = (
            0.6 * own("fan_speed")
            + 0.4 * min(100.0, max(10.0, 20 + 2 * (s["bearing_temp"] - 60)))
            + n(0, 5)
            + extra("fan_speed")
        )
        new["acoustic"] = 0.5 * own("acoustic") + 0.5 * (55 + 3 * s["vibration"]) + n(0, 2.5) + extra("acoustic")
        for c, (mean, sd) in self.cref.items():
            causes = self.ccauses[c]
            if causes:
                explained = sum(k * k for _, k in causes)
                new[c] = mean + sd * sum(k * z(a) for a, k in causes) + n(0, sd * math.sqrt(max(0.1, 1 - explained)))
            else:
                m = CUSTOM_MEMORY
                new[c] = m * own(c) + (1 - m) * mean + n(0, sd * math.sqrt(1 - m * m))

        for var in list(self.latent):
            if var not in self.overrides:
                del self.latent[var]
        for var, mult in self.overrides.items():
            self.latent[var] = new[var]
            new[var] = new[var] * mult
        new["fan_speed"] = min(100.0, max(0.0, new["fan_speed"]))

        p = _sigmoid(0.35 * (s["bearing_temp"] - 82) + 1.2 * (s["vibration"] - 6.5) + extra("failure"))
        self.last_p_fail = p
        new["failure"] = 1.0 if self.rng.random() < p else 0.0

        self.state = new
        self.t += 1
        return new

    def row(self):
        return [self.state[v] for v in self.vars]


def generate_history(steps=4000, seed=1, custom=None):
    """A historical log with random stress episodes, so the data covers both healthy and failing regimes."""
    sim = FactorySim(seed, custom)
    rng = np.random.default_rng(seed + 100)
    rows, events = [], []
    remaining = {k: 0 for k in FAULTS}
    names = list(FAULTS)
    next_episode = int(rng.integers(100, 300))
    for t in range(steps):
        for f in FAULTS:
            if remaining[f] > 0:
                remaining[f] -= 1
                if remaining[f] == 0:
                    sim.set_fault(f, False)
        if t == next_episode:
            f = names[int(rng.integers(len(names)))]
            if remaining[f] == 0:
                remaining[f] = int(rng.integers(120, 260))
                sim.set_fault(f, True)
                events.append(dict(t=t, type="fault", name=f))
            next_episode = t + int(rng.integers(250, 550))
        sim.step()
        rows.append(sim.row())
        if sim.state["failure"]:
            events.append(dict(t=t, type="failure"))
    for f in FAULTS:
        sim.set_fault(f, False)
    return sim, np.array(rows), events
