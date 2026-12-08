"""CausalTwin web server: `python server.py`, then open http://localhost:8000"""
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from causaltwin.engine import Twin
from causaltwin.simulator import FAULTS

ROOT = Path(__file__).parent
app = FastAPI(title="CausalTwin")
twin = Twin()


class Changes(BaseModel):
    changes: dict[str, float]


class Fault(BaseModel):
    name: str
    on: bool


class Speed(BaseModel):
    speed: float


class Link(BaseModel):
    var: str
    strength: float = Field(ge=-1.0, le=1.0)


class Sensor(BaseModel):
    label: str = Field(min_length=1, max_length=28)
    unit: str = Field(default="", max_length=10)
    mean: float = 50.0
    sd: float = Field(default=5.0, gt=0)
    causes: list[Link] = []
    effects: list[Link] = []


class Control(BaseModel):
    var: str
    lo: float = -0.3
    hi: float = 0.3
    cost: float = Field(default=1.0, gt=0, le=10)


def _check_controls(changes):
    for v, d in changes.items():
        if v not in twin.controls:
            raise HTTPException(400, f"{v} is not controllable")
        c = twin.controls[v]
        if not (c["lo"] - 1e-9 <= d <= c["hi"] + 1e-9):
            raise HTTPException(400, f"{v} change {d:+.0%} is outside the allowed range")


@app.get("/api/meta")
def meta():
    return twin.meta()


@app.get("/api/state")
def state():
    return twin.state()


@app.get("/api/graph")
def graph():
    return twin.graph_payload()


@app.get("/api/recommendation")
def recommendation():
    return twin.recommendation()


@app.post("/api/whatif")
def whatif(body: Changes):
    _check_controls(body.changes)
    return twin.whatif(body.changes)


@app.post("/api/intervene")
def intervene(body: Changes):
    _check_controls(body.changes)
    twin.intervene(body.changes)
    return {"ok": True}


@app.post("/api/release")
def release():
    twin.release()
    return {"ok": True}


@app.post("/api/fault")
def fault(body: Fault):
    if body.name not in FAULTS:
        raise HTTPException(400, "unknown fault")
    twin.set_fault(body.name, body.on)
    return {"ok": True}


@app.post("/api/reset")
def reset():
    twin.reset()
    return {"ok": True}


@app.post("/api/speed")
def speed(body: Speed):
    twin.speed = max(1.0, min(20.0, body.speed))
    return {"speed": twin.speed}


# ---------------------------------------------------------------- Custom Lab
def _lab(fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return twin.meta()


@app.post("/api/custom/sensor")
def add_sensor(body: Sensor):
    nonzero = lambda ls: [l.model_dump() for l in ls if abs(l.strength) > 1e-9]
    return _lab(twin.add_sensor, body.label.strip(), body.unit.strip(), body.mean, body.sd, nonzero(body.causes), nonzero(body.effects))


@app.delete("/api/custom/sensor/{cid}")
def remove_sensor(cid: str):
    return _lab(twin.remove_sensor, cid)


@app.post("/api/custom/control")
def add_control(body: Control):
    return _lab(twin.add_control, body.var, body.lo, body.hi, body.cost)


@app.delete("/api/custom/control/{var}")
def remove_control(var: str):
    return _lab(twin.remove_control, var)


@app.post("/api/custom/reset")
def reset_lab():
    return _lab(twin.reset_lab)


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
