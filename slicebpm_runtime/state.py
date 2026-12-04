"""The work folder: one lock per command, the state (state.json, written atomically), the event log (log.jsonl),
setpoints given on the command line and the mover limits."""
import fcntl
import json
import os
from pathlib import Path

from .config import AXES
from .util import die, now_iso


def lock(work, init=False):
    if not init and not (Path(work) / "state.json").is_file():
        die(f"no {Path(work).resolve() / 'state.json'}: run init first (or check --work)")
    f = open(Path(work) / ".lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        die(f"another slicebpm_runtime command is running on {work}")
    return f


def load_state(work):
    p = Path(work) / "state.json"
    if not p.exists():
        die(f"no {p.resolve()}: run init first")
    return json.loads(p.read_text())


def save_state(work, st):
    p = Path(work) / "state.json"
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(st, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def log(work, event):
    with open(Path(work) / "log.jsonl", "a") as f:
        f.write(json.dumps({"time": now_iso(), **event}) + "\n")


def parse_setpoints(items):
    sp = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in AXES:
            die(f"unknown axis {k!r} (axes: {' '.join(AXES)})")
        try:
            sp[k] = float(v)
        except ValueError:
            die(f"setpoint {it!r}: not a number (mm, as in the GUI)")
    return sp


def check_limits(st, sp):
    lim, out = st["limits"], []
    for x in AXES:
        if abs(sp[x] - st["setpoints_start"][x]) > lim["excursion_mm"] + 1e-9:
            out.append(f"{x} {sp[x]:+.3f} mm is {1e3 * (sp[x] - st['setpoints_start'][x]):+.0f} um from its start")
        if abs(sp[x]) > lim["abs_mm"] + 1e-9:
            out.append(f"{x} {sp[x]:+.3f} mm is beyond the absolute limit {lim['abs_mm']} mm")
    return out
