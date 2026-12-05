"""Shared test data: the 12-03 10:57 slice-BPM scan, the response file, a fake pyepics, and a minimal work state."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCAN = REPO / "tests/data/pySliceBPM_00002_cont_2026-12-03-105753.h5"
RESPONSE = REPO / "response/slicebpm_response_D1203_E_B10_2_v1.json"
sys.path.insert(0, str(REPO))

from slicebpm_runtime.config import AXES  # noqa: E402


@pytest.fixture(scope="session")
def response():
    return json.loads(RESPONSE.read_text())


@pytest.fixture(scope="session")
def grid0(response):
    """The response's base grid point (dL1 = dL2 = 0)."""
    return next(q for q in response["grid"] if q["dL1_deg"] == 0 and q["dL2_deg"] == 0)


@pytest.fixture
def fake_epics(monkeypatch):
    """A stand-in pyepics: caget answers from the dict it returns (None for an unknown PV), and records each call."""
    values, calls = {}, []

    def caget(pv, timeout=None):
        calls.append(pv)
        return values.get(pv)
    mod = types.ModuleType("epics")
    mod.caget = caget
    monkeypatch.setitem(sys.modules, "epics", mod)
    values["_calls"] = calls
    return values


def make_state(**kw):
    """A work state with no pair, setpoints and start at 0, the default limits; keys in kw replace its own."""
    st = {"limits": {"trust_um": 200.0, "excursion_mm": 0.6, "abs_mm": 1.5},
          "setpoints": {x: 0.0 for x in AXES}, "setpoints_start": {x: 0.0 for x in AXES},
          "axes": {x: {"sign": 0, "c": None, "column": None, "source": "no pair yet", "updates": 0} for x in AXES},
          "response": {"state": "D1203_E_B10_2"}, "scans_used": [], "moved_at": None, "no_time_check": False}
    st.update(kw)
    return st


def solver_args(gain=1.0, rcond=0.0, hold=0.3):
    return types.SimpleNamespace(gain=gain, rcond=rcond, hold=hold)


def nan_columns(n):
    return np.full((n, len(AXES)), np.nan)


def call(fn, *args, ok=True, **kw):
    """One of block.py's calls, as the notebook makes it: its printed output, plus "REFUSED: reason" if refused; ok:
    whether it must succeed (True) or be refused (False)."""
    import io
    from contextlib import redirect_stdout

    from slicebpm_runtime.util import Refused
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            fn(*args, **kw)
    except Refused as exc:
        assert not ok, buf.getvalue() + f"REFUSED: {exc}"
        return buf.getvalue() + f"REFUSED: {exc}"
    assert ok, buf.getvalue() + "(not refused)"
    return buf.getvalue()
