"""console.ipynb: a clean notebook whose cells only call block / figures, each call with arguments its function takes,
and only names the settings cell defines."""
import ast
import builtins
import inspect
import json

import pytest

from conftest import REPO
from slicebpm_runtime import block, figures
from slicebpm_runtime.config import AXES

NB = json.loads((REPO / "console.ipynb").read_text())
CODE = [("".join(c["source"]), i) for i, c in enumerate(NB["cells"]) if c["cell_type"] == "code"]
SETTINGS = CODE[0][0]


def test_clean_notebook():
    assert NB["nbformat"] == 4 and all(c["outputs"] == [] and c["execution_count"] is None
                                       for c in NB["cells"] if c["cell_type"] == "code")


@pytest.mark.parametrize("src, i", CODE)
def test_calls_match_their_functions(src, i):
    modules = {"block": block, "figures": figures}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            mod = modules.get(node.func.value.id)
            if mod is None:
                continue
            fn = getattr(mod, node.func.attr, None)
            assert callable(fn), f"cell {i}: {node.func.value.id}.{node.func.attr} does not exist"
            inspect.signature(fn).bind(*[None] * len(node.args), **{k.arg: None for k in node.keywords})


@pytest.mark.parametrize("src, i", CODE[1:])
def test_cells_use_only_the_settings(src, i):
    known = {n.id for n in ast.walk(ast.parse(SETTINGS)) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    known |= {"block", "figures", "r"} | set(dir(builtins))
    used = {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert used <= known, f"cell {i}: {used - known}"


def test_settings():
    ns = {}
    exec(SETTINGS, ns)
    assert set(ns["PAIR_AXES"]) <= set(AXES) and (REPO / ns["RESPONSE"]).is_file()
    assert ns["WORK"].startswith("/") and ns["READ_PVS"] is True and ns["STEP_AXES"] is None
    assert ns["H_UM"] == {"S2ER_x": 200, "S2EL_y": 200, "S2EL_x": 300, "S2ER_y": 300} and set(ns["H_UM"]) == set(ns["PAIR_AXES"])


def test_dry_run_in_order(tmp_path, monkeypatch):
    """The console's code cells, run in order against the simulated machine (sim_machine.Machine, seed 0). Between
    cells the test does what the operator does: the scans (in pySliceBPM's folder layout), each pair's moves, the
    detune, typing each move table. Every cell must run without a refusal, and the block must end with four counted
    pairs and its moves recorded."""
    import sys
    import types
    from datetime import datetime, timedelta

    from conftest import RESPONSE
    from sim_machine import Machine
    from slicebpm_runtime.pvs import GUI_PV, POT_PV
    monkeypatch.chdir(REPO)
    M = Machine(json.loads(RESPONSE.read_text()), 0)
    trial = json.loads((REPO / "tests/data/fit_point_values_1204_0217.json").read_text())["values"]
    pv_axis = {**{GUI_PV[x]: (x, 0.0) for x in AXES}, **{POT_PV[x]: (x, 0.005) for x in AXES}}

    def caget(pv, timeout=None):                       # the GUI and the pots follow the simulated movers
        if pv in pv_axis:
            x, off = pv_axis[pv]
            return M.gui[x] + off
        return trial.get(pv)
    monkeypatch.setitem(sys.modules, "epics", types.SimpleNamespace(caget=caget, __version__="fake"))
    root, t0, k = tmp_path / "pySliceBPM", datetime.now() - timedelta(hours=1), [0]
    monkeypatch.setattr(block, "SCAN_ROOT", root)

    def scan():
        k[0] += 1
        t = t0 + timedelta(seconds=30 * k[0])
        folder = root / f"{t:%Y/%Y-%m/%Y-%m-%d}"
        folder.mkdir(parents=True, exist_ok=True)
        M.scan(folder / f"pySliceBPM_{k[0]:05d}_cont_{t:%Y-%m-%d-%H%M%S}.h5")

    ns = {}
    for n, (src, _) in enumerate(CODE):
        if "block.ref(" in src:
            scan()
            scan()
        elif "block.pair(" in src:
            x = ns["PAIR_AXES"][int(src.split("PAIR_AXES[")[1][0])]
            for h in (0.0, ns["H_UM"][x] * 1e-3, 0.0, -ns["H_UM"][x] * 1e-3):
                M.gui[x] = M.gui0[x] + h
                scan()
            M.gui[x] = M.gui0[x]
        elif "block.sync(" in src:
            M.gui["S2EL_x"] += 0.30                    # the detune, typed by hand
            M.gui["S2ER_x"] -= 0.25
        elif "block.step(" in src:
            scan()
        elif "block.applied(" in src:                  # type the table
            for x, v in json.loads((tmp_path / "work" / "state.json").read_text())["pending"]["proposed_um"].items():
                M.gui[x] += v * 1e-3
        exec(compile(src, f"console cell {n}", "exec"), ns)
        if n == 0:                                     # the settings, for the dry run
            row = next(q for q in json.loads(RESPONSE.read_text())["grid"] if q["dL1_deg"] == 0 and q["dL2_deg"] == 0)
            ns.update(WORK=str(tmp_path / "work"), L1_DEG=row["L1_deg"], L2_DEG=row["L2_deg"])
    st = json.loads((tmp_path / "work" / "state.json").read_text())
    assert all(st["axes"][x]["c"] is not None for x in ns["PAIR_AXES"])
    log = [json.loads(s)["cmd"] for s in (tmp_path / "work" / "log.jsonl").read_text().splitlines()]
    assert log == ["init", "ref", "pair", "pair", "pair", "pair", "sync", "step", "applied", "step", "applied", "step",
                   "applied", "machine"]
