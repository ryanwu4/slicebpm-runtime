"""The whole block against the simulated machine (tests/sim_machine.py), on four machines: the results must equal
tests/data/expected/ (made with the tool as reviewed on 12-04), and every printed move table must match the proposal
and the GUI (checked by the simulation before it types). Then, on copies of each finished block: the mover-pot checks
with a fake pyepics, and the refusals the block does not reach. About a minute."""
import json
import shutil
import subprocess
import sys
import time

import h5py
import pytest

from conftest import REPO, RESPONSE, call
from slicebpm_runtime import block
from slicebpm_runtime.config import AXES
from slicebpm_runtime.pvs import GUI_PV, POT_PV

KEYS = ("true_sign", "pairs", "return", "return_gui_from_start_um", "overlap_y", "overlap_xy", "overlap_xy_spacing_um",
        "refusals")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("block")
    procs = {s: subprocess.Popen([sys.executable, "tests/sim_machine.py", str(RESPONSE), "--seed", str(s), "--dir",
                                  str(out)], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for s in range(4)}
    logs = {s: p.communicate()[0] for s, p in procs.items()}
    for s, p in procs.items():
        assert p.returncode == 0, logs[s][-3000:]
    return out, logs


@pytest.mark.parametrize("seed", range(4))
def test_block_results_as_expected(runs, seed):
    out, _ = runs
    got = json.loads((out / f"seed{seed}" / "result.json").read_text())
    want = json.loads((REPO / f"tests/data/expected/sim_seed{seed}.json").read_text())
    for k in KEYS:
        assert got[k] == want[k], k


@pytest.mark.parametrize("seed", range(4))
def test_block_meets_the_success_bar(runs, seed):
    """>= 70 % of the return miss removed within three steps; overlap at least halved; every pair's sign right."""
    got = json.loads((runs[0] / f"seed{seed}" / "result.json").read_text())
    assert all(p["sign"] == p["true"] for p in got["pairs"].values())
    assert got["return"][3][0] <= 0.3 * got["return"][0][0]
    assert got["overlap_y"][3][0] <= 0.5 * got["overlap_y"][0][0]
    assert got["overlap_xy"][3][0] <= 0.5 * got["overlap_xy"][0][0] and max(got["overlap_xy_spacing_um"]) < 10
    assert len(got["refusals"]) == 10


def test_block_prints_the_new_checks(runs):
    log = runs[1][0]
    assert "transmission 3218 / 2445" in log and "(the scan's z_target), witness - drive" in log
    assert "spacing change since the start held to ~1 um" in log


def block_copy(runs, tmp_path, seed=0):
    """A copy of a finished block (pairs on four axes, no move table waiting) and a maker of new scans: copies of its
    last scan with a later start (or t_start), a different sha256, and the mover setpoints given (default: as the
    last scan recorded them, the tool's present ones)."""
    src = runs[0] / f"seed{seed}"
    work = tmp_path / "work"
    shutil.copytree(src / "work", work)
    st = state(work)
    st["pending"] = None
    (work / "state.json").write_text(json.dumps(st))
    last = sorted(src.glob("scan_*.h5"))[-1]
    count = [0]

    def new_scan(t_start=None, setpoints=None):
        count[0] += 1
        p = tmp_path / f"new_{count[0]}.h5"
        shutil.copy(last, p)
        with h5py.File(p, "r+") as f:
            f["raw"].attrs["t_start"] = time.time() + count[0] if t_start is None else t_start
            f.attrs["copy"] = count[0]                   # a different sha256
            for x, v in (setpoints or {}).items():
                f["machine_state"].attrs[f"sext_mover:{GUI_PV[x]}"] = v
        return p

    def pair_scans(axis, h_um=200):
        """Four copies recording the pair's setpoints (0, +h, 0, -h on axis), the same beam in each."""
        sp = state(work)["setpoints"]
        return [new_scan(setpoints={axis: sp[axis] + d * h_um * 1e-3}) for d in (0, 1, 0, -1)]
    new_scan.pair = pair_scans
    return work, new_scan


def state(work):
    return json.loads((work / "state.json").read_text())


@pytest.mark.parametrize("seed", range(4))
def test_pot_checks(runs, seed, tmp_path, fake_epics):
    """The mover-pot checks against a fake pyepics serving the GUI setpoints and the pots."""
    work, new_scan = block_copy(runs, tmp_path, seed)
    off = {}                                             # offsets the fake pots carry (a slipped pot)

    def serve(gui, pots):
        fake_epics.update({GUI_PV[x]: gui[x] for x in AXES})
        fake_epics.update({POT_PV[x]: pots[x] + off.get(x, 0.0) for x in AXES})

    sp = state(work)["setpoints"]
    # 0. a block started with setpoints given has no pot offsets: a pot 0.2 mm off is warned about, not refused
    serve(sp, {x: sp[x] + (0.2 if x == "S2ER_x" else 0.01) for x in AXES})
    assert "no pot offset was read at init" in call(block.step, work, new_scan(), "overlap", check_pvs=True)
    call(block.applied, work, discard=True)
    # as if init had read the pots: offsets 0, but S1EL_x's pot slipped -0.12 mm
    st = state(work)
    st["pot_offset_start"] = {x: (-0.12 if x == "S1EL_x" else 0.0) for x in AXES}
    (work / "state.json").write_text(json.dumps(st))
    off["S1EL_x"] = -0.12
    # 1. sync with every pot at its setpoint (10 um off; S1EL_x at its offset): no warning
    serve(sp, {x: sp[x] + 0.01 for x in AXES})
    assert "not at the setpoint" not in call(block.sync, work, read_pvs=True)
    # 2. S2ER_x's pot 0.2 mm short: refused before the scan is read
    s1 = new_scan()
    serve(sp, {x: sp[x] + (0.2 if x == "S2ER_x" else 0.01) for x in AXES})
    assert "pots of S2ER_x" in call(block.step, work, s1, "overlap", check_pvs=True, ok=False)
    # 2b. a GUI setpoint moved by hand and not synced: refused
    serve({x: sp[x] + (0.05 if x == "S2EL_y" else 0.0) for x in AXES}, {x: sp[x] + 0.01 for x in AXES})
    assert "GUI setpoints differ" in call(block.step, work, s1, "overlap", check_pvs=True, ok=False)
    # 3. the mover arrives: the same scan is taken (the refusals did not use it)
    serve(sp, {x: sp[x] + 0.01 for x in AXES})
    assert "MOVE TABLE" in call(block.step, work, s1, "overlap", check_pvs=True)
    prop = {x: sp[x] + state(work)["pending"]["proposed_um"][x] * 1e-3 for x in AXES}
    moved = [x for x in AXES if state(work)["pending"]["proposed_um"][x] != 0]
    # 4. applied with read_pvs right after typing, one mover still 0.2 mm short: recorded, with a warning
    serve(prop, {x: prop[x] - (0.2 if x == moved[0] else 0.0) for x in AXES})
    assert f"WARNING: {moved[0]} not at the setpoint yet" in call(block.applied, work, read_pvs=True)
    # 5. a new block whose S1EL_x pot reads 0.15 mm low at init (slipped): noted, and kept as its offset
    off.clear()
    serve(sp, {x: sp[x] - (0.15 if x == "S1EL_x" else 0.0) for x in AXES})
    w2 = tmp_path / "work2"
    assert "pot - setpoint > 100 um at init: S1EL_x" in call(block.init, w2, RESPONSE, read_pvs=True)
    assert "not at the setpoint" not in call(block.sync, w2, read_pvs=True)


def test_new_reference_rebuilds_the_paired_columns(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    assert "columns rebuilt as c x the new model columns" in call(block.ref, work, [new_scan(), new_scan()])
    st = state(work)
    paired = [x for x, ax in st["axes"].items() if ax["c"] is not None]
    assert len(paired) == 4 and all(st["axes"][x]["source"].startswith("model x") for x in paired)
    assert all(len(st["axes"][x]["column"]) == len(st["ref"]["names"]) for x in paired)


def test_pair_without_a_signal_does_not_count(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    before = state(work)["axes"]["S2ER_x"]["source"]
    out = call(block.pair, work, "S2ER_x", new_scan.pair("S2ER_x"), 200)
    assert "this pair does NOT count" in out and f"the axis keeps: {before}" in out


def test_pair_needs_four_different_scans(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    s = new_scan()
    assert "not four different scans" in call(block.pair, work, "S2ER_x", [s, s, new_scan(), new_scan()], 200, ok=False)


def test_step_refusals(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    s = new_scan()
    assert "unknown axis S9_x" in call(block.step, work, s, "return", axes=["S9_x"], ok=False)
    assert "no usable axis" in call(block.step, work, s, "overlap", axes=["S1EL_x"], ok=False)
    out = call(block.step, work, s, "overlap", axes=["S1EL_x", "S2EL_y"])
    assert "not used (no pair yet): S1EL_x" in out                 # the refusals did not use the scan


def test_status_shows_an_unmarked_table(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    call(block.step, work, new_scan(), "overlap")
    assert "move table NOT marked yet" in call(block.status, work)
    assert "the unmarked move table is replaced" in call(block.sync, work, setpoints=state(work)["setpoints"])


def test_applied_refuses_a_typo_of_10_um(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    call(block.step, work, new_scan(), "return")
    st = state(work)
    prop = {x: st["setpoints"][x] + st["pending"]["proposed_um"][x] * 1e-3 for x in st["setpoints"]}
    x = next(x for x, v in st["pending"]["proposed_um"].items() if v)
    typed = lambda d: {a: round(v + (d if a == x else 0.0), 4) for a, v in prop.items()}     # noqa: E731
    assert "differ from the move table by > 5 um" in call(block.applied, work, setpoints=typed(0.010), ok=False)
    call(block.applied, work, setpoints=typed(0.004))
    assert state(work)["pending"]["applied"]


def test_scan_without_the_predicted_change_is_refused(runs, tmp_path):
    """The moves were marked applied, but the next scan shows none of their predicted change (the same beam)."""
    work, new_scan = block_copy(runs, tmp_path)
    call(block.step, work, new_scan(), "return")
    st = state(work)
    typed = {x: st["setpoints"][x] + st["pending"]["proposed_um"][x] * 1e-3 for x in st["setpoints"]}
    typed["S2ER_x"] += 0.2                                       # a large move, so the change is well above the noise
    call(block.applied, work, setpoints={x: round(v, 4) for x, v in typed.items()}, confirm=True)
    same = new_scan(setpoints=state(work)["setpoints"])          # the moves typed, but the same beam as before
    out = call(block.step, work, same, "return", ok=False)
    assert "of the change the last moves should make" in out and "Nothing was saved" in out
    assert "seen / predicted change along the prediction 0.00" in out
    call(block.step, work, same, "return", force_scan=True)


def test_sync_counts_as_a_move_for_the_scan_times(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    before = new_scan(t_start=time.time())
    time.sleep(0.1)
    call(block.sync, work, setpoints=state(work)["setpoints"])
    assert "before the last applied / sync" in call(block.step, work, before, "return", ok=False)


def test_figures(runs, tmp_path, capsys):
    """The step and pair figures draw from the calls' results (a copy of a finished block)."""
    import io

    from slicebpm_runtime import figures
    work, new_scan = block_copy(runs, tmp_path)
    figs = [figures.step(block.step(work, new_scan(), "return"))]
    block.applied(work, discard=True)
    figs.append(figures.pair(block.pair(work, "S2EL_y", new_scan.pair("S2EL_y"), 200)))
    for fig in figs:
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        assert buf.tell() > 10000 and len(fig.axes) == 4
    assert "return:" in figs[0]._suptitle.get_text() and "pair S2EL_y" in figs[1]._suptitle.get_text()


@pytest.mark.parametrize("seed", range(4))
def test_moves_marked_but_not_typed_are_refused(runs, seed):
    """The simulation's untyped moves (applied run, nothing typed): the next scan records the old setpoints."""
    got = json.loads((runs[0] / f"seed{seed}" / "result.json").read_text())
    assert got["moves_not_typed"].startswith("refused:") and "mover setpoints other than" in got["moves_not_typed"]


def test_scan_at_other_setpoints_refused(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    sp = state(work)["setpoints"]
    out = call(block.step, work, new_scan(setpoints={"S2EL_x": sp["S2EL_x"] + 0.05}), "return", ok=False)
    assert "S2EL_x" in out and "mover setpoints other than the tool's record" in out and "Nothing was saved" in out
    call(block.step, work, new_scan(setpoints={"S2EL_x": sp["S2EL_x"] + 0.004}), "return")     # within 5 um


def test_pair_file_out_of_place_refused(runs, tmp_path):
    """The +h scan taken with the mover still at its setpoint (or the files given in the wrong order)."""
    work, new_scan = block_copy(runs, tmp_path)
    scans = new_scan.pair("S2ER_y")
    with h5py.File(scans[1], "r+") as f:
        f["machine_state"].attrs[f"sext_mover:{GUI_PV['S2ER_y']}"] = state(work)["setpoints"]["S2ER_y"]
    assert "S2ER_y at its setpoint +h" in call(block.pair, work, "S2ER_y", scans, 200, ok=False)


def test_sextupole_strength_change_refused(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    s = new_scan()
    with h5py.File(s, "r+") as f:
        f["machine_state"].attrs["sext_bact:LI20:LGPS:2165"] = -3700.0
    assert "sextupole supply LI20:LGPS:2165" in call(block.step, work, s, "return", ok=False)
