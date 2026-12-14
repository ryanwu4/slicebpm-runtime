"""The calls on their own (block.py): the refusals the simulated block does not reach, argument checks, status, and a
refused call leaving the work folder usable in the same process (as in a notebook)."""
import json
import shutil

import h5py
import pytest

from conftest import RESPONSE, SCAN, call
from slicebpm_runtime import block
from slicebpm_runtime.config import AXES

START = dict(zip(AXES, (0.6, -1.0, 0.98, 0.2, 0.64, -0.77, -0.5, -0.5)))


@pytest.fixture
def work(tmp_path):
    call(block.init, tmp_path / "w", RESPONSE, setpoints=START)
    return tmp_path / "w"


def test_init_refuses_an_existing_block(work):
    assert "a block in progress" in call(block.init, work, RESPONSE, setpoints=START, ok=False)


def test_init_needs_all_eight_setpoints(tmp_path):
    seven = {x: v for x, v in START.items() if x != "S1ER_y"}
    assert "setpoints missing for S1ER_y" in call(block.init, tmp_path / "w", RESPONSE, setpoints=seven, ok=False)


def test_init_grid_point_and_warning(tmp_path):
    assert "(dL1 +0, dL2 -2)" in call(block.init, tmp_path / "w", RESPONSE, setpoints=START, dl1=0.4, dl2=-1.7)
    assert "WARNING: the nearest grid point" in call(block.init, tmp_path / "w2", RESPONSE, setpoints=START, dl1=3)


def test_read_pvs_and_setpoints_exclusive(work):
    assert "give one of them" in call(block.sync, work, read_pvs=True, setpoints=START, ok=False)


def test_sync_needs_all_eight(work):
    assert "sync needs all 8" in call(block.sync, work, setpoints=dict(list(START.items())[:3]), ok=False)


def test_calls_need_a_reference_or_a_move_table(work):
    assert "no reference" in call(block.step, work, SCAN, "return", ok=False)
    assert "no move table waiting" in call(block.applied, work, ok=False)


def test_argument_checks(work):
    call(block.ref, work, SCAN, accept_poor_match=True)
    assert "unknown axis" in call(block.pair, work, "S9_x", [SCAN] * 4, 200, ok=False)
    assert "needs four scans" in call(block.pair, work, "S2EL_x", [SCAN] * 3, 200, ok=False)
    assert "\"return\" or \"overlap\"" in call(block.step, work, SCAN, "back", ok=False)
    assert "unknown channel(s) z1" in call(block.step, work, SCAN, "overlap", channels=["z1"], ok=False)


def test_poor_match_refused_without_consent(work):
    out = call(block.ref, work, SCAN, ok=False)
    assert "POOR MATCH" in out and "Nothing was saved" in out


def test_scan_without_recorded_setpoints_is_noted(work):
    """12-03's scan predates pySliceBPM's recording of the mover setpoints (12-04): noted, not checked."""
    assert "records no mover setpoints (the pySliceBPM GUI, or its notebooks before 12-04): not checked" in call(
        block.ref, work, SCAN, accept_poor_match=True)


def test_status(work):
    call(block.ref, work, SCAN, accept_poor_match=True)
    out = call(block.status, work)
    assert "reference:" in out and "(POOR MATCH accepted)" in out and "at start" in out


def test_init_refuses_a_file_that_is_not_a_response(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema": "something else"}')
    assert "not a slicebpm_response/1 file" in call(block.init, tmp_path / "w", bad, setpoints=START, ok=False)


def test_response_state_without_spacing_sensitivity(tmp_path):
    r = json.loads(RESPONSE.read_text())
    r["state"]["name"] = "another_state"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(r))
    out = call(block.init, tmp_path / "w", other, setpoints=START)
    assert "NOTE: no spacing sensitivity for response state another_state" in out


def test_ref_refusals(work, tmp_path):
    assert "the same scan is given twice" in call(block.ref, work, [SCAN, SCAN], accept_poor_match=True, ok=False)
    other = tmp_path / "q0d.h5"
    shutil.copy(SCAN, other)
    with h5py.File(other, "r+") as f:
        f.attrs["Q0D_B"] = -110.0
    assert "Q0D differs between the reference scans" in call(block.ref, work, [SCAN, other], accept_poor_match=True,
                                                             ok=False)


def test_ref_with_a_given_cut(work):
    assert "drive / witness cut 9.930 GeV (given)" in call(block.ref, work, SCAN, accept_poor_match=True, cut_GeV=9.93)


def test_missing_scan_file(work):
    assert "no file" in call(block.ref, work, "nonexistent.h5", ok=False)


def test_a_refused_call_leaves_the_work_folder_usable(work):
    """In a notebook the refused call's exception stays referenced; the next calls must still get the work folder."""
    from slicebpm_runtime.util import Refused
    try:
        block.ref(work, SCAN)                                     # refused: poor match
    except Refused as exc:
        kept = exc                                                # noqa: F841 (held, as IPython holds the last one)
    call(block.ref, work, SCAN, accept_poor_match=True)
    assert "reference:" in call(block.status, work)


def test_reference_scans_at_other_jaw_settings_refused(work, tmp_path):
    from slicebpm_runtime.util import Refused
    other = tmp_path / "other.h5"
    shutil.copy(SCAN, other)
    with h5py.File(other, "r+") as f:
        f["machine_state"].attrs["right_jaw_set"] = 0.85
        f.attrs["timestamp"] = "2026-12-03T10:59:00"
    with pytest.raises(Refused, match="jaw gap setting differs between the reference scans"):
        block.ref(work, [SCAN, other], accept_poor_match=True)
