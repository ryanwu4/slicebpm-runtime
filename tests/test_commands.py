"""The command line on its own: the refusals the simulated block does not reach, status and version."""
import json
import shutil
import subprocess
import sys

import h5py
import pytest

from conftest import REPO, RESPONSE, SCAN
from slicebpm_runtime import code_sha256
from slicebpm_runtime.config import AXES

START = [f"{a}={v}" for a, v in zip(AXES, (0.6, -1.0, 0.98, 0.2, 0.64, -0.77, -0.5, -0.5))]


def tool(*args, ok=True):
    r = subprocess.run([sys.executable, "-m", "slicebpm_runtime", *map(str, args)], capture_output=True, text=True,
                       cwd=REPO)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


@pytest.fixture
def work(tmp_path):
    tool("init", "--work", tmp_path / "w", "--response", RESPONSE, "--setpoints", *START)
    return tmp_path / "w"


def test_version_is_the_code_hash():
    assert tool("version").strip() == code_sha256()


def test_help_lists_the_commands():
    out = tool("--help")
    assert all(c in out for c in ("init", "ref", "pair", "step", "applied", "sync", "status", "machine", "version"))


def test_init_refuses_an_existing_block(work):
    out = tool("init", "--work", work, "--response", RESPONSE, "--setpoints", *START, ok=False)
    assert "a block in progress" in out


def test_init_needs_all_eight_setpoints(tmp_path):
    out = tool("init", "--work", tmp_path / "w", "--response", RESPONSE, "--setpoints", *START[:7], ok=False)
    assert "setpoints missing for S1ER_y" in out


def test_init_grid_point_and_warning(tmp_path):
    out = tool("init", "--work", tmp_path / "w", "--response", RESPONSE, "--setpoints", *START, "--dl1", "0.4",
               "--dl2", "-1.7")
    assert "(dL1 +0, dL2 -2)" in out
    out = tool("init", "--work", tmp_path / "w2", "--response", RESPONSE, "--setpoints", *START, "--dl1", "3")
    assert "WARNING: the nearest grid point" in out


def test_read_pvs_and_setpoints_exclusive(work):
    out = tool("sync", "--work", work, "--read-pvs", "--setpoints", *START, ok=False)
    assert "give one of them" in out


def test_sync_needs_all_eight(work):
    assert "sync needs all 8" in tool("sync", "--work", work, "--setpoints", *START[:3], ok=False)


def test_commands_need_a_reference_or_a_move_table(work):
    assert "no reference" in tool("step", "--work", work, SCAN, "--objective", "return", ok=False)
    assert "no move table waiting" in tool("applied", "--work", work, ok=False)


def test_unknown_axis_in_pair(work):
    tool("ref", "--work", work, SCAN, "--accept-poor-match")
    assert "unknown axis" in tool("pair", "--work", work, "S9_x", SCAN, SCAN, SCAN, SCAN, "--h-um", 200, ok=False)


def test_poor_match_refused_without_consent(work):
    out = tool("ref", "--work", work, SCAN, ok=False)
    assert "POOR MATCH" in out and "Nothing was saved" in out


def test_status(work):
    tool("ref", "--work", work, SCAN, "--accept-poor-match")
    out = tool("status", "--work", work)
    assert "reference:" in out and "(POOR MATCH accepted)" in out and "at start" in out


def test_init_refuses_a_file_that_is_not_a_response(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema": "something else"}')
    assert "not a slicebpm_response/1 file" in tool("init", "--work", tmp_path / "w", "--response", bad, "--setpoints",
                                                    *START, ok=False)


def test_response_state_without_spacing_sensitivity(tmp_path):
    r = json.loads(RESPONSE.read_text())
    r["state"]["name"] = "another_state"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(r))
    out = tool("init", "--work", tmp_path / "w", "--response", other, "--setpoints", *START)
    assert "NOTE: no spacing sensitivity for response state another_state" in out


def test_ref_refusals(work, tmp_path):
    assert "the same scan is given twice" in tool("ref", "--work", work, SCAN, SCAN, "--accept-poor-match", ok=False)
    other = tmp_path / "q0d.h5"
    shutil.copy(SCAN, other)
    with h5py.File(other, "r+") as f:
        f.attrs["Q0D_B"] = -110.0
    assert "Q0D differs between the reference scans" in tool("ref", "--work", work, SCAN, other, "--accept-poor-match",
                                                             ok=False)


def test_ref_with_a_given_cut(work):
    out = tool("ref", "--work", work, SCAN, "--accept-poor-match", "--cut-GeV", "9.93")
    assert "drive / witness cut 9.930 GeV (given)" in out


def test_missing_scan_file(work):
    assert "no file" in tool("ref", "--work", work, "nonexistent.h5", ok=False)
