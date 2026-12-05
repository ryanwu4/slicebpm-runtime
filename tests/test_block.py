"""The whole block against the simulated machine (tests/sim_machine.py), on four machines: the results must equal
tests/data/expected/ (made with the tool as reviewed on 12-04), every printed move table must match the proposal and
the GUI (checked by the simulation before it types), and the mover-pot checks (tests/pot_check.py) must pass on the
work folder it leaves. Then the refusals the block does not reach, on copies of a finished block. About a minute."""
import json
import shutil
import subprocess
import sys
import time

import h5py
import pytest

from conftest import REPO, RESPONSE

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


@pytest.mark.parametrize("seed", range(4))
def test_pot_checks(runs, seed):
    r = subprocess.run([sys.executable, "tests/pot_check.py", str(runs[0] / f"seed{seed}"), "--tmp", str(runs[0])],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0 and "all pot checks passed" in r.stdout, r.stdout + r.stderr


def block_copy(runs, tmp_path):
    """A copy of seed 0's finished block (pairs on four axes) and a maker of new scans from its last one."""
    src = runs[0] / "seed0"
    work = tmp_path / "work"
    shutil.copytree(src / "work", work)
    st = json.loads((work / "state.json").read_text())
    st["pending"] = None
    (work / "state.json").write_text(json.dumps(st))
    last = sorted(src.glob("scan_*.h5"))[-1]
    count = [0]

    def new_scan(t_start=None):
        count[0] += 1
        p = tmp_path / f"new_{count[0]}.h5"
        shutil.copy(last, p)
        with h5py.File(p, "r+") as f:
            f["raw"].attrs["t_start"] = time.time() + count[0] if t_start is None else t_start
            f.attrs["copy"] = count[0]                   # a different sha256
        return p
    return work, new_scan


def tool(*args, ok=True):
    r = subprocess.run([sys.executable, "-m", "slicebpm_runtime", *map(str, args)], capture_output=True, text=True,
                       cwd=REPO)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


def test_new_reference_rebuilds_the_paired_columns(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    out = tool("ref", "--work", work, new_scan(), new_scan())
    assert "columns rebuilt as c x the new model columns" in out
    st = json.loads((work / "state.json").read_text())
    paired = [x for x, ax in st["axes"].items() if ax["c"] is not None]
    assert len(paired) == 4 and all(st["axes"][x]["source"].startswith("model x") for x in paired)
    assert all(len(st["axes"][x]["column"]) == len(st["ref"]["names"]) for x in paired)


def test_pair_without_a_signal_does_not_count(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    before = json.loads((work / "state.json").read_text())["axes"]["S2ER_x"]["source"]
    time.sleep(1.1)
    out = tool("pair", "--work", work, "S2ER_x", new_scan(), new_scan(), new_scan(), new_scan(), "--h-um", 200)
    assert "this pair does NOT count" in out and f"the axis keeps: {before}" in out


def test_pair_needs_four_different_scans(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    s = new_scan()
    assert "not four different scans" in tool("pair", "--work", work, "S2ER_x", s, s, new_scan(), new_scan(), "--h-um",
                                              200, ok=False)


def test_step_refusals(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    time.sleep(1.1)
    s = new_scan()
    assert "unknown axis S9_x" in tool("step", "--work", work, s, "--objective", "return", "--axes", "S9_x", ok=False)
    assert "no usable axis" in tool("step", "--work", work, s, "--objective", "overlap", "--axes", "S1EL_x", ok=False)
    out = tool("step", "--work", work, s, "--objective", "overlap", "--axes", "S1EL_x", "S2EL_y")
    assert "not used (no pair yet): S1EL_x" in out                 # the refusals did not use the scan


def test_status_shows_an_unmarked_table(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    time.sleep(1.1)
    tool("step", "--work", work, new_scan(), "--objective", "overlap")
    assert "move table NOT marked yet" in tool("status", "--work", work)
    assert "the unmarked move table is replaced" in tool("sync", "--work", work, "--setpoints",
                                                         *[f"{x}={v}" for x, v in
                                                           json.loads((work / "state.json").read_text())["setpoints"].items()])


def state(work):
    return json.loads((work / "state.json").read_text())


def test_applied_refuses_a_typo_of_10_um(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    time.sleep(1.1)
    tool("step", "--work", work, new_scan(), "--objective", "return")
    st = state(work)
    prop = {x: st["setpoints"][x] + st["pending"]["proposed_um"][x] * 1e-3 for x in st["setpoints"]}
    x = next(x for x, v in st["pending"]["proposed_um"].items() if v)
    typed = lambda d: [f"{a}={v + (d if a == x else 0.0):.4f}" for a, v in prop.items()]     # noqa: E731
    assert "differ from the move table by > 5 um" in tool("applied", "--work", work, "--setpoints", *typed(0.010), ok=False)
    tool("applied", "--work", work, "--setpoints", *typed(0.004))
    assert state(work)["pending"]["applied"]


def test_scan_without_the_predicted_change_is_refused(runs, tmp_path):
    """The moves were marked applied, but the next scan shows none of their predicted change (the same beam)."""
    work, new_scan = block_copy(runs, tmp_path)
    time.sleep(1.1)
    tool("step", "--work", work, new_scan(), "--objective", "return")
    st = state(work)
    typed = {x: st["setpoints"][x] + st["pending"]["proposed_um"][x] * 1e-3 for x in st["setpoints"]}
    typed["S2ER_x"] += 0.2                                       # a large move, so the change is well above the noise
    tool("applied", "--work", work, "--setpoints", *[f"{x}={v:.4f}" for x, v in typed.items()], "--confirm")
    same = new_scan()                                            # the same beam as the scan before the moves
    out = tool("step", "--work", work, same, "--objective", "return", ok=False)
    assert "of the change the last moves should make" in out and "Nothing was saved" in out
    assert "seen / predicted change along the prediction 0.00" in out
    tool("step", "--work", work, same, "--objective", "return", "--force-scan")


def test_sync_counts_as_a_move_for_the_scan_times(runs, tmp_path):
    work, new_scan = block_copy(runs, tmp_path)
    before = new_scan(t_start=time.time())
    time.sleep(0.1)
    tool("sync", "--work", work, "--setpoints", *[f"{x}={v}" for x, v in state(work)["setpoints"].items()])
    out = tool("step", "--work", work, before, "--objective", "return", ok=False)
    assert "before the last applied / sync" in out
