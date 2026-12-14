"""Reading pySliceBPM scans, the scan bookkeeping (each scan once, in time order, after the last move) and the checks
against the reference."""
import shutil
import time

import h5py
import numpy as np
import pytest

from conftest import SCAN, make_state
from slicebpm_runtime.scans import check_against_ref, read_scan, register_scans, scan_time
from slicebpm_runtime.util import Refused


@pytest.fixture
def scan_copy(tmp_path):
    def copy(name="s.h5", edit=None):
        p = tmp_path / name
        shutil.copy(SCAN, p)
        if edit:
            with h5py.File(p, "r+") as f:
                edit(f)
        return p
    return copy


def test_reads_the_12_03_scan():
    sc = read_scan(SCAN)
    assert sc["meta"]["n_shots"] == 92 and sc["meta"]["n_valid"] == len(sc["E"]) >= 40
    assert 9.8 < sc["E"].min() < sc["E"].max() < 10.2
    assert sc["meta"]["Q0D_B"] == pytest.approx(-115.824, abs=1e-3)
    assert sc["meta"]["transmission"] == pytest.approx(1.105, abs=0.01)     # TMIT 3218 / 2445, flat in energy
    assert sc["meta"]["lost_frac"] == 0.0
    assert sc["M"].shape == (4, 4) and sc["z_target"] == pytest.approx(1993.91)
    raw = h5py.File(SCAN, "r")["raw/bpm/X_3156"][()]
    assert np.isin(sc["x1"] / 1e3, raw).all()                               # mm -> um, valid shots only


@pytest.mark.parametrize("edit, msg", [
    (lambda f: f.attrs.__setitem__("schema_version", 1), "schema_version"),
    (lambda f: f.attrs.__delitem__("Q0D_B"), "no Q0D_B"),
    (lambda f: f["raw/bpm/TMIT_3218"].__setitem__(slice(None), np.nan), "no finite shot"),
    (lambda f: f["raw/bpm/TMIT_2445"].__setitem__(slice(None), np.nan), "do not line up"),
    (lambda f: f["raw/bpm/TMIT_3218"].__setitem__(slice(0, 80), 0.0), "valid shots"),
])
def test_refuses_bad_scans(scan_copy, edit, msg):
    with pytest.raises(Refused, match=msg):
        read_scan(scan_copy(edit=edit))


def test_lost_shots_are_dropped_and_counted(scan_copy):
    def lose(f):
        t = f["raw/bpm/TMIT_3218"][()]
        t[:10] *= 0.3
        f["raw/bpm/TMIT_3218"][...] = t
    sc = read_scan(scan_copy(edit=lose))
    assert sc["meta"]["lost_frac"] > 0 and sc["meta"]["n_valid"] < read_scan(SCAN)["meta"]["n_valid"]


def drop_analyzed_rows(f, rows):
    """As pySliceBPM's filters do: those shots left out of analyzed/, raw/ untouched."""
    for k in list(f["analyzed"].keys()):
        v = np.delete(f["analyzed"][k][()], rows)
        del f["analyzed"][k]
        f["analyzed"][k] = v


def test_shots_dropped_by_pysliceBPM_are_lined_up(scan_copy):
    """pySliceBPM keeps only its valid shots under analyzed/ (here 3, one with no BPM 3156 reading) and every shot
    under raw/: the rest must be read exactly as before, shot for shot."""
    full = read_scan(SCAN)
    with h5py.File(SCAN, "r") as f:
        gone = f["analyzed/energy"][()][[3, 40, 77]]

    def edit(f):
        drop_analyzed_rows(f, [3, 40, 77])
        x = f["raw/bpm/X_3156"][()]
        x[40] = np.nan
        f["raw/bpm/X_3156"][...] = x
    sc = read_scan(scan_copy(edit=edit))
    keep = ~np.isin(full["E"], gone)
    assert sc["meta"]["n_dropped_by_pySliceBPM"] == 3 and len(sc["E"]) == keep.sum()
    for k in ("E", "q", "jaw", "x1", "y1", "x2", "y2"):
        assert np.array_equal(sc[k], full[k][keep]), k


def test_a_kept_shot_without_energy_lines_up(scan_copy):
    """The GUI's pySliceBPM (12-04 18:44 scan) keeps a shot with no BPM 2445 x: its energy is NaN under analyzed/ and
    raw/. The scan reads, without that shot; shots 3 and 77, dropped by pySliceBPM, still line up after it."""
    full = read_scan(SCAN)

    def edit(f):
        x = f["raw/bpm/X_2445"][()]
        x[40] = np.nan
        f["raw/bpm/X_2445"][...] = x
        e = f["analyzed/energy"][()]
        e[40] = np.nan
        f["analyzed/energy"][...] = e
        drop_analyzed_rows(f, [3, 77])
    sc = read_scan(scan_copy(edit=edit))
    keep = ~np.isin(np.arange(len(full["E"])), [3, 40, 77])
    assert sc["meta"]["n_dropped_by_pySliceBPM"] == 2 and np.array_equal(sc["E"], full["E"][keep])


def test_analyzed_rows_that_match_no_raw_shot_refused(scan_copy):
    def edit(f):
        e = f["analyzed/energy"][()]
        e[10] += 1e-6
        f["analyzed/energy"][...] = e
    with pytest.raises(Refused, match="do not line up"):
        read_scan(scan_copy(edit=edit))


def test_raw_arrays_cut_to_the_shortest(scan_copy):
    def edit(f):
        v = f["raw/bpm/X_3218"][()]
        del f["raw/bpm/X_3218"]
        f["raw/bpm/X_3218"] = np.append(v, [0.1, 0.2])
    assert np.array_equal(read_scan(scan_copy(edit=edit))["x2"], read_scan(SCAN)["x2"])


def test_z_target_given_by_name(scan_copy):
    """pySliceBPM's scan.ipynb sets z_target='IPWS1' and stores the number as z_target_m."""
    def edit(f):
        f["config"].attrs["z_target"] = "IPWS1"
        f["config"].attrs["z_target_m"] = 1993.91
    assert read_scan(scan_copy(edit=edit))["z_target"] == pytest.approx(1993.91)


def test_scan_without_transport_matrix_reads(scan_copy):
    sc = read_scan(scan_copy(edit=lambda f: f.__delitem__("transport_matrix")))
    assert sc["M"] is None


def test_scan_with_a_named_z_target_reads(scan_copy):
    sc = read_scan(scan_copy(edit=lambda f: f["config"].attrs.__setitem__("z_target", "IPWS1")))
    assert np.isnan(sc["z_target"]) and sc["M"] is not None


def scans_at(scan_copy, *starts):
    out = []
    for i, t in enumerate(starts):
        out.append(read_scan(scan_copy(f"s{i}.h5", edit=lambda f, t=t: f["raw"].attrs.__setitem__("t_start", t))))
    return out


@pytest.mark.parametrize("role", ["step", "pair S2EL_x"])
def test_each_scan_used_once(scan_copy, role):
    st = make_state()
    a, = scans_at(scan_copy, time.time())
    register_scans(st, [a], "step")
    with pytest.raises(Refused, match="already used"):
        register_scans(st, [a], role)


def test_reference_may_be_reused_as_reference(scan_copy):
    st = make_state()
    a, = scans_at(scan_copy, time.time())
    register_scans(st, [a], "ref")
    register_scans(st, [a], "ref")
    with pytest.raises(Refused, match="already used"):
        register_scans(st, [a], "step")


@pytest.mark.parametrize("role", ["step", "pair S2EL_x"])
def test_scan_started_before_the_last_move_is_refused(scan_copy, role):
    now = time.time()
    st = make_state(moved_at=now)
    old, = scans_at(scan_copy, now - 5)
    with pytest.raises(Refused, match="before the last applied"):
        register_scans(st, [old], role)


def test_step_scan_must_be_newer_than_the_last_used(scan_copy):
    now = time.time()
    st = make_state()
    newer, older = scans_at(scan_copy, now, now - 30)
    register_scans(st, [newer], "step")
    with pytest.raises(Refused, match="not after the last scan used"):
        register_scans(st, [older], "step")


def test_pair_scans_in_time_order(scan_copy):
    now = time.time()
    st = make_state()
    s = scans_at(scan_copy, now, now + 20, now + 10, now + 30)
    with pytest.raises(Refused, match="not newer than the scan before it"):
        register_scans(st, s, "pair S2EL_x")
    assert st["scans_used"] == []                      # nothing registered on a refusal


def test_scan_time_falls_back_to_timestamp():
    st = make_state()
    assert scan_time({"t_start": np.nan, "timestamp": "2026-12-03T10:57:53.4", "file": "x"}, st) > 1.7e9
    with pytest.raises(Refused, match="no t_start"):
        scan_time({"t_start": np.nan, "timestamp": "garbage", "file": "x"}, st)
    assert scan_time({"t_start": np.nan, "timestamp": "garbage", "file": "x"}, make_state(no_time_check=True)) is None


def ref_of(sc, **kw):
    ref = {"Q0D_B": sc["meta"]["Q0D_B"], "bc20_efb": sc["meta"]["bc20_efb"], "gap_mm": float(np.median(sc["gap"])),
           "transmission": sc["meta"]["transmission"]}
    ref.update(kw)
    return ref


def test_check_against_ref(capsys):
    sc = read_scan(SCAN)
    check_against_ref({"ref": ref_of(sc)}, sc)
    assert "WARNING" not in capsys.readouterr().out
    check_against_ref({"ref": ref_of(sc, transmission=sc["meta"]["transmission"] / 0.9)}, sc)
    assert "below the reference: beam loss?" in capsys.readouterr().out
    for kw, msg in ((dict(Q0D_B=-110.0), "Q0D"), (dict(bc20_efb="1"), "energy feedback"), (dict(gap_mm=1.0), "jaw gap")):
        with pytest.raises(Refused, match=msg):
            check_against_ref({"ref": ref_of(sc, **kw)}, sc)


def test_jaw_gap_setting_checked_not_the_measured_gap(scan_copy, capsys):
    """12-04: the measured gap wandered 0.15-0.27 mm from scan to scan at one 0.3 mm setting. Same setting with the
    measured gap 0.08 mm wider: noted, not refused; another setting: refused. A reference made before the setting was
    kept reads it from its first scan's file."""
    sc = read_scan(SCAN)
    assert sc["meta"]["gap_set_mm"] == pytest.approx(0.3)
    wide = dict(sc, gap=sc["gap"] + 0.08)
    check_against_ref({"ref": ref_of(sc, gap_set_mm=0.3)}, wide)
    assert "wanders during the sweep; not refused" in capsys.readouterr().out
    with pytest.raises(Refused, match="jaw gap set to 0.300 mm, the reference's 0.250"):
        check_against_ref({"ref": ref_of(sc, gap_set_mm=0.25)}, sc)
    old_ref = ref_of(sc, files=[{"file": str(SCAN)}])                 # no gap_set_mm: read from its file
    check_against_ref({"ref": old_ref}, wide)
    assert "not refused" in capsys.readouterr().out

    def edit(f):
        f["machine_state"].attrs["right_jaw_set"] = 0.85
    with pytest.raises(Refused, match="jaw gap set to 0.250 mm, the reference's 0.300"):
        check_against_ref({"ref": old_ref}, read_scan(scan_copy(edit=edit)))
