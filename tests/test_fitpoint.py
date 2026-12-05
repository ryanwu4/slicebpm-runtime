"""machine: the 12-03 fit point's PVs. The reference file against the PV lists, the comparison rule, the 12-04 02:17
return trial's records (which the re-anchor's records check flagged), the reads, and the command."""
import json
import types

import pytest

from conftest import REPO
from slicebpm_runtime.cmd_machine import cmd_machine
from slicebpm_runtime.config import FIT_POINT_FILE
from slicebpm_runtime.fitpoint import compare, fit_point_text, load_reference
from slicebpm_runtime.machine import read_fit_point
from slicebpm_runtime.pvs import FIT_POINT_BEAM, FIT_POINT_MAGNETS, FIT_POINT_SLOW

REF = REPO / FIT_POINT_FILE
TRIAL = REPO / "tests/data/fit_point_values_1204_0217.json"   # median per PV over the trial's 33 valid step records


@pytest.fixture(scope="module")
def ref():
    return load_reference(REF)


def test_reference_covers_the_pv_lists(ref):
    groups = {"magnets": FIT_POINT_MAGNETS, "slow": FIT_POINT_SLOW, "beam": FIT_POINT_BEAM}
    assert all(pv in groups[p["group"]] and p["tol"] > 0 for pv, p in ref["pvs"].items())
    missing = {pv for g in groups.values() for pv in g} - set(ref["pvs"])
    assert missing == {"LI12:KLYS:71:AMPL", "LI12:KLYS:71:PHAS"}       # station off all of 12-03 (sentinels)


def test_rule():
    r = {"pvs": {"LI20:XCOR:3026:BACT": {"median": 0.0015, "tol": 1e-4},
                 "LI20:LGPS:3011:BACT": {"median": -71.8, "tol": 0.072},
                 "LASR:LT10:930:PWR": {"median": 65.3, "tol": 1.2}}}
    now = {"LI20:XCOR:3026:BACT": -0.092, "LI20:LGPS:3011:BACT": -71.75, "LASR:LT10:930:PWR": None,
           "LI12:KLYS:71:AMPL": 55.0, "LI12:KLYS:71:PHAS": -10000.0}
    flags = {pv: f for pv, _, _, _, f in compare(r, now) if f}
    assert flags == {"LI20:XCOR:3026:BACT": "OFF", "LASR:LT10:930:PWR": "no reading now",
                     "LI12:KLYS:71:AMPL": "no reading on 12-03"}


def test_the_0217_trial_flags_the_ff_correctors(ref):
    """Same flags as xtcav-gpsr-tuning's stageG_d1203_fit_point_pvs.py --window on the trial's records."""
    now = json.loads(TRIAL.read_text())["values"]
    rows = compare(ref, now)
    assert {r[0] for r in rows if r[4]} == {"LI20:XCOR:3026:BACT", "LI20:XCOR:3086:BACT", "LI13:KLYS:41:AMPL",
                                            "WATR:IN10:1:RFG_CHW_TMP"}
    text = fit_point_text(ref, rows)
    assert "4 of 130 PVs flagged" in text and "XC1FF corrector" in text and "  ok  " not in text
    assert text.count("\n") == 1 + 4 and fit_point_text(ref, rows, show_all=True).count("\n") == 1 + 130


def test_reads(fake_epics):
    fake_epics.update({pv: 1.0 for pv in (*FIT_POINT_MAGNETS, *FIT_POINT_SLOW)})
    fake_epics["LI20:XCOR:3026:BACT"] = None                         # no answer
    fake_epics.update({pv: 2.0 for pv in FIT_POINT_BEAM})
    fake_epics["LASR:LT10:930:PWR"] = None
    now = read_fit_point(reads=5, pause_s=0.0)
    assert now["LI20:XCOR:3026:BACT"] is None and now["LASR:LT10:930:PWR"] is None and now["TORO:LI20:2452:TMITBR"] == 2.0
    calls = fake_epics["_calls"]
    assert calls.count("TORO:LI20:2452:TMITBR") == 5 and calls.count("LASR:LT10:930:PWR") == 1   # not read again
    assert calls.count("LI20:LGPS:3011:BACT") == 1


def test_beam_reads_take_the_median(fake_epics, monkeypatch):
    fake_epics.update({pv: 0.0 for pv in (*FIT_POINT_MAGNETS, *FIT_POINT_SLOW, *FIT_POINT_BEAM)})
    seq = iter([1.0, 5.0, 2.0, 100.0, 3.0])
    caget = __import__("epics").caget
    monkeypatch.setattr(__import__("epics"), "caget",
                        lambda pv, timeout=None: next(seq) if pv == "TORO:LI20:3163:TMITBR" else caget(pv, timeout))
    assert read_fit_point(reads=5, pause_s=0.0)["TORO:LI20:3163:TMITBR"] == 3.0


def test_command_prints_and_logs(fake_epics, ref, tmp_path, capsys):
    now = json.loads(TRIAL.read_text())["values"]
    fake_epics.update(now)
    work = tmp_path / "w"
    work.mkdir()
    (work / "state.json").write_text("{}")
    cmd_machine(types.SimpleNamespace(reference=str(REF), reads=2, all=False, work=str(work)))
    out = capsys.readouterr().out
    assert "4 of 130 PVs flagged" in out and "LI20:XCOR:3086:BACT" in out
    entry = json.loads((work / "log.jsonl").read_text())
    assert entry["cmd"] == "machine" and len(entry["flagged"]) == 4 and entry["values"]["LI20:LGPS:3011:BACT"] is not None


def test_not_a_reference(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(SystemExit, match="not a fit_point_pvs/1 file"):
        load_reference(bad)
