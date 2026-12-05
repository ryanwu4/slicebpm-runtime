"""The Channel Access reads (setpoints, pots) and the pot check, against a fake pyepics."""
import pytest

from conftest import make_state
from slicebpm_runtime.config import AXES
from slicebpm_runtime.machine import pot_report, read_pots, read_pvs
from slicebpm_runtime.pvs import GUI_PV, POT_PV
from slicebpm_runtime.util import Refused


def test_pot_pvs_are_setpoint_plus_two():
    assert POT_PV["S1EL_x"] == "SIOC:SYS1:ML00:AO553" and POT_PV["S2ER_y"] == "SIOC:SYS1:ML00:AO523"
    assert all(int(POT_PV[a][-3:]) == int(GUI_PV[a][-3:]) + 2 for a in AXES)


def test_read_pvs(fake_epics):
    fake_epics.update({GUI_PV[a]: 0.1 * i for i, a in enumerate(AXES)})
    sp = read_pvs()
    assert sp == pytest.approx({a: 0.1 * i for i, a in enumerate(AXES)})
    assert fake_epics["_calls"] == [GUI_PV[a] for a in AXES]


def test_read_pvs_refuses_a_missing_answer(fake_epics):
    fake_epics.update({GUI_PV[a]: 0.0 for a in AXES[:-1]})
    with pytest.raises(Refused, match="no answer"):
        read_pvs()


def test_read_pots_tolerates_a_missing_pot(fake_epics):
    fake_epics.update({POT_PV[a]: 0.5 for a in AXES[1:]})
    pots = read_pots()
    assert pots[AXES[0]] is None and pots[AXES[1]] == 0.5


def test_pot_report_subtracts_the_offset_at_init(capsys):
    st = make_state(pot_offset_start={a: (-0.105 if a == "S1EL_x" else 0.0) for a in AXES})
    sp = {a: 0.3 for a in AXES}
    pots = {a: 0.3 + (-0.105 if a == "S1EL_x" else 0.01) for a in AXES}
    pots["S2ER_x"] = 0.3 + 0.2                          # not there yet
    pots["S1ER_y"] = None                               # no answer
    bad, unsure = pot_report(st, sp, pots, tol=0.1)
    out = capsys.readouterr().out
    assert bad == ["S2ER_x"] and unsure == [] and "no answer" in out and "<- not there" in out


def test_pot_report_without_init_offsets_does_not_judge(capsys):
    st = make_state(pot_offset_start={a: None for a in AXES})
    sp = {a: 0.0 for a in AXES}
    pots = {a: (0.15 if a == "S1EL_y" else 0.0) for a in AXES}
    bad, unsure = pot_report(st, sp, pots, tol=0.1)
    assert bad == [] and unsure == ["S1EL_y"]
