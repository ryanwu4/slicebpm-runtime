"""The step: least squares, trust region, mover limits, hold rows and the spacing row."""
import numpy as np
import pytest

from conftest import make_state, solver_args
from slicebpm_runtime.config import AXES
from slicebpm_runtime.solve import solve_step

EL, ER = AXES.index("S2EL_x"), AXES.index("S2ER_x")


def two_axis_J(n=2):
    J = np.full((n, len(AXES)), np.nan)
    J[:, EL], J[:, ER] = 0.0, 0.0
    J[0, EL], J[1, ER] = 1.0, 2.0                    # um per um of GUI move
    return J


def test_solves_the_miss():
    J = two_axis_J()
    du, notes, sv, _ = solve_step(make_state(), solver_args(gain=1.0), J, np.array([-50.0, 40.0]), np.ones(2), [0, 1],
                                  [EL, ER], [])
    assert du == pytest.approx([50.0, -20.0]) and notes == []


def test_gain_scales_the_step():
    J = two_axis_J()
    du, *_ = solve_step(make_state(), solver_args(gain=0.5), J, np.array([-50.0, 40.0]), np.ones(2), [0, 1], [EL, ER], [])
    assert du == pytest.approx([25.0, -10.0])


def test_whole_step_scaled_to_the_trust():
    J = two_axis_J()
    du, *_ = solve_step(make_state(), solver_args(), J, np.array([-1000.0, 200.0]), np.ones(2), [0, 1], [EL, ER], [])
    assert np.abs(du).max() == pytest.approx(200.0) and du[1] / du[0] == pytest.approx(-0.1, abs=0.01)


def test_axis_at_its_excursion_limit_is_held_and_the_rest_resolved():
    st = make_state()
    st["setpoints"]["S2EL_x"] = 0.55                    # 50 um of room left before the 0.6 mm excursion
    J = np.full((1, len(AXES)), np.nan)
    J[0, EL], J[0, ER] = 1.0, 1.0
    du, notes, *_ = solve_step(st, solver_args(), J, np.array([-150.0]), np.ones(1), [0], [EL, ER], [])
    assert du[0] == pytest.approx(50.0) and du[1] == pytest.approx(100.0)
    assert any("S2EL_x held at its limit" in n for n in notes)


def test_absolute_limit():
    st = make_state()
    st["setpoints"]["S2ER_x"] = st["setpoints_start"]["S2ER_x"] = 1.45
    J = two_axis_J()
    du, notes, *_ = solve_step(st, solver_args(), J, np.array([0.0, -200.0]), np.ones(2), [0, 1], [EL, ER], [])
    assert du[1] == pytest.approx(50.0) and notes


def test_hold_rows_keep_other_quantities():
    J = np.full((2, len(AXES)), np.nan)
    J[:, EL], J[:, ER] = [1.0, 1.0], [1.0, -1.0]       # objective row 0; row 1 held
    du, *_ = solve_step(make_state(), solver_args(hold=100.0), J, np.array([-100.0, 0.0]), np.ones(2), [0], [EL, ER], [1])
    assert du[0] == pytest.approx(50.0, abs=1) and du[1] == pytest.approx(50.0, abs=1)   # row 1 change ~ 0


def test_spacing_row_steers_to_the_axis_that_keeps_spacing():
    """Two axes do the same for the objective; only one changes the spacing: the spacing row picks the other."""
    J = np.full((1, len(AXES)), np.nan)
    J[0, EL], J[0, ER] = 1.0, 1.0
    k = np.zeros(len(AXES))
    k[EL] = 0.035                                      # um of spacing per um of S2EL_x
    free, *_ = solve_step(make_state(), solver_args(), J, np.array([-100.0]), np.ones(1), [0], [EL, ER], [])
    held, *_ = solve_step(make_state(), solver_args(), J, np.array([-100.0]), np.ones(1), [0], [EL, ER], [],
                          extra=(k / 0.1, 0.0))
    assert free == pytest.approx([50.0, 50.0]) and held[0] == pytest.approx(0.0, abs=2) and held[1] == pytest.approx(100.0, abs=2)


def test_spacing_row_pulls_back_the_change_since_the_start():
    """With 10 um of spacing already changed by S2EL_x, a step with no other objective takes it back."""
    st = make_state()
    st["setpoints"]["S2EL_x"] = 0.2857                 # 285.7 um x 0.035 = 10 um of spacing
    J = np.full((1, len(AXES)), np.nan)
    J[0, EL] = 0.0
    k = np.zeros(len(AXES))
    k[EL] = 0.035
    du, *_ = solve_step(st, solver_args(), J, np.array([0.0]), np.ones(1), [0], [EL], [], extra=(k / 1.0, 10.0 / 1.0))
    assert du[0] == pytest.approx(-200.0)              # back toward start, at the trust
