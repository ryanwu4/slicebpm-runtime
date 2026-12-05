"""The model side: lining the response bins up with a scan, the model quantities, GUI columns and spacing per GUI um."""
import numpy as np
import pytest

from conftest import SCAN, make_state
from slicebpm_runtime.config import AXES, SPACING_SENS
from slicebpm_runtime.measure import auto_cut, windows
from slicebpm_runtime.model import (align_energy, gui_jacobian, model_bins, model_quantities, overlap_matrix,
                                    spacing_gui)
from slicebpm_runtime.scans import read_scan
from slicebpm_runtime.util import Refused


def test_overlap_matrix_fractions():
    lo, hi = np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0])
    A = overlap_matrix(np.array([1.5, 0.5]), np.array([1.0, 0.5]), lo, hi)
    assert A == pytest.approx(np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.0]]))


@pytest.fixture(scope="module")
def synthetic(response, grid0):
    """The 12-03 scan's energies and jaw windows, with the charge per shot the model predicts 30 MeV higher."""
    sc = read_scan(SCAN)
    ref = {"window_fixed_GeV": None, "jaw_GeV_per_mm": float(np.polyfit(sc["jaw"], sc["E"], 1)[0])}
    W = windows(ref, sc)
    lo, hi, qd, qw = model_bins(grid0, response["E_ref_GeV"], 0.030)
    sc = dict(sc, q=overlap_matrix(sc["E"], W, lo, hi) @ (qd + qw))
    return sc, W


def test_align_energy_finds_the_shift(response, grid0, synthetic):
    sc, W = synthetic
    cut, _ = auto_cut(sc)
    score, r, dw, share, shift = align_energy(grid0, response["E_ref_GeV"], sc, W, cut)
    assert shift == pytest.approx(0.030, abs=0.004) and r > 0.95 and share > 0.8


def test_align_energy_pinned_shift(response, grid0, synthetic):
    sc, W = synthetic
    cut, _ = auto_cut(sc)
    assert align_energy(grid0, response["E_ref_GeV"], sc, W, cut, fixed_shift=0.01)[4] == 0.01


def test_model_quantities_shapes(response, grid0, synthetic):
    sc, W = synthetic
    cut, _ = auto_cut(sc)
    ref = {"E_ref_GeV": response["E_ref_GeV"], "shift_GeV": 0.030, "window_fixed_GeV": None,
           "jaw_GeV_per_mm": float(np.polyfit(sc["jaw"], sc["E"], 1)[0]), "cut_GeV": cut,
           "slice_edges_GeV": list(np.quantile(sc["E"], np.linspace(0.02, 0.98, 6)))}
    vals, jac = model_quantities(grid0, ref, sc)
    assert set(vals) == set(jac) and all(len(j) == len(AXES) for j in jac.values())
    assert {"x1_align", "y1_align", "x2_align", "y2_align"} <= set(vals)


def test_model_range_mismatch_refused(response, grid0, synthetic):
    sc, W = synthetic
    ref = {"E_ref_GeV": response["E_ref_GeV"], "shift_GeV": 0.5, "window_fixed_GeV": None,
           "jaw_GeV_per_mm": 0.08, "cut_GeV": 9.93, "slice_edges_GeV": [9.8, 9.9, 10.1]}
    with pytest.raises(Refused, match="energy ranges"):
        model_quantities(grid0, ref, sc)


def test_gui_jacobian_unpaired_axes_are_nan():
    st = make_state()
    st["axes"]["S2EL_x"].update(column={"a": 1.0, "b": 2.0}, source="model x +1.00 (pair)")
    J, src = gui_jacobian(st, ["a", "b"])
    j = AXES.index("S2EL_x")
    assert J[:, j] == pytest.approx([1.0, 2.0]) and np.isnan(np.delete(J, j, axis=1)).all()
    assert src["S1EL_x"] == "unusable: no pair yet"


def test_spacing_per_gui_um_follows_the_pairs_c():
    st = make_state()
    st["axes"]["S2ER_x"]["c"] = -0.8
    sp = spacing_gui(st)
    j = AXES.index("S2ER_x")
    assert sp["spacing_um_per_mm"][j] == pytest.approx(-0.8 * SPACING_SENS["D1203_E_B10_2"]["spacing_um_per_mm"]["S2ER_x"] / 1e3)
    assert np.isnan(np.delete(sp["spacing_um_per_mm"], j)).all()
    assert spacing_gui(make_state(response={"state": "another"})) is None
