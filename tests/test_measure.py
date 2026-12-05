"""The measured quantities on the 12-03 10:57 scan: cut, slices, noise."""
import numpy as np
import pytest

from conftest import SCAN
from slicebpm_runtime.measure import auto_cut, groups, measured_quantities, trend_fit
from slicebpm_runtime.scans import read_scan


@pytest.fixture(scope="module")
def sc():
    return read_scan(SCAN)


@pytest.fixture(scope="module")
def ref(sc):
    cut, _ = auto_cut(sc)
    edges = list(np.quantile(sc["E"], np.linspace(0.02, 0.98, 6)))
    return {"cut_GeV": cut, "slice_edges_GeV": edges, "trend": trend_fit(sc, cut), "E_jitter_GeV": 0.0069}


def test_cut_between_witness_peak_and_drive(sc):
    cut, peak = auto_cut(sc)
    assert cut == pytest.approx(9.929, abs=0.003) and peak > 1.5


def test_unclear_profile_refused(sc):
    flat = dict(sc, q=np.ones_like(sc["q"]))
    with pytest.raises(SystemExit, match="no clear witness peak"):
        auto_cut(flat)


def test_per_shot_noise_about_the_energy_trend(sc, ref):
    noise = {ch: v["shot_um"] for ch, v in ref["trend"].items()}
    assert noise == pytest.approx({"x1": 51, "y1": 40, "x2": 81, "y2": 50}, abs=3)     # the values logged on 12-04


def test_groups_partition_the_slice_range(sc, ref):
    g = dict(groups(ref, sc["E"]))
    slices = sum(v.astype(int) for k, v in g.items() if k.startswith("["))
    assert slices.max() == 1
    assert ((g["_drive"] | g["_witness"]) == (slices == 1)).all() and not (g["_drive"] & g["_witness"]).any()


def test_measured_quantities(sc, ref):
    vals, sig = measured_quantities(ref, sc, "test")
    assert set(vals) == set(sig) and len(vals) == 4 * (len(ref["slice_edges_GeV"]) - 1) + 4
    assert all(s >= 2.0 for s in sig.values())                                  # the noise floor
    g = dict(groups(ref, sc["E"]))
    for ch in ("x1", "y2"):
        d, w = g["_drive"], g["_witness"]
        expect = np.average(sc[ch][d], weights=sc["q"][d]) - np.average(sc[ch][w], weights=sc["q"][w])
        assert vals[f"{ch}_align"] == pytest.approx(expect)                       # drive - witness, charge-weighted
        first = g["[0]"]
        assert vals[f"{ch}[0]"] == pytest.approx(np.average(sc[ch][first], weights=sc["q"][first]))


def test_slice_with_too_few_shots_refused(sc, ref):
    narrow = dict(ref, slice_edges_GeV=[sc["E"].min() - 0.01, sc["E"].min() - 0.005, sc["E"].max()])
    with pytest.raises(SystemExit, match="shots"):
        measured_quantities(narrow, sc, "test")

