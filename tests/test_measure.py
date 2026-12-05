"""The measured quantities on the 12-03 10:57 scan: cut, slices, noise, and the IP offsets against pySliceBPM's own
analysis."""
import h5py
import numpy as np
import pytest

from conftest import SCAN
from slicebpm_runtime.measure import (auto_cut, groups, ip_offsets, ip_per_shot, ip_text, measured_quantities,
                                      trend_fit)
from slicebpm_runtime.scans import read_scan
from slicebpm_runtime.util import Refused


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
    with pytest.raises(Refused, match="no clear witness peak"):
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
    with pytest.raises(Refused, match="shots"):
        measured_quantities(narrow, sc, "test")


def test_ip_per_shot_equals_pysliceBPM_analysis(sc):
    """pySliceBPM writes x, xp, y, yp at z_target for every shot; ours, from the same BPMs and matrix, must agree."""
    per = ip_per_shot(sc)
    with h5py.File(SCAN, "r") as f:
        an = {k: f[f"analyzed/{k}"][()] for k in ("x", "xp", "y", "yp")}
        raw_x1 = f["raw/bpm/X_3156"][()] * 1e3
    idx = np.array([np.nonzero(np.isclose(raw_x1, v))[0][0] for v in sc["x1"]])
    for mine, theirs in (("dx", "x"), ("dxp", "xp"), ("dy", "y"), ("dyp", "yp")):
        assert per[mine] == pytest.approx(an[theirs][idx], rel=1e-9, abs=1e-6)


def test_ip_offsets_witness_minus_drive(sc, ref):
    ip = ip_offsets(ref, sc)
    assert ip["z_m"] == pytest.approx(1993.91) and ip["witness_GeV"][1] == ip["drive_GeV"][0] == ref["cut_GeV"]
    per = ip_per_shot(sc)
    E, q = sc["E"], sc["q"]
    ed = ref["slice_edges_GeV"]
    inr = (E >= ed[0]) & (E < ed[-1])
    w, d = inr & (E < ref["cut_GeV"]), inr & (E >= ref["cut_GeV"])
    for k in per:
        expect = np.average(per[k][w], weights=q[w]) - np.average(per[k][d], weights=q[d])
        assert ip["offsets"][k][0] == pytest.approx(expect) and 0 < ip["offsets"][k][1] < 50
    assert ip["offsets"]["dx"][0] == pytest.approx(-93, abs=10) and ip["offsets"]["dxp"][0] == pytest.approx(179, abs=10)
    text = ip_text(ip)
    assert "at z 1993.91 m" in text and "beyond 20 um / urad: dx dxp" in text
    assert f"witness {ref['slice_edges_GeV'][0]:.3f}-{ref['cut_GeV']:.3f} GeV" in text


def test_ip_offsets_depend_on_the_drive_window(sc, ref):
    """The drive is chirped (x' falls ~170 urad per 100 MeV): a narrower drive window gives a different dx'."""
    narrow = dict(ref, slice_edges_GeV=[*ref["slice_edges_GeV"][:-1], ref["cut_GeV"] + 0.07])
    assert ip_offsets(narrow, sc)["offsets"]["dxp"][0] < ip_offsets(ref, sc)["offsets"]["dxp"][0] - 50


def test_ip_offsets_without_matrix(sc, ref):
    assert ip_offsets(ref, dict(sc, M=None)) is None
    assert "no transport matrix" in ip_text(None)
