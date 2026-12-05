"""Finding the newest pySliceBPM files (the notebook's latest_scan / latest_scans), and check_env."""
from datetime import datetime

import pytest

from slicebpm_runtime import block
from slicebpm_runtime.scans import newest_scans
from slicebpm_runtime.util import Refused

NOW = datetime(2026, 12, 5, 0, 10, 0)


@pytest.fixture
def root(tmp_path):
    """pySliceBPM's folders on either side of midnight, with three scans and two files that are not scans."""
    for day, names in (("2026/2026-12/2026-12-04", ["pySliceBPM_00007_cont_2026-12-04-235530.h5",
                                                    "pySliceBPM_00006_cont_2026-12-04-235010.h5", "notes.txt"]),
                       ("2026/2026-12/2026-12-05", ["pySliceBPM_00008_cont_2026-12-05-000520.h5",
                                                    "pySliceBPM_00009_step_2026-12-05-000700.h5",
                                                    "SextCal_movers_2026-12-05-000710_fit.json",
                                                    "pySliceBPM_summary.h5"])):
        (tmp_path / day).mkdir(parents=True)
        for n in names:
            (tmp_path / day / n).write_text("")
    return tmp_path


def test_newest_in_the_order_taken_across_midnight(root, capsys):
    got = newest_scans(2, root, now=NOW)
    assert [p.name for p in got] == ["pySliceBPM_00007_cont_2026-12-04-235530.h5",
                                     "pySliceBPM_00008_cont_2026-12-05-000520.h5"]
    out = capsys.readouterr().out
    assert "00007" in out and "(saved 14.5 min ago)" in out and "(saved 4.7 min ago)" in out


def test_same_second_names_in_order(root):
    """pySliceBPM adds -microseconds when two scans would share a name: both found, in the order saved."""
    day = root / "2026/2026-12/2026-12-05"
    for us in ("000002", "500000"):
        (day / f"pySliceBPM_0001{us[0]}_cont_2026-12-05-000900-{us}.h5").write_text("")
    assert [p.name[-13:-3] for p in newest_scans(2, root, now=NOW)] == ["900-000002", "900-500000"]


def test_too_few_scans_refused(root):
    with pytest.raises(Refused, match="3 pySliceBPM file"):
        newest_scans(4, root, now=NOW)


def test_latest_scan_is_one_path_and_latest_scans_a_list(tmp_path):
    today = tmp_path / f"{datetime.now():%Y/%Y-%m/%Y-%m-%d}"
    today.mkdir(parents=True)
    for hms in ("000001", "000002"):
        (today / f"pySliceBPM_00001_cont_{datetime.now():%Y-%m-%d}-{hms}.h5").write_text("")
    assert block.latest_scan(tmp_path).name.endswith("000002.h5")
    assert [p.name[-9:] for p in block.latest_scans(2, tmp_path)] == ["000001.h5", "000002.h5"]


def test_check_env(capsys):
    info = block.check_env()
    assert len(info["code_sha256"]) == 64 and info["h5py"] and info["matplotlib"]
    assert info["response_files"]["slicebpm_response_D1203_E_B10_2_v1.json"] == "5aa1d6ac"
    assert "scan_folder_today" in capsys.readouterr().out
