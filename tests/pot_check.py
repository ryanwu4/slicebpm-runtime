"""Check of the mover-pot checks (12-04) with a fake pyepics: caget reads PV values from a JSON file.
Needs a finished sim_machine.py folder (its work folder and scans are copied, not changed).

  python tests/pot_check.py tests/out/runtime_test/seed0 [--python PY] [--tmp DIR]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from slicebpm_runtime.config import AXES  # noqa: E402
from slicebpm_runtime.pvs import GUI_PV, POT_PV  # noqa: E402

FAKE = '''import json, os
def caget(pv, timeout=None):
    return json.load(open(os.environ["FAKE_PV_FILE"])).get(pv)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--tmp", default=None, help="folder for the test's scratch copy (default: the system's)")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="pot_test_", dir=a.tmp))
    (tmp / "fake").mkdir()
    (tmp / "fake" / "epics.py").write_text(FAKE)
    pvf = tmp / "pvs.json"
    env = {**os.environ, "PYTHONPATH": f"{tmp / 'fake'}:{REPO}", "FAKE_PV_FILE": str(pvf)}
    work = tmp / "work"
    shutil.copytree(Path(a.folder) / "work", work)
    st = json.loads((work / "state.json").read_text())
    if st["pending"] is not None and not st["pending"].get("applied"):
        st["pending"] = None
        (work / "state.json").write_text(json.dumps(st))
    sp = dict(st["setpoints"])
    scans = sorted(Path(a.folder).glob("scan_*.h5"))

    off = {}                                         # pot offsets the fake pots carry (a slipped pot)

    def pvs(gui, pots):
        pvf.write_text(json.dumps({**{GUI_PV[x]: gui[x] for x in AXES},
                                   **{POT_PV[x]: pots[x] + off.get(x, 0.0) for x in AXES}}))

    def tool(*args, ok=True, want=None):
        r = subprocess.run([a.python, "-m", "slicebpm_runtime", *map(str, args)], capture_output=True, text=True, env=env)
        out = r.stdout + r.stderr
        good = (r.returncode == 0) == ok and (want is None or want in out)
        print(f"{'PASS' if good else 'FAIL'}: {' '.join(map(str, args[:3]))} -> exit {r.returncode}"
              + (f" (expected {want!r})" if want else ""))
        if not good:
            print(out)
            sys.exit(1)
        return out

    def fresh_scan(i):
        """A copy of a used scan with a new start time and a different sha (the tool reads it as a new scan)."""
        p = tmp / f"new_{i}.h5"
        shutil.copy(scans[-1], p)
        with h5py.File(p, "r+") as f:
            f["raw"].attrs["t_start"] = time.time()
            f.attrs["pot_test"] = i
        return p

    # 0. a work folder made with init --setpoints has no pot offsets: a pot 0.2 mm off is warned about, not refused
    pvs(sp, {x: sp[x] + (0.2 if x == "S2ER_x" else 0.01) for x in AXES})
    s0 = fresh_scan(0)
    tool("step", "--work", work, s0, "--objective", "overlap", "--check-pvs", want="no pot offset was read at init")
    tool("applied", "--work", work, "--discard")
    # as if init had read the pots (offsets 0 except a slipped S1EL_x pot, -0.12 mm)
    st = json.loads((work / "state.json").read_text())
    st["pot_offset_start"] = {x: (-0.12 if x == "S1EL_x" else 0.0) for x in AXES}
    (work / "state.json").write_text(json.dumps(st))
    sp = dict(st["setpoints"])
    off["S1EL_x"] = -0.12
    # 1. sync with pots at the setpoints (10 um off, S1EL_x at its offset): no warning
    time.sleep(1.1)
    pvs(sp, {x: sp[x] + 0.01 for x in AXES})
    out = tool("sync", "--work", work, "--read-pvs")
    assert "not at the setpoint" not in out, out
    time.sleep(1.1)
    # 2. step --check-pvs with S2ER_x's pot 0.2 mm short: refused before the scan is read
    s1 = fresh_scan(1)
    pvs(sp, {x: sp[x] + (0.2 if x == "S2ER_x" else 0.01) for x in AXES})
    tool("step", "--work", work, s1, "--objective", "overlap", "--check-pvs", ok=False, want="pots of S2ER_x")
    # 2b. a GUI setpoint that differs from the tool's record (moved by hand, not synced): refused
    pvs({x: sp[x] + (0.05 if x == "S2EL_y" else 0.0) for x in AXES}, {x: sp[x] + 0.01 for x in AXES})
    tool("step", "--work", work, s1, "--objective", "overlap", "--check-pvs", ok=False, want="GUI setpoints differ")
    # 3. the mover arrives: the same scan is accepted (it was not used by the refusals)
    pvs(sp, {x: sp[x] + 0.01 for x in AXES})
    out = tool("step", "--work", work, s1, "--objective", "overlap", "--check-pvs", want="MOVE TABLE")
    st = json.loads((work / "state.json").read_text())
    prop = {x: sp[x] + st["pending"]["proposed_um"][x] * 1e-3 for x in AXES}
    moved = [x for x in AXES if st["pending"]["proposed_um"][x] != 0]
    # 4. applied --read-pvs right after typing, one mover still 0.2 mm short: recorded, with a warning
    pvs(prop, {x: prop[x] - (0.2 if x == moved[0] else 0.0) for x in AXES})       # 0.2 mm short of the new setpoint
    tool("applied", "--work", work, "--read-pvs", want=f"WARNING: {moved[0]} not at the setpoint yet")
    # 5. a new block whose S1EL_x pot reads 0.15 mm low at init (a slipped pot): noted, kept as its offset
    w2 = tmp / "work2"
    resp = json.loads((work / "state.json").read_text())["response"]["file"]
    off.clear()
    pvs(sp, {x: sp[x] - (0.15 if x == "S1EL_x" else 0.0) for x in AXES})
    tool("init", "--work", w2, "--response", resp, "--read-pvs", want="pot - setpoint > 100 um at init: S1EL_x")
    out = tool("sync", "--work", w2, "--read-pvs")
    assert "not at the setpoint" not in out, out
    print(f"all pot checks passed ({tmp})")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
