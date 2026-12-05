"""End-to-end run of the slicebpm_runtime calls (block.py, as the console notebook makes them) against a made-up machine (12-04, before the slice-BPM block).

The machine: the response file's beam at a different grid point than the tool assumes (L2 +1 deg), its charge profile
reshaped (witness x 1.15, drive tilted +-15 %), its mover columns scaled 0.8-1.25x and mixed 20 % with a neighbour, a
GUI -> model sign per axis unknown to the tool, a 5 % quadratic term, constant BPM offsets, per-shot noise as on 12-03
(x1 60, y1 45, x2 120, y2 50 um), a slow orbit drift, its energy axis +30 MeV from the model's. Each scan: the 12-03
file's jaw edges (gap 0.18-0.31 mm), shot energies jittered 7 MeV rms, a fresh timestamp, the pySliceBPM schema-2
layout. Runs the block's sequence through the tool's calls, in this process: init, 3 reference scans, pairs on 4 axes, return from
a 2-axis detune, overlap in y, overlap in x and y, and every refusal (reused or stale scan, unmarked move table, partial or
mistyped setpoints, missing Q0D, pair files out of order). tests/test_block.py runs it and compares the results with
tests/data/expected/.

  python tests/sim_machine.py response/slicebpm_response_D1203_E_B10_2_v1.json [--seed 0] [--extra-pair S1ER_x]
      [--spacing-tol 1]   -> tests/out/runtime_test/seed0/result.json
(any Python with numpy and h5py runs it, e.g. a 3.6 one to check the package there)
"""
import argparse
import io
import json
import shutil
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from slicebpm_runtime import block  # noqa: E402
from slicebpm_runtime.util import Refused  # noqa: E402
REAL = HERE / "data/pySliceBPM_00002_cont_2026-12-03-105753.h5"     # 12-03 10:57 scan: its jaw edges and shot count
AXES = ["S1EL_x", "S1EL_y", "S2EL_x", "S2EL_y", "S2ER_x", "S2ER_y", "S1ER_x", "S1ER_y"]
NOISE = {"x1": 60.0, "y1": 45.0, "x2": 120.0, "y2": 50.0}
KEY = {"x1": "X_3156", "y1": "Y_3156", "x2": "X_3218", "y2": "Y_3218"}
# the sextupole GUI's setpoint PVs, written out here independently of the package: the printed move table must name them
GUI_PV = {"S1EL_x": "SIOC:SYS1:ML00:AO551", "S1EL_y": "SIOC:SYS1:ML00:AO556", "S2EL_x": "SIOC:SYS1:ML00:AO501",
          "S2EL_y": "SIOC:SYS1:ML00:AO506", "S2ER_x": "SIOC:SYS1:ML00:AO516", "S2ER_y": "SIOC:SYS1:ML00:AO521",
          "S1ER_x": "SIOC:SYS1:ML00:AO566", "S1ER_y": "SIOC:SYS1:ML00:AO571"}


class Machine:
    def __init__(self, resp, seed):
        self.rng = np.random.default_rng(seed)
        g = next(q for q in resp["grid"] if q["dL1_deg"] == 0 and q["dL2_deg"] == 1)
        d = np.asarray(g["delta_edges"])
        e = resp["E_ref_GeV"] * (1 + d) + 0.030
        self.lo, self.hi = e[:-1], e[1:]
        mid = 0.5 * (self.lo + self.hi)
        qd, qw = np.asarray(g["q_drive"]), np.asarray(g["q_witness"])
        self.qb = qd * (1 + 0.15 * np.clip((mid - mid[qd > 0].mean()) / 0.2, -1, 1)) + 1.15 * qw
        self.base = {ch: np.asarray(g[ch]) for ch in NOISE}
        scale = self.rng.uniform(0.8, 1.25, len(AXES))
        self.sign = self.rng.choice([-1, 1], len(AXES))
        self.J = {ch: (np.asarray(g[f"J_{ch}"]) + 0.2 * np.roll(np.asarray(g[f"J_{ch}"]), 1, axis=1)) * scale * self.sign
                  for ch in NOISE}                                         # per um of GUI setpoint
        self.off = {ch: self.rng.normal(0, 200) for ch in NOISE}
        self.drift = {ch: 0.0 for ch in NOISE}
        self.gui0 = dict(zip(AXES, [0.6, -1.0, 0.98, 0.2, 0.64, -0.77, -0.5, -0.5]))
        self.gui = dict(self.gui0)
        with h5py.File(REAL, "r") as real:
            self.E0 = real["analyzed/energy"][()] - 0.03                   # start the scan 30 MeV lower than 12-03's
            self.jl, self.jr = real["analyzed/jaw_left"][()], real["analyzed/jaw_right"][()]
            self.M, self.z_target = real["transport_matrix"][()], real["config"].attrs["z_target"]

    def scan(self, path, q0d=-115.824, with_q0d=True):
        t_start = time.time()
        time.sleep(0.02)
        for ch in NOISE:
            self.drift[ch] += self.rng.normal(0, 5.0)
        du = np.array([(self.gui[a] - self.gui0[a]) * 1e3 for a in AXES])
        E = self.E0 + self.rng.normal(0, 0.007, len(self.E0))
        W = 0.138 * (self.jr - self.jl)                                    # per-shot window
        a = np.maximum(self.lo[None], (E - W / 2)[:, None])
        b = np.minimum(self.hi[None], (E + W / 2)[:, None])
        A = np.clip(b - a, 0, None) / (self.hi - self.lo)[None] * self.qb[None]
        qs = A.sum(1)
        A = A / np.where(qs > 0, qs, 1)[:, None]
        with h5py.File(path, "w") as f:
            f.attrs["schema_version"] = 2
            if with_q0d:
                f.attrs["Q0D_B"] = q0d
            f.attrs["Q0D_source"] = "captured"
            f.attrs["timestamp"] = datetime.now().isoformat()
            ms = f.create_group("machine_state")
            ms.attrs["bc20_efb"] = 0.0
            for x in AXES:                                      # as pySliceBPM records since 12-04, at the sweep's end
                ms.attrs[f"sext_mover:{GUI_PV[x]}"] = self.gui[x]
            for supply, kG in (("2145", 683.77), ("2165", -3715.27), ("2335", -3487.47), ("2365", 984.59)):
                ms.attrs[f"sext_bact:LI20:LGPS:{supply}"] = kG
            tm = qs / qs.max() * 1.2e9 * (1 + 0.03 * self.rng.normal(size=len(qs)))
            f["raw/bpm/TMIT_2445"], f["raw/bpm/TMIT_3156"], f["raw/bpm/TMIT_3218"] = tm, tm * 1.1, tm * 1.05
            for ch, key in KEY.items():
                lin = A @ (self.base[ch] + self.J[ch] @ du)
                quad = 0.05 * (A @ (self.J[ch] @ (du ** 2 / 200.0 * np.sign(du))))       # 5 % at 200 um
                u = lin + quad + self.off[ch] + self.drift[ch] + NOISE[ch] * self.rng.normal(size=len(qs))
                f[f"raw/bpm/{key}"] = u * 1e-3                                           # mm
            f.attrs["E0_GeV"], f.attrs["E_SLOPE_GeV_mm"] = 10.0, 0.0834      # pySliceBPM: E = E0 + E_SLOPE x BPM 2445 x
            f["raw/bpm/X_2445"] = (E - 10.0) / 0.0834
            f["analyzed/energy"] = E                            # every shot kept (pySliceBPM's filters drop none here)
            f["analyzed/charge"] = tm * 1.602e-10
            f["analyzed/jaw_left"], f["analyzed/jaw_right"] = self.jl, self.jr
            f["raw"].attrs["t_start"] = t_start                 # epoch seconds, as pySliceBPM writes it
            f["transport_matrix"] = self.M                      # BPM 3156 -> 3218, and the IP's z, as 12-03's file
            f.create_group("config").attrs["z_target"] = self.z_target
        time.sleep(0.02)


def run(fn, *args, expect_fail=None, **kw):
    """One call of the tool, as the notebook makes it: its printed output, and a refusal's reason. expect_fail: a
    refusal is expected, its reason containing this."""
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            fn(*args, **kw)
    except Refused as exc:
        out = buf.getvalue() + f"REFUSED: {exc}\n"
        if expect_fail is None or expect_fail not in out:
            print(out)
            sys.exit(f"unexpected refusal from {fn.__name__}" if expect_fail is None
                     else f"expected a refusal containing {expect_fail!r} from {fn.__name__}")
        return out
    out = buf.getvalue()
    if expect_fail is not None:
        print(out)
        sys.exit(f"expected a refusal containing {expect_fail!r} from {fn.__name__}")
    return out


def miss(out):
    for line in out.splitlines():
        if line.startswith(("return", "overlap")) and "miss" in line:
            return float(line.split("miss ")[1].split(" um")[0]), float(line.split("quantities (")[1].split(" sigma")[0])
    return None


def printed_table(out):
    """The rows of the printed MOVE TABLE: (axis, GUI PV, now mm, move um, new mm)."""
    lines = out.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("MOVE TABLE"))
    rows = []
    for ln in lines[i + 2:]:                            # after the title and the column names
        f = ln.split()
        if not f or f[0] not in AXES:
            break
        rows.append((f[0], f[1], float(f[2]), float(f[3]), float(f[4])))
    return rows


def type_moves(M, work, out):
    """Type the step's moves into the simulated GUI, after checking the printed table, which is what the operator
    types, row by row against the tool's proposal and the GUI: the axes moved, each one's PV, now / move / new."""
    prop = json.loads((work / "state.json").read_text())["pending"]["proposed_um"]
    rows = printed_table(out)
    if [r[0] for r in rows] != [x for x in AXES if prop[x] != 0]:
        sys.exit(f"printed move table axes {[r[0] for r in rows]} differ from the proposal {prop}")
    for x, pv, now, move, new in rows:
        if (pv != GUI_PV[x] or abs(now - M.gui[x]) > 6e-4 or move != prop[x]
                or abs(new - (M.gui[x] + prop[x] * 1e-3)) > 6e-4):
            sys.exit(f"printed move table row {x} {pv} {now} {move} {new} is wrong: GUI {GUI_PV[x]} at "
                     f"{M.gui[x]:.4f} mm, proposed {prop[x]:+.0f} um")
    for x, v in prop.items():
        M.gui[x] += v * 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("response")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-pair", nargs="*", default=[], help="axes paired besides the four (e.g. S1ER_x)")
    ap.add_argument("--spacing-tol", type=float, default=None, help="the x + y overlap's --spacing-tol-um")
    ap.add_argument("--dir", default=str(HERE / "out/runtime_test"))
    a = ap.parse_args()
    resp = json.loads(Path(a.response).read_text())
    M = Machine(resp, a.seed)
    d = Path(a.dir) / f"seed{a.seed}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    work, k = d / "work", [0]

    def scan(**kw):
        k[0] += 1
        p = d / f"scan_{k[0]:03d}.h5"
        M.scan(p, **kw)
        return p

    res = {"seed": a.seed, "true_sign": dict(zip(AXES, M.sign.tolist())), "refusals": []}
    print(run(block.init, work, a.response, setpoints=dict(M.gui)))
    out = run(block.ref, work, [scan(), scan(), scan()])
    print(out)
    res["ref"] = [ln.strip() for ln in out.splitlines() if "lined up" in ln or "cut " in ln]
    run(block.step, work, scan(), "return", expect_fail="no usable axis")
    run(block.step, work, scan(with_q0d=False), "return", expect_fail="no Q0D_B")
    run(block.step, work, scan(q0d=-110.0), "return", expect_fail="differs from the reference")
    res["refusals"] += ["no usable axis", "missing Q0D", "Q0D changed"]
    pairs = ["S2ER_x", "S2EL_y", "S2EL_x", "S2ER_y"] + list(a.extra_pair)   # S1EL_y ~ -S2EL_y, S1ER_x ~ -S2ER_x at B10
    res["pairs"] = {}
    for x in pairs:
        files = []
        for h in (0.0, +0.2, 0.0, -0.2):
            M.gui[x] = M.gui0[x] + h
            files.append(scan())
        M.gui[x] = M.gui0[x]
        if x == pairs[0]:                                   # files out of time order
            run(block.pair, work, x, [files[0], files[3], files[2], files[1]], 200,
                expect_fail="not newer")
            res["refusals"].append("pair files out of order")
        out = run(block.pair, work, x, files, 200)
        print(out)
        st = json.loads((work / "state.json").read_text())["axes"][x]
        res["pairs"][x] = {"sign": st["sign"], "true": int(M.sign[AXES.index(x)]), "source": st["source"]}
    # return test
    M.gui["S2EL_x"] += 0.30
    M.gui["S2ER_x"] -= 0.25                                # detune paired axes, as the block will
    run(block.sync, work, setpoints=dict(M.gui))   # the detune typed by hand
    res["return"] = []
    for it in range(5):
        s_now = scan()
        out = run(block.step, work, s_now, "return", axes=[*pairs, "S2EL_x"])   # dup axis
        print(out)
        res["return"].append(miss(out))
        if it == 4:
            run(block.applied, work, discard=True)
            break
        if it == 0:
            run(block.step, work, scan(), "return", expect_fail="not marked")
            run(block.pair, work, "S2ER_y", [scan(), scan(), scan(), scan()], 200, expect_fail="not marked")
            st = json.loads((work / "state.json").read_text())
            moved = [x for x, v in st["pending"]["proposed_um"].items() if v]
            if len(moved) >= 2:
                run(block.applied, work, setpoints={moved[0]: 0.0}, expect_fail="must list")
            prop = {x: st["setpoints"][x] + st["pending"]["proposed_um"][x] * 1e-3 for x in moved}
            run(block.applied, work, setpoints={x: float(f"{v / 10:.4f}") for x, v in prop.items()},
                expect_fail="differ from the move table")
            res["refusals"] += ["step with a move table unmarked", "pair with a move table unmarked",
                                "applied with a missing axis", "applied with a typo"]
        stale = scan() if it == 1 else None
        if it == 2:
            # applied run, but the moves never reached the machine: the next scan shows none of the predicted change
            st = json.loads((work / "state.json").read_text())
            pend = dict(st["pending"]["proposed_um"])
            run(block.applied, work)
            try:
                with redirect_stdout(io.StringIO()) as buf:
                    block.step(work, scan(), "return")
                res["moves_not_typed"] = "accepted (" + next((ln for ln in buf.getvalue().splitlines()
                                                              if "seen / predicted" in ln), "") + ")"
                run(block.applied, work, discard=True)
            except Refused as exc:
                res["moves_not_typed"] = "refused: " + str(exc)[:100]
            for x, v in pend.items():                # now type them for real; the tool already has them
                M.gui[x] += v * 1e-3
            continue
        type_moves(M, work, out)
        run(block.applied, work)
        if it == 1:
            # a scan taken after the move table but before typing (and before applied): refused by its start time
            run(block.step, work, stale, "return", expect_fail="before the last applied")
            run(block.step, work, s_now, "return", expect_fail="already used")
            res["refusals"] += ["scan started before applied", "reused scan"]
    res["return_gui_from_start_um"] = {x: round((M.gui[x] - M.gui0[x]) * 1e3) for x in pairs}
    # overlap from the start setpoints
    for x in AXES:
        M.gui[x] = M.gui0[x]
    run(block.sync, work, setpoints=dict(M.gui))
    res["overlap_y"] = []
    for it in range(4):
        out = run(block.step, work, scan(), "overlap", axes=pairs)
        print(out)
        res["overlap_y"].append(miss(out))
        if it == 3:
            run(block.applied, work, discard=True)
            break
        type_moves(M, work, out)
        run(block.applied, work)
    # overlap in x and y from the start setpoints (12-04: x included; the tool holds the model's spacing change)
    for x in AXES:
        M.gui[x] = M.gui0[x]
    run(block.sync, work, setpoints=dict(M.gui))
    res["overlap_xy"], res["overlap_xy_spacing_um"] = [], []
    for it in range(4):
        out = run(block.step, work, scan(), "overlap", axes=pairs, channels=["x1", "x2", "y1", "y2"],
                  spacing_tol_um=a.spacing_tol)
        print(out)
        res["overlap_xy"].append(miss(out))
        sp = next((ln for ln in out.splitlines() if "since the start" in ln), "")
        res["overlap_xy_spacing_um"].append(float(sp.split("since the start ")[1].split(" /")[0]) if sp else None)
        if it == 3:
            run(block.applied, work, discard=True)
            break
        type_moves(M, work, out)
        run(block.applied, work)
    print(run(block.status, work))
    (d / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
