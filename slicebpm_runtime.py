"""Sextupole-mover corrections from slice-BPM scans, run by hand on facet-srv01 during the 12-04 slice-BPM block.
Needs Python >= 3.6, numpy and h5py (pyepics only for --read-pvs / --check-pvs).

Reads pySliceBPM scans (schema 2) and a model response file made off-site (stageG_slicebpm_response.py: the surrogate's
beam at BPMs 3156 / 3218 per fine energy bin, and its change per um of each mover), and prints a move table for the
operator to type into the sextupole GUI. Nothing here writes a PV; --read-pvs / --check-pvs only read the 8 GUI
setpoints. Scan files are opened read-only; everything this writes goes in the work folder (state.json, log.jsonl).

Quantities (fixed by the reference scan for the block): x and y at both BPMs (x1 y1 = 3156, x2 y2 = 3218) in NSLICE
equal-charge energy slices of the reference scan (2 % to 98 % of its charge; slices narrower than the jaw window
or 3 x the shot energy jitter merged), and drive - witness per channel (shots
above minus below the energy cut, within the same range). Model values on the same slices: the response file's bins,
lined up with the reference's charge profile (an energy shift, anchored on the model's witness) and averaged over each
shot's jaw window, so model and measurement share the slices whatever the energy calibration.

Columns are per um of GUI setpoint. A model column needs its axis's GUI -> model sign, which no measurement has settled
yet, so an axis is usable once a pair (0, +h, 0, -h, in that order) has been taken on it: the pair's column is fitted as
c x the model column; c (sign and size) counts when |c| >= 3 x its error; the model's shape is kept if the residual
chi2 per quantity <= 2, else the measured column is used. After each applied step the next scan updates the columns of
the axes moved >= 50 um (damped Broyden; every other known move subtracted first), unless --no-update. A step is
scaled down as a whole to the per-step trust; an axis that would pass its excursion or absolute limit is held there
and the others re-solved.

Bookkeeping guards: every scan is used once (sha256). Times are the scans' start (raw t_start, epoch seconds): a step's
scan must start after the last `applied` / `sync` (so: type the moves, run applied, THEN scan) and after the scans used
before; a pair's four scans must be in time order and start after the last applied / sync. A step also refuses a scan
whose change along the predicted change of the last moves is < 0.5 of it when that is measured to +-0.15 (taken
before the moves were typed?). ref / pair / step refuse while a move table is not marked (applied / applied
--discard); `sync` records setpoints moved by hand; applied --setpoints must list every proposed axis and match the
proposal within 5 um unless --confirm. One command at a time per work folder (lock).

Overlap: the drive - witness quantities of the chosen channels (default y1 y2) go to zero while every other quantity is
held near its present value by soft rows of weight --hold (default 0.3 per sigma); the move table prints the largest
predicted change outside the objective.

Added 12-04 from Sergei Kladov's 11-19 BC20 tuning: (A) --check-pvs and --read-pvs also read each mover's pot (setpoint
PV + 2; the LVDT is unusable): step --check-pvs refuses while a pot is > 0.1 mm from its setpoint (less its offset at
init: a slipped pot), applied / sync warn; (B) per move table the model's change of the drive - witness spacing and drive
sigma_z (x offsets in S2EL / S2ER change BC20's R56), at the pairs' scales, this step and since the start; overlap holds
the spacing change since the start softly (--spacing-tol-um, default 1 um); (C) each scan's transmission TMIT 3218 /
2445 against the reference's, with a warning below 95 %.

  python slicebpm_runtime.py init    --work DIR --response FILE.json --l1-deg X --l2-deg Y --read-pvs | --setpoints S1EL_x=0.6 ...
  python slicebpm_runtime.py ref     --work DIR SCAN.h5 [SCAN2.h5 ...] [--cut-GeV 9.93]
  python slicebpm_runtime.py pair    --work DIR AXIS --h-um 200 ZERO.h5 PLUS.h5 ZERO2.h5 MINUS.h5
                                     (pair S2ER_x S2EL_y S2EL_x S2ER_y: S1EL_y ~ -S2EL_y, S1ER_x ~ -S2ER_x at the B10 state)
  python slicebpm_runtime.py step    --work DIR SCAN.h5 --objective return|overlap [--axes S2EL_x ...] [--check-pvs]
  python slicebpm_runtime.py applied --work DIR [--setpoints S2EL_x=0.861 ... [--confirm]] [--read-pvs] [--discard]
  python slicebpm_runtime.py sync    --work DIR --read-pvs | --setpoints AXIS=MM ... (all 8)
  python slicebpm_runtime.py status  --work DIR
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")                  # a shared control-room server: keep numpy to 2 threads
import numpy as np  # noqa: E402

try:
    import h5py
except ImportError:                                  # the deploy's prod env has no h5py; pySliceBPM's env does
    h5py = None

AXES = ["S1EL_x", "S1EL_y", "S2EL_x", "S2EL_y", "S2ER_x", "S2ER_y", "S1ER_x", "S1ER_y"]
MODEL_AXIS = {a: a.replace("_x", "_xOffset").replace("_y", "_yOffset") for a in AXES}
GUI_PV = {"S1EL_x": "SIOC:SYS1:ML00:AO551", "S1EL_y": "SIOC:SYS1:ML00:AO556", "S2EL_x": "SIOC:SYS1:ML00:AO501",
          "S2EL_y": "SIOC:SYS1:ML00:AO506", "S2ER_x": "SIOC:SYS1:ML00:AO516", "S2ER_y": "SIOC:SYS1:ML00:AO521",
          "S1ER_x": "SIOC:SYS1:ML00:AO566", "S1ER_y": "SIOC:SYS1:ML00:AO571"}
# each mover's pot readback is its setpoint PV + 2 (the LVDT, + 1, can be off by mm; Sergei Kladov's tune_common.py)
POT_PV = {a: pv[:-3] + str(int(pv[-3:]) + 2) for a, pv in GUI_PV.items()}
POT_TOL_MM = 0.10            # pot - setpoint, less its value at init, beyond which a mover has not arrived (Sergei's
                             # tolerance: a stopped S1 mover's pot repeated to ~0.08 mm on 11-19)
# drive - witness spacing (|z_d - z_w|) and drive sigma_z change per mm of MODEL mover offset, surrogate at the response
# state (scripts/stageG_d1203_mover_r56.py, central differences +-0.2 mm; results/stageG/slicebpm/spacing_sens_*.json):
# x offsets in S2EL / S2ER change BC20's R56 (Sergei's 11-19 note: S2EL_X + S2ER_X, 1.7 mm R56 per 0.8 mm)
SPACING_SENS = {"D1203_E_B10_2": {
    "spacing_um_per_mm": {"S1EL_x": -5.82, "S1EL_y": -1.50, "S2EL_x": 35.24, "S2EL_y": 0.42, "S2ER_x": 32.08,
                          "S2ER_y": 1.07, "S1ER_x": -7.12, "S1ER_y": 1.68},
    "drive_sz_um_per_mm": {"S1EL_x": -1.74, "S1EL_y": -0.31, "S2EL_x": 7.57, "S2EL_y": -0.15, "S2ER_x": 6.13,
                           "S2ER_y": 0.09, "S1ER_x": -1.25, "S1ER_y": 0.28}}}
TRANS_DROP = 0.05            # warn when a scan's TMIT 3218 / 2445 falls this much below the reference's
CH = {"x1": "X_3156", "y1": "Y_3156", "x2": "X_3218", "y2": "Y_3218"}
NSLICE = 8
EDGE_Q = 0.02                # slices span the reference's 2 % to 98 % charge quantiles
MIN_SHOTS = 40               # valid shots per scan
MIN_SLICE_SHOTS = 3
NOISE_FLOOR_UM = 2.0
C_SIGNIF = 3.0               # |c| / its error needed for a pair to count
CHI2_SHAPE = 2.0             # residual chi2 per quantity up to which the model's column shape is kept
BROYDEN = 0.5
MIN_UPDATE_UM = 50.0
TYPED_TOL_MM = 0.005         # recorded vs proposed setpoint
SHIFT_MAX_GEV = 0.15
WITNESS_SHARE_MIN = 0.8      # model-witness share of the predicted charge below the cut


# ----------------------------------------------------------------------------------------------- files and state
def die(msg):
    sys.exit(f"ERROR: {msg}")


def lock(work, init=False):
    if not init and not (Path(work) / "state.json").is_file():
        die(f"no {Path(work).resolve() / 'state.json'}: run init first (or check --work)")
    f = open(Path(work) / ".lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        die(f"another slicebpm_runtime command is running on {work}")
    return f


def load_state(work):
    p = Path(work) / "state.json"
    if not p.exists():
        die(f"no {p.resolve()}: run init first")
    return json.loads(p.read_text())


def save_state(work, st):
    p = Path(work) / "state.json"
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(st, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)                              # atomic: a crash leaves the previous state


def log(work, event):
    with open(Path(work) / "log.jsonl", "a") as f:
        f.write(json.dumps({"time": now_iso(), **event}) + "\n")


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def text(v):
    """An HDF5 attribute as str (older h5py returns bytes)."""
    return v.decode() if isinstance(v, bytes) else str(v)


def parse_time(s):
    """ISO time 'YYYY-MM-DDTHH:MM:SS[.ffffff]' as a naive local datetime, or None (Python 3.6 has no fromisoformat)."""
    s = text(s).strip()
    if hasattr(datetime, "fromisoformat"):
        try:
            t = datetime.fromisoformat(s)
        except ValueError:
            return None
        return t.astimezone().replace(tzinfo=None) if t.tzinfo else t
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_setpoints(items):
    sp = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in AXES:
            die(f"unknown axis {k!r} (axes: {' '.join(AXES)})")
        try:
            sp[k] = float(v)
        except ValueError:
            die(f"setpoint {it!r}: not a number (mm, as in the GUI)")
    return sp


def read_pvs():
    try:
        import epics
    except ImportError:
        die("--read-pvs / --check-pvs need pyepics")
    sp = {}
    for a in AXES:
        v = epics.caget(GUI_PV[a], timeout=3.0)
        if v is None:
            die(f"no answer from {GUI_PV[a]}")
        sp[a] = float(v)
    return sp


def read_pots():
    """The 8 mover pot readbacks (mm), None for a pot that does not answer (the pots are checks, not needed)."""
    import epics
    pots = {}
    for a in AXES:
        v = epics.caget(POT_PV[a], timeout=3.0)
        pots[a] = None if v is None else float(v)
    return pots


def pot_report(st, sp, pots, tol=POT_TOL_MM):
    """Per axis: pot - setpoint less that difference at init (a slipped pot keeps its offset); prints a table, returns
    (axes off by more than tol (mm), axes off by more than tol with no offset recorded at init: not judged)."""
    off0 = st.get("pot_offset_start") or {}
    print(f"  {'axis':8s} {'setpoint':>9s} {'pot':>9s} {'pot-set um':>11s} {'at init um':>11s}")
    bad, unsure = [], []
    for x in AXES:
        if pots.get(x) is None:
            print(f"  {x:8s} {sp[x]:+9.3f} {'no answer':>9s}")
            continue
        d, d0 = pots[x] - sp[x], off0.get(x)
        flag = abs(d - (d0 or 0.0)) > tol
        (unsure if d0 is None else bad).extend([x] if flag else [])
        print(f"  {x:8s} {sp[x]:+9.3f} {pots[x]:+9.3f} {d * 1e3:+11.0f} "
              + (f"{d0 * 1e3:+11.0f}" if d0 is not None else f"{'not read':>11s}")
              + (("  <- not there" if d0 is not None else "  <- off (no offset at init to compare)") if flag else ""))
    return bad, unsure


def norm_state(v):
    """A machine-state attribute as a comparable string (0 and 0.0 alike)."""
    v = text(v) if isinstance(v, bytes) else v
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)


def scan_time(m, st):
    """A scan's start in epoch seconds: raw t_start, else its end timestamp (refused unless --no-time-check)."""
    if np.isfinite(m.get("t_start", np.nan)):
        return float(m["t_start"])
    t = parse_time(m["timestamp"])
    if t is None:
        if st.get("no_time_check"):
            return None
        die(f"{m['file']}: no t_start and no readable timestamp (init --no-time-check turns the time checks off)")
    return t.timestamp()


def check_limits(st, sp):
    lim, out = st["limits"], []
    for x in AXES:
        if abs(sp[x] - st["setpoints_start"][x]) > lim["excursion_mm"] + 1e-9:
            out.append(f"{x} {sp[x]:+.3f} mm is {1e3 * (sp[x] - st['setpoints_start'][x]):+.0f} um from its start")
        if abs(sp[x]) > lim["abs_mm"] + 1e-9:
            out.append(f"{x} {sp[x]:+.3f} mm is beyond the absolute limit {lim['abs_mm']} mm")
    return out


# ----------------------------------------------------------------------------------------------- scans
def read_scan(path):
    """Valid shots of one pySliceBPM scan: energy (GeV), charge weight (TMIT 2445), x / y at 3156 / 3218 (um), jaw."""
    if h5py is None:
        die("h5py is not installed in this python: use the environment pySliceBPM runs in")
    path = Path(path)
    if not path.is_file():
        die(f"no file {path}")
    with h5py.File(path, "r") as f:
        if int(f.attrs.get("schema_version", -1)) != 2:
            die(f"{path}: schema_version {f.attrs.get('schema_version')} (this reads 2)")
        try:
            raw = f["raw/bpm"]
            cols = {k: np.asarray(raw[k][()], float) for k in ("TMIT_2445", "TMIT_3218", *CH.values())}
            e = np.asarray(f["analyzed/energy"][()], float)
            jl, jr = np.asarray(f["analyzed/jaw_left"][()], float), np.asarray(f["analyzed/jaw_right"][()], float)
        except KeyError as exc:
            die(f"{path}: missing dataset {exc}")
        ms = dict(f["machine_state"].attrs) if "machine_state" in f else {}
        q0d = float(f.attrs.get("Q0D_B", np.nan))
        t0 = float(raw.parent.attrs.get("t_start", np.nan)) if "raw" in f else np.nan
        meta = {"file": str(path.resolve()), "timestamp": text(f.attrs.get("timestamp", "")), "sha": sha(path),
                "Q0D_B": q0d, "Q0D_source": text(f.attrs.get("Q0D_source", "")),
                "bc20_efb": norm_state(ms.get("bc20_efb", "")), "n_shots": int(len(e)), "t_start": t0}
    if not np.isfinite(q0d):
        die(f"{path}: no Q0D_B attribute (the Q0D check needs it)")
    q = cols["TMIT_2445"]
    ok = np.isfinite(e) & np.isfinite(jl) & np.isfinite(jr)
    for k in cols:
        ok &= np.isfinite(cols[k])
    if not ok.any():
        die(f"{path}: no finite shot")
    ok &= q > 0.05 * np.nanmax(q[ok])                                   # beam in the window
    meta["transmission"] = float(np.median(cols["TMIT_3218"][ok] / q[ok]))      # 3218 / 2445, before the loss cut
    meta["lost_frac"] = float(np.mean(cols["TMIT_3218"][ok] <= 0.5 * q[ok]))
    ok &= cols["TMIT_3218"] > 0.5 * q                                   # not lost between 2445 and 3218
    if ok.sum() < MIN_SHOTS:
        die(f"{path}: {ok.sum()} valid shots (< {MIN_SHOTS})")
    sc = {"E": e[ok], "q": q[ok], "jaw": 0.5 * (jl + jr)[ok], "gap": (jr - jl)[ok], "meta": meta}
    for ch, key in CH.items():
        sc[ch] = cols[key][ok] * 1e3                                    # mm -> um
    meta["n_valid"] = int(ok.sum())
    if meta["Q0D_source"] and meta["Q0D_source"] != "captured":
        print(f"NOTE: {path.name}: Q0D_source is {meta['Q0D_source']!r}, not 'captured'")
    return sc


def register_scans(st, scans, role):
    """Refuse a scan already used (a reference may be re-used by ref), or out of time order: a step's scan must start
    after the last scan used and after the last applied / sync; a pair's four in order, after the last applied / sync."""
    used = {u["sha"]: u for u in st["scans_used"]}
    last = max([u["t"] for u in st["scans_used"] if u.get("t") is not None] or [None], key=lambda v: v or 0.0)
    changed = st.get("moved_at")
    prev = None
    for sc in scans:
        m = sc["meta"]
        u = used.get(m["sha"])
        if u is not None and not (role == "ref" and u["role"] == "ref"):
            die(f"{m['file']} was already used ({u['role']}, {u['used']}): take a new scan")
        t = scan_time(m, st)
        if t is not None and role != "ref":
            when = datetime.fromtimestamp(t).isoformat(timespec="seconds")
            if changed is not None and t <= changed:
                die(f"{m['file']} started {when}, before the last applied / sync "
                    f"({datetime.fromtimestamp(changed).isoformat(timespec='seconds')}): type the moves, run applied, then scan")
            if role == "step" and last is not None and t <= last:
                die(f"{m['file']} started {when}, not after the last scan used")
            if prev is not None and t <= prev:
                die(f"{m['file']} is not newer than the scan before it in this command: check the file order")
        prev = t if t is not None else prev
    for sc in scans:
        if sc["meta"]["sha"] not in used:
            st["scans_used"].append({"sha": sc["meta"]["sha"], "file": sc["meta"]["file"], "t": scan_time(sc["meta"], st),
                                     "timestamp": sc["meta"]["timestamp"], "role": role, "used": now_iso()})


def check_against_ref(st, sc):
    ref, m = st["ref"], sc["meta"]
    t0 = ref.get("transmission")
    if t0 is not None and m.get("transmission") is not None:
        drop = 1.0 - m["transmission"] / t0
        print(f"  {Path(m['file']).name}: transmission 3218 / 2445 {m['transmission']:.3f} (reference {t0:.3f}), "
              f"{m['lost_frac']:.0%} of shots lost" + (f"  WARNING: {drop:.0%} below the reference: beam loss?" if drop > TRANS_DROP else ""))
    if abs(m["Q0D_B"] - ref["Q0D_B"]) > 1e-3 * abs(ref["Q0D_B"]):
        die(f"{m['file']}: Q0D {m['Q0D_B']} differs from the reference's {ref['Q0D_B']}: take a new reference (ref)")
    if m["bc20_efb"] != ref["bc20_efb"]:
        die(f"{m['file']}: BC20 energy feedback state {m['bc20_efb']!r} differs from the reference's {ref['bc20_efb']!r}")
    gap = float(np.median(sc["gap"]))
    if abs(gap - ref["gap_mm"]) > 0.03:
        die(f"{m['file']}: median jaw gap {gap:.3f} mm differs from the reference's {ref['gap_mm']:.3f}: "
            "take a new reference (ref)")


# ----------------------------------------------------------------------------------------------- model and measurement
def windows(ref, sc):
    """Each shot's jaw window in energy (GeV): its gap x the reference's energy-per-jaw slope (or a fixed width)."""
    if ref["window_fixed_GeV"] is not None:
        return np.full(len(sc["E"]), ref["window_fixed_GeV"])
    return np.abs(ref["jaw_GeV_per_mm"]) * sc["gap"]


def overlap_matrix(E, W, lo, hi):
    """(shots, bins): the fraction of each bin [lo, hi] inside each shot's window E +- W / 2."""
    a = np.maximum(lo[None, :], (E - W / 2)[:, None])
    b = np.minimum(hi[None, :], (E + W / 2)[:, None])
    return np.clip(b - a, 0.0, None) / (hi - lo)[None, :]


def model_bins(g, e_ref, shift):
    d = np.asarray(g["delta_edges"])
    edges = e_ref * (1.0 + d) + shift
    return edges[:-1], edges[1:], np.asarray(g["q_drive"]), np.asarray(g["q_witness"])


def align_energy(g, e_ref, sc, W, cut, fixed_shift=None):
    """Energy shift (GeV) of the model bins against the scan, within +-SHIFT_MAX_GEV: the correlation of the predicted
    with the measured charge per shot, less a penalty on the difference of the witness centres (the MODEL WITNESS's
    predicted charge-weighted energy below the cut vs the measured one; 20 MeV scale) and on a model-witness share of
    the predicted charge below the cut under WITNESS_SHARE_MIN (without them the 12-03 file 00002 matched its witness
    to the head of the model's drive). Returns (score, r, witness centre difference, witness share, shift)."""
    below = sc["E"] < cut
    if below.sum() < 3:
        die(f"fewer than 3 shots below the cut {cut:.3f} GeV")
    ew_meas = float(sc["E"][below] @ sc["q"][below] / sc["q"][below].sum())

    def score(shift):
        lo, hi, qd, qw = model_bins(g, e_ref, shift)
        A = overlap_matrix(sc["E"], W, lo, hi)
        pred, predw = A @ (qd + qw), A @ qw
        if pred.std() == 0 or predw[below].sum() <= 0:
            return None
        r = float(np.corrcoef(pred, sc["q"])[0, 1])
        dw = float(sc["E"][below] @ predw[below] / predw[below].sum()) - ew_meas
        share = float(predw[below].sum() / pred[below].sum())
        return r - (dw / 0.02) ** 2 - 5.0 * max(0.0, WITNESS_SHARE_MIN - share), r, dw, share

    shifts = [fixed_shift] if fixed_shift is not None else np.arange(-SHIFT_MAX_GEV, SHIFT_MAX_GEV + 1e-9, 0.005)
    best = None
    for s in shifts:
        v = score(s)
        if v is not None and (best is None or v[0] > best[0]):
            best = (*v, float(s))
    if best is None:
        die("the model's witness does not reach the scan at any shift within +-150 MeV: check the scan range")
    if fixed_shift is None:
        for s in np.clip(np.arange(best[4] - 0.006, best[4] + 0.0061, 0.001), -SHIFT_MAX_GEV, SHIFT_MAX_GEV):
            v = score(s)
            if v is not None and v[0] > best[0]:
                best = (*v, float(s))
    return best


def groups(ref, E):
    """(name, shot mask): the NSLICE energy slices of the reference, then drive / witness (either side of the cut),
    all within the reference's slice range."""
    ed = np.asarray(ref["slice_edges_GeV"])
    inr = (E >= ed[0]) & (E < ed[-1])
    for k in range(len(ed) - 1):
        yield f"[{k}]", (E >= ed[k]) & (E < ed[k + 1])
    yield "_drive", inr & (E >= ref["cut_GeV"])
    yield "_witness", inr & (E < ref["cut_GeV"])


def model_quantities(g, ref, sc):
    """Model values and Jacobian (per um of MODEL mover offset) of the quantities on the shots of scan sc."""
    lo, hi, qd, qw = model_bins(g, ref["E_ref_GeV"], ref["shift_GeV"])
    A = overlap_matrix(sc["E"], windows(ref, sc), lo, hi) * (qd + qw)[None, :]
    wsum = A.sum(1)
    inside = wsum > 1e-3 * wsum.max()
    if inside.mean() < 0.8:
        die(f"only {inside.mean():.0%} of the shots' windows hold model charge: the scan and the model's energy ranges "
            f"do not match (shift {ref['shift_GeV'] * 1e3:+.0f} MeV)")
    A = np.where(inside[:, None], A / np.where(wsum > 0, wsum, 1.0)[:, None], 0.0)
    q = np.where(inside, sc["q"], 0.0)
    vals, jac = {}, {}
    for ch in CH:
        xs, js = A @ np.asarray(g[ch]), A @ np.asarray(g[f"J_{ch}"])
        for name, sel in groups(ref, sc["E"]):
            if q[sel].sum() <= 0:
                die(f"model: no shot of {name} lies inside the model's energy range")
            w = q[sel] / q[sel].sum()
            vals[f"{ch}{name}"], jac[f"{ch}{name}"] = float(w @ xs[sel]), (w @ js[sel]).tolist()
        vals[f"{ch}_align"] = vals.pop(f"{ch}_drive") - vals.pop(f"{ch}_witness")
        jac[f"{ch}_align"] = (np.asarray(jac.pop(f"{ch}_drive")) - np.asarray(jac.pop(f"{ch}_witness"))).tolist()
    return vals, jac


def trend_fit(sc, cut):
    """Per channel and side of the cut: a cubic in energy, and the robust per-shot spread about it."""
    out = {}
    for ch in CH:
        res, polys = [], {}
        for side, sel in (("drive", sc["E"] >= cut), ("witness", sc["E"] < cut)):
            if sel.sum() >= 8:
                c = np.polyfit(sc["E"][sel] - cut, sc[ch][sel], 3)
                polys[side] = c.tolist()
                res.append(sc[ch][sel] - np.polyval(c, sc["E"][sel] - cut))
        if not res:
            die("fewer than 8 shots on each side of the cut")
        r = np.concatenate(res)
        out[ch] = {"shot_um": float(1.4826 * np.median(np.abs(r - np.median(r)))), "poly": polys}
    return out


def measured_quantities(ref, sc, label):
    """Measured values and their noise (um) on the reference's slices. Noise per quantity: the per-shot spread over
    the weights, plus the slope of the energy trend times the shots' energy jitter (scan-to-scan sampling)."""
    vals, sig = {}, {}
    for ch in CH:
        tf = ref["trend"][ch]
        slope = np.zeros(len(sc["E"]))
        for side, sel in (("drive", sc["E"] >= ref["cut_GeV"]), ("witness", sc["E"] < ref["cut_GeV"])):
            if side in tf["poly"]:
                slope[sel] = np.polyval(np.polyder(np.asarray(tf["poly"][side])), sc["E"][sel] - ref["cut_GeV"])
        for name, sel in groups(ref, sc["E"]):
            if sel.sum() < MIN_SLICE_SHOTS:
                die(f"{label}: {name} has {sel.sum()} shots (< {MIN_SLICE_SHOTS}); the scan does not cover the "
                    f"reference's range {ref['slice_edges_GeV'][0]:.3f} .. {ref['slice_edges_GeV'][-1]:.3f} GeV")
            w = sc["q"][sel] / sc["q"][sel].sum()
            vals[f"{ch}{name}"] = float(w @ sc[ch][sel])
            sig[f"{ch}{name}"] = float(np.sqrt(tf["shot_um"] ** 2 * (w ** 2).sum()
                                               + ref["E_jitter_GeV"] ** 2 * ((w * slope[sel]) ** 2).sum()))
        vals[f"{ch}_align"] = vals.pop(f"{ch}_drive") - vals.pop(f"{ch}_witness")
        sig[f"{ch}_align"] = float(np.hypot(sig.pop(f"{ch}_drive"), sig.pop(f"{ch}_witness")))
    return vals, {k: max(v, NOISE_FLOOR_UM) for k, v in sig.items()}


def auto_cut(sc):
    """Drive / witness cut: above the witness peak (the charge maximum in the lowest third of the scan), where the
    smoothed charge profile falls to the drive's plateau + 20 % of (peak - plateau). Refuses an unclear profile."""
    o = np.argsort(sc["E"])
    E, q = sc["E"][o], sc["q"][o]
    grid = np.linspace(E[0], E[-1], 200)
    prof = np.convolve(np.interp(grid, E, q), np.ones(7) / 7.0, mode="same")
    third = grid < E[0] + (E[-1] - E[0]) / 3
    ip = int(np.argmax(np.where(third, prof, -np.inf)))
    up = grid > grid[ip] + 0.1
    plateau = float(np.median(prof[up])) if up.sum() > 10 else None
    if plateau is None or prof[ip] < 1.5 * plateau:
        die(f"no clear witness peak (peak {prof[ip]:.3g}, drive plateau {plateau}): give --cut-GeV")
    thr = plateau + 0.2 * (prof[ip] - plateau)
    above = np.nonzero((grid > grid[ip]) & (prof <= thr))[0]
    if not len(above):
        die("the charge profile never falls to the drive plateau above the witness: give --cut-GeV")
    return float(grid[above[0]]), float(prof[ip] / plateau)


def gui_jacobian(st, names):
    """(quantities, axes) in um per um of GUI setpoint; per axis the source; axes without a pair get NaN columns."""
    cols, src = [], {}
    for a in AXES:
        ax = st["axes"][a]
        if ax.get("column") is not None:
            col, src[a] = np.array([ax["column"][n] for n in names]), ax["source"]
        else:
            col, src[a] = np.full(len(names), np.nan), "unusable: no pair yet"
        cols.append(col)
    return np.stack(cols, 1), src


def spacing_gui(st):
    """Model spacing and drive sigma_z change per um of GUI setpoint (c x the model's, from the pairs), NaN for an axis
    without a pair; None if the response state has no sensitivity."""
    sens = SPACING_SENS.get(st["response"]["state"])
    if sens is None:
        return None
    c = np.array([st["axes"][x]["c"] if st["axes"][x]["c"] is not None else np.nan for x in AXES])
    return {k: c * np.array([sens[k][x] for x in AXES]) * 1e-3 for k in ("spacing_um_per_mm", "drive_sz_um_per_mm")}


def text_profile(sc, cut, width=40):
    o = np.argsort(sc["E"])
    E, q = sc["E"][o], sc["q"][o]
    edges = np.linspace(E[0], E[-1], 16)
    lines = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (E >= a) & (E <= b)
        v = q[s].mean() if s.any() else 0.0
        lines.append(f"    {a:7.3f} {'#' * int(width * v / q.max())}{' <- cut' if a <= cut < b else ''}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- commands
def cmd_init(a):
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    lk = lock(work, init=True)  # noqa: F841
    if (work / "state.json").exists() and not a.force:
        die(f"{work}/state.json exists (a block in progress); use a new --work folder or --force")
    resp = json.loads(Path(a.response).read_text())
    if resp.get("schema") != "slicebpm_response/1":
        die("not a slicebpm_response/1 file")
    if [MODEL_AXIS[x] for x in AXES] != list(resp["movers"]):
        die(f"response movers {resp['movers']} differ from {AXES}")
    grid = resp["grid"]
    row = next(q for q in grid if q["dL1_deg"] == 0 and q["dL2_deg"] == 0)
    dl1 = a.l1_deg - row["L1_deg"] if a.l1_deg is not None else a.dl1
    dl2 = a.l2_deg - row["L2_deg"] if a.l2_deg is not None else a.dl2
    g = min(grid, key=lambda q: (q["dL1_deg"] - dl1) ** 2 + (q["dL2_deg"] - dl2) ** 2)
    sp = read_pvs() if a.read_pvs else parse_setpoints(a.setpoints)
    missing = [x for x in AXES if x not in sp]
    if missing:
        die(f"setpoints missing for {' '.join(missing)} (give all 8, mm as in the GUI, or --read-pvs)")
    pots = read_pots() if a.read_pvs else {}
    st = {"created": now_iso(), "work": str(work), "no_time_check": a.no_time_check,
          "pot_offset_start": {x: (pots[x] - sp[x]) if pots.get(x) is not None else None for x in AXES},
          "response": {"file": str(Path(a.response).resolve()), "sha": sha(a.response), "state": resp["state"]["name"],
                       "E_ref_GeV": resp["E_ref_GeV"]},
          "grid_point": {k: g[k] for k in ("dL1_deg", "dL2_deg", "L1_deg", "L2_deg")}, "model": g,
          "limits": {"trust_um": a.trust_um, "excursion_mm": a.max_excursion_mm, "abs_mm": a.max_abs_mm},
          "setpoints_start": sp, "setpoints": dict(sp), "scans_used": [], "ref": None, "pending": None, "last_scan": None,
          "axes": {x: {"sign": 0, "c": None, "column": None, "source": "no pair yet", "updates": 0} for x in AXES}}
    save_state(work, st)
    log(work, {"cmd": "init", "response": st["response"], "grid_point": st["grid_point"], "setpoints": sp})
    print(f"work folder {work}")
    print(f"response {resp['state']['name']}: grid point L1 {g['L1_deg']:.2f} / L2 {g['L2_deg']:.2f} deg "
          f"(dL1 {g['dL1_deg']:+.0f}, dL2 {g['dL2_deg']:+.0f}); asked for dL1 {dl1:+.2f}, dL2 {dl2:+.2f}")
    if abs(g["dL1_deg"] - dl1) > 0.5 or abs(g["dL2_deg"] - dl2) > 0.5:
        print(f"WARNING: the nearest grid point is {g['dL1_deg'] - dl1:+.2f} / {g['dL2_deg'] - dl2:+.2f} deg away; the grid "
              f"spans L1 {row['L1_deg'] - 1:.1f}..{row['L1_deg'] + 1:.1f}, L2 {row['L2_deg'] - 2:.1f}..{row['L2_deg'] + 2:.1f}")
    print("start setpoints (mm): " + "  ".join(f"{x} {sp[x]:+.3f}" for x in AXES))
    if a.read_pvs:
        print("mover pots at init (their pot - setpoint is kept as each pot's offset; a pot off by > 0.1 mm may have slipped):")
        pot_report(st, sp, pots)
        big = [x for x in AXES if pots.get(x) is not None and abs(pots[x] - sp[x]) > POT_TOL_MM]
        if big:
            print(f"NOTE: pot - setpoint > {POT_TOL_MM * 1e3:.0f} um at init: {' '.join(big)} (a slipped pot, or a mover still "
                  "moving: if moving, wait and init again with --force)")
    if st["response"]["state"] not in SPACING_SENS:
        print(f"NOTE: no spacing sensitivity for response state {st['response']['state']}: no spacing prediction or hold")


def cmd_ref(a):
    lk = lock(a.work)  # noqa: F841
    st = load_state(a.work)
    if st["pending"] is not None and not st["pending"].get("applied"):
        die("a move table is not marked: run applied (or applied --discard) first")
    scans = [read_scan(f) for f in a.files]
    for s in scans[1:]:
        if abs(s["meta"]["Q0D_B"] - scans[0]["meta"]["Q0D_B"]) > 1e-3 * abs(scans[0]["meta"]["Q0D_B"]):
            die("Q0D differs between the reference scans")
        if s["meta"]["bc20_efb"] != scans[0]["meta"]["bc20_efb"]:
            die("the BC20 energy feedback state differs between the reference scans")
    if len({s["meta"]["sha"] for s in scans}) < len(scans):
        die("the same scan is given twice")
    register_scans(st, scans, "ref")
    sc = {k: np.concatenate([s[k] for s in scans]) for k in ("E", "q", "jaw", "gap", *CH)}
    c = np.polyfit(sc["jaw"], sc["E"], 1)
    r_jaw = float(np.corrcoef(sc["jaw"], sc["E"])[0, 1])
    e_jit = float(np.std(sc["E"] - np.polyval(c, sc["jaw"])))
    if abs(r_jaw) < 0.9 and a.window_GeV is None:
        die(f"energy vs jaw position is not linear (r {r_jaw:+.3f}): give --window-GeV")
    if a.cut_GeV is not None:
        cut, peak_ratio = a.cut_GeV, None
    else:
        cut, peak_ratio = auto_cut(sc)
    w = sc["q"] / sc["q"].sum()
    o = np.argsort(sc["E"])
    cw = np.cumsum(w[o])
    edges = [float(sc["E"][o][min(int(np.searchsorted(cw, EDGE_Q + k * (1 - 2 * EDGE_Q) / NSLICE)), len(o) - 1)])
             for k in range(NSLICE + 1)]
    # equal-charge slices in the dense witness can be narrower than one shot's window; merge them up to the window
    # width (and 3 x the shots' energy jitter), so every slice holds enough shots in any scan
    w_min = max(float(np.median(np.abs(c[0]) * sc["gap"])) if a.window_GeV is None else a.window_GeV, 3 * e_jit)
    kept = [edges[0]]
    for e in edges[1:-1]:
        if e - kept[-1] >= w_min and edges[-1] - e >= w_min:
            kept.append(e)
    edges = kept + [edges[-1]]
    if len(edges) < 4:
        die(f"the scan spans only {len(edges) - 1} slices of at least {w_min * 1e3:.0f} MeV: scan a wider range")
    ref = {"files": [s["meta"] for s in scans], "jaw_GeV_per_mm": float(c[0]), "jaw_r": r_jaw, "E_jitter_GeV": e_jit,
           "window_fixed_GeV": a.window_GeV, "gap_mm": float(np.median(sc["gap"])), "cut_GeV": cut,
           "slice_edges_GeV": edges, "E_ref_GeV": st["response"]["E_ref_GeV"], "Q0D_B": scans[0]["meta"]["Q0D_B"],
           "bc20_efb": scans[0]["meta"]["bc20_efb"],
           "transmission": float(np.median([s["meta"]["transmission"] for s in scans]))}
    ref["trend"] = trend_fit(sc, cut)
    W = windows(ref, sc)
    _, r, dw, share, shift = align_energy(st["model"], ref["E_ref_GeV"], sc, W, cut,
                                          fixed_shift=None if a.shift_MeV is None else a.shift_MeV * 1e-3)
    poor = bool(r < 0.8 or abs(dw) > 0.015 or share < WITNESS_SHARE_MIN)
    ref.update({"align_r": r, "shift_GeV": shift, "witness_centre_diff_GeV": dw, "witness_share": share,
                "poor_match": poor})
    vals, sig = measured_quantities(ref, sc, "reference")
    mv, mj = model_quantities(st["model"], ref, sc)
    ref.update({"names": list(vals), "values": vals, "sigma": sig, "model_values": mv, "J_model": mj})
    print(f"reference: {len(scans)} scan(s), {len(sc['E'])} valid shots, E {sc['E'].min():.3f} .. {sc['E'].max():.3f} GeV")
    print(f"  jaw window: each shot's gap (median {ref['gap_mm']:.3f} mm) x {abs(c[0]):.3f} GeV/mm (r {r_jaw:+.3f})"
          if a.window_GeV is None else f"  jaw window: fixed {a.window_GeV * 1e3:.0f} MeV")
    print(f"  transmission 3218 / 2445 {ref['transmission']:.3f} (later scans are compared with it)")
    print(f"  shot energy jitter about the jaw line {e_jit * 1e3:.1f} MeV; drive / witness cut {cut:.3f} GeV "
          + (f"(witness peak {peak_ratio:.1f} x the drive plateau)" if peak_ratio else "(given)"))
    print(text_profile(sc, cut))
    print(f"  model lined up: shift {shift * 1e3:+.0f} MeV, r {r:.3f}, witness centres differ by {dw * 1e3:+.0f} MeV, "
          f"model witness share below the cut {share:.0%}")
    print("  slice edges (GeV): " + " ".join(f"{e:.3f}" for e in edges))
    print("  per-shot noise (um): " + "  ".join(f"{ch} {v['shot_um']:.0f}" for ch, v in ref["trend"].items()))
    if poor and not (a.accept_poor_match or a.shift_MeV is not None):
        die("POOR MATCH between the model's charge profile and this scan (needs r >= 0.8, witness centres within 15 MeV, "
            "model witness share >= 80 %): check the scan range, the cut and the re-anchor; --shift-MeV pins the shift, "
            "--accept-poor-match keeps it (the model columns are then less trustworthy). Nothing was saved.")
    rebuilt = []
    for x in AXES:                                   # columns follow the new slices: c x the new model column
        ax = st["axes"][x]
        if ax["c"] is not None:
            j = AXES.index(x)
            ax["column"] = {n: ax["c"] * mj[n][j] for n in vals}
            ax["source"], ax["updates"] = f"model x {ax['c']:+.2f} (pair)", 0
            rebuilt.append(x)
    st["ref"], st["pending"], st["last_scan"] = ref, None, {"values": vals, "sigma": sig}
    save_state(a.work, st)
    log(a.work, {"cmd": "ref", "files": ref["files"], "cut_GeV": cut, "shift_GeV": shift, "align_r": r,
                 "witness_share": share, "poor_match": poor,
                 "shot_noise_um": {k: v["shot_um"] for k, v in ref["trend"].items()}, "columns_rebuilt": rebuilt})
    if rebuilt:
        print("  columns rebuilt as c x the new model columns (measured shapes and updates dropped): " + " ".join(rebuilt))
    if poor:
        print("  NOTE: accepted with a POOR MATCH; pair and step will remind you")


def scan_quantities(st, path):
    if st["ref"] is None:
        die("no reference: run ref first")
    sc = read_scan(path)
    check_against_ref(st, sc)
    vals, sig = measured_quantities(st["ref"], sc, str(path))
    return vals, sig, sc


def poor_note(st):
    if st["ref"] and st["ref"].get("poor_match"):
        print("NOTE: the reference was accepted with a POOR MATCH to the model's charge profile")


def cmd_pair(a):
    lk = lock(a.work)  # noqa: F841
    st = load_state(a.work)
    if st["pending"] is not None and not st["pending"].get("applied"):
        die("a move table is not marked: run applied (or applied --discard) first")
    if a.axis not in AXES:
        die(f"unknown axis {a.axis}")
    files = [a.zero, a.plus, a.zero2, a.minus]
    q = [scan_quantities(st, f) for f in files]
    if len({qq[2]["meta"]["sha"] for qq in q}) < 4:
        die("the four pair files are not four different scans")
    register_scans(st, [qq[2] for qq in q], f"pair {a.axis}")
    for role, qq in zip(("0", f"+{a.h_um:g}", "0", f"-{a.h_um:g}"), q):
        print(f"  {role:>5s} um: {qq[2]['meta']['file']} ({qq[2]['meta']['timestamp']})")
    names = st["ref"]["names"]
    z, p, z2, m = (np.array([qq[0][n] for n in names]) for qq in q)
    sz, sp_, sz2, sm = (np.array([qq[1][n] for n in names]) for qq in q)
    drift = z2 - z                                   # order 0, +h, 0, -h: a linear drift adds -(z2 - z) to (p - m)
    col = (p - m + drift) / (2 * a.h_um)
    sig = np.sqrt(sp_ ** 2 + sm ** 2 + sz ** 2 + sz2 ** 2) / (2 * a.h_um)
    j = AXES.index(a.axis)
    model = np.array([st["ref"]["J_model"][n][j] for n in names])
    wcol, wmod = col / sig, model / sig
    c = float(wcol @ wmod / (wmod @ wmod))           # measured = c x model (the GUI -> model sign is in c)
    chi2 = float(((wcol - c * wmod) ** 2).sum() / (len(col) - 1))
    c_err = float(np.sqrt(max(chi2, 1.0)) / np.sqrt(wmod @ wmod))
    cos = float(wcol @ wmod / (np.linalg.norm(wcol) * np.linalg.norm(wmod) + 1e-30))
    drift_sig = float(np.sqrt(np.mean((drift / np.sqrt(sz ** 2 + sz2 ** 2)) ** 2)))
    ax = st["axes"][a.axis]
    poor_note(st)
    print(f"{a.axis}: measured = {c:+.2f} +- {c_err:.2f} x model column (cos {cos:+.2f}); residual chi2 per quantity "
          f"{chi2:.1f}; drift between the two zero scans {drift_sig:.1f} sigma rms")
    if abs(c) >= C_SIGNIF * c_err:
        if ax["sign"] and int(np.sign(c)) != ax["sign"]:
            print(f"  WARNING: this pair's sign {int(np.sign(c)):+d} differs from the earlier pair's {ax['sign']:+d}: "
                  "check the file order (0, +h, 0, -h) and the GUI moves")
        ax["sign"], ax["c"] = int(np.sign(c)), c
        if chi2 <= CHI2_SHAPE:
            ax["column"], ax["source"] = dict(zip(names, (c * model).tolist())), f"model x {c:+.2f} (pair)"
        else:
            ax["column"], ax["source"] = dict(zip(names, col.tolist())), f"measured pair (model shape chi2 {chi2:.1f})"
        ax["updates"] = 0
        print(f"  this pair counts: GUI -> model sign {ax['sign']:+d}; column used: {ax['source']}")
    else:
        print(f"  this pair does NOT count (|c| < {C_SIGNIF:g} x its error); the axis keeps: {ax['source']}")
    ax.setdefault("pairs", []).append({"files": files, "h_um": a.h_um, "c": c, "c_err": c_err, "chi2_shape": chi2,
                                       "cos_model": cos, "drift_rms_sigma": drift_sig, "time": now_iso()})
    st["pending"], st["last_scan"] = None, None      # the mover goes back to 0 by hand: no update across this
    save_state(a.work, st)
    log(a.work, {"cmd": "pair", "axis": a.axis, **ax["pairs"][-1], "sign": ax["sign"], "source": ax["source"]})
    print(f"  move {a.axis} back to {st['setpoints'][a.axis]:+.3f} mm (its setpoint) before the next scan")


def solve_step(st, a, Jg, r, s, sel, use, hold, extra=None):
    """Damped LSQ on the rows sel (miss r, noise s) over the usable axes, plus soft rows that hold the quantities in
    `hold` at their present values (weight a.hold per sigma) and the extra rows (row per um of GUI move, present value;
    both already weighted; target 0); whole step scaled to the trust, an axis that would pass its limits held there
    and the others re-solved."""
    lim = st["limits"]
    rows = [Jg[np.ix_(sel, use)] / s[sel, None], a.hold * Jg[np.ix_(hold, use)] / s[hold, None]]
    bs = [r[sel] / s[sel], np.zeros(len(hold))]
    if extra is not None:
        rows.append(np.atleast_2d(extra[0])[:, use])
        bs.append(np.atleast_1d(extra[1]))
    A, b = np.vstack(rows), np.concatenate(bs)
    lo_um, hi_um = [], []                            # this step's room per axis: excursion and absolute limits
    for j in use:
        x = AXES[j]
        now, start = st["setpoints"][x], st["setpoints_start"][x]
        lo_um.append(min(0.0, (max(start - lim["excursion_mm"], -lim["abs_mm"]) - now) * 1e3))
        hi_um.append(max(0.0, (min(start + lim["excursion_mm"], lim["abs_mm"]) - now) * 1e3))
    du, held, notes, sv_kept, weak = np.zeros(len(use)), {}, [], [], None
    for _ in range(len(use) + 1):
        free = [k for k in range(len(use)) if k not in held]
        if not free:
            break
        bb = b + A[:, list(held)] @ np.array(list(held.values())) if held else b
        U, sv, Vt = np.linalg.svd(A[:, free], full_matrices=False)
        keep = sv >= a.rcond * sv[0]
        sv_kept = (sv / sv[0]).tolist()
        k_w = int(np.nonzero(keep)[0][-1])
        weak = {AXES[use[free[i]]]: float(Vt[k_w, i]) for i in range(len(free)) if abs(Vt[k_w, i]) > 0.3}
        d = -(Vt[keep].T @ ((U[:, keep].T @ bb) / sv[keep])) * a.gain
        d *= min(1.0, lim["trust_um"] / max(np.abs(d).max(), 1e-12))     # whole step scaled, direction kept
        out = [k for k, v in zip(free, d) if v < lo_um[k] - 1e-9 or v > hi_um[k] + 1e-9]
        du[free] = d
        if not out:
            break
        for k in out:
            held[k] = float(np.clip(du[k], lo_um[k], hi_um[k]))
            notes.append(f"{AXES[use[k]]} held at its limit (excursion {lim['excursion_mm']} mm from start, "
                         f"|setpoint| {lim['abs_mm']} mm); the other axes re-solved")
    for k, v in held.items():
        du[k] = v
    return np.round(du), notes, sv_kept, weak


def cmd_step(a):
    lk = lock(a.work)  # noqa: F841
    st = load_state(a.work)
    ref = st["ref"]
    if ref is None:
        die("no reference: run ref first")
    p = st["pending"]
    if p is not None and not p.get("applied"):
        die("the last move table is not marked: run applied (typed as proposed, or --setpoints with the values typed) "
            "or applied --discard (nothing typed)")
    if a.check_pvs:
        gui = read_pvs()
        off = {x: gui[x] - st["setpoints"][x] for x in AXES if abs(gui[x] - st["setpoints"][x]) > 0.001}
        if off:
            die("the GUI setpoints differ from this tool's: " + " ".join(f"{x} {v * 1e3:+.0f} um" for x, v in off.items())
                + " (run sync --read-pvs if they were moved by hand)")
        print("mover pots:")
        bad, unsure = pot_report(st, gui, read_pots(), a.pot_tol_mm)
        if unsure:
            print(f"WARNING: {' '.join(unsure)}: pot - setpoint > {a.pot_tol_mm * 1e3:.0f} um, but no pot offset was read at init "
                  "(init --read-pvs records it): not judged")
        if bad:
            die(f"the pots of {' '.join(bad)} are more than {a.pot_tol_mm * 1e3:.0f} um from their setpoints (less their offset "
                "at init): a mover still moving, so this scan may have been taken before it arrived (wait for the pots, "
                "then take a NEW scan; this one was not used), or one that did not move (check it in the GUI). A stopped "
                "mover can sit up to ~0.1 mm off; --pot-tol-mm loosens the check. Nothing was saved.")
    vals, sig, sc = scan_quantities(st, a.scan)
    register_scans(st, [sc], "step")
    names = ref["names"]
    poor_note(st)
    Jg, src = gui_jacobian(st, names)
    upd = []
    if p is not None and p.get("applied") and st["last_scan"] is not None:
        du = np.array([p["applied_um"][x] for x in AXES], float)
        dy = np.array([vals[n] - st["last_scan"]["values"][n] for n in names])
        s_dy = np.array([np.hypot(sig[n], st["last_scan"]["sigma"][n]) for n in names])
        known = [j for j in range(len(AXES)) if du[j] != 0 and np.all(np.isfinite(Jg[:, j]))]
        blind = [AXES[j] for j in range(len(AXES)) if du[j] != 0 and j not in known]
        pred = Jg[:, known] @ du[known] if known else np.zeros(len(names))
        r_upd = dy - pred
        chi = float(np.sqrt(np.mean((r_upd / s_dy) ** 2)))
        pw, yw = pred / s_dy, dy / s_dy
        if pw @ pw > 0:                              # the seen change along the predicted one: ~1 fresh, ~0 stale
            t_proj, t_err = float(pw @ yw / (pw @ pw)), float(1.0 / np.sqrt(pw @ pw))
            print(f"last moves: seen / predicted change along the prediction {t_proj:.2f} +- {t_err:.2f}")
            if t_proj < 0.5 and t_err < 0.15 and not a.force_scan:
                die(f"this scan shows {t_proj:.2f} +- {t_err:.2f} of the change the last moves should make: was it taken "
                    "before the moves were typed? Take a new scan (or --force-scan if the moves really did little). "
                    "Nothing was saved.")
    if p is not None and p.get("applied") and st["last_scan"] is not None and not a.no_update:
        big = [j for j in known if abs(du[j]) >= MIN_UPDATE_UM]
        if blind:
            print(f"last step moved axes without a column ({' '.join(blind)}): no column update this time")
        elif big and chi > 1.5:                      # the response differs from the columns by more than the noise
            dm = du[big]
            dJ = BROYDEN * np.outer(r_upd, dm) / float(dm @ dm)
            for k, j in enumerate(big):
                x = AXES[j]
                ax = st["axes"][x]
                ax["column"] = dict(zip(names, (Jg[:, j] + dJ[:, k]).tolist()))
                ax["updates"] += 1
                ax["source"] = ax["source"].split(" + ")[0] + f" + {ax['updates']} update(s)"
                upd.append(x)
            Jg, src = gui_jacobian(st, names)
        print(f"last step: seen vs predicted change {chi:.1f} sigma rms"
              + (f"; columns updated: {' '.join(upd)}" if upd else ""))
    if a.objective == "return":
        r = np.array([vals[n] - ref["values"][n] for n in names])
        s = np.array([np.hypot(sig[n], ref["sigma"][n]) for n in names])
    else:
        r = np.array([vals[n] for n in names])
        s = np.array([sig[n] for n in names])
    chans = a.channels or (list(CH) if a.objective == "return" else ["y1", "y2"])
    sel = [i for i, n in enumerate(names) if (a.objective == "return" or n.endswith("_align")) and n[:2] in chans]
    axes = list(dict.fromkeys(a.axes or AXES))
    for x in axes:
        if x not in AXES:
            die(f"unknown axis {x}")
    use = [AXES.index(x) for x in axes if np.all(np.isfinite(Jg[:, AXES.index(x)]))]
    skipped = [x for x in axes if AXES.index(x) not in use]
    if not use:
        die("no usable axis: take a pair on the axes first")
    hold = [i for i in range(len(names)) if i not in sel] if a.objective == "overlap" else []
    spg = spacing_gui(st)
    tol = a.spacing_tol_um if a.spacing_tol_um is not None else (1.0 if a.objective == "overlap" else 0.0)
    extra = None
    if spg is not None and tol > 0:                  # the model's spacing change since the start, held near 0 (soft)
        k = np.nan_to_num(spg["spacing_um_per_mm"])
        now_um = np.array([(st["setpoints"][x] - st["setpoints_start"][x]) * 1e3 for x in AXES])
        extra = (k / tol, float(k @ now_um) / tol)
    du, notes, sv_kept, weak = solve_step(st, a, Jg, r, s, sel, use, hold, extra)
    move = {x: 0.0 for x in AXES}
    for k, j in enumerate(use):
        move[AXES[j]] = float(du[k])
    dq = Jg[:, use] @ du                             # predicted change of every quantity (um)
    rms0 = float(np.sqrt(np.mean(r[sel] ** 2)))
    rms1 = float(np.sqrt(np.mean((r[sel] + dq[sel]) ** 2)))
    chi0 = float(np.sqrt(np.mean((r[sel] / s[sel]) ** 2)))
    chi1 = float(np.sqrt(np.mean(((r[sel] + dq[sel]) / s[sel]) ** 2)))
    nkeep = int(sum(v >= a.rcond for v in sv_kept))
    st["last_scan"] = {"values": vals, "sigma": sig}
    st["pending"] = {"time": now_iso(), "objective": a.objective, "scan": sc["meta"]["file"], "proposed_um": move,
                     "setpoints_before": dict(st["setpoints"]), "applied": False}
    save_state(a.work, st)
    log(a.work, {"cmd": "step", "scan": sc["meta"], "objective": a.objective, "channels": chans, "axes": axes,
                 "gain": a.gain, "hold": a.hold, "miss_rms_um": rms0, "chi": chi0, "predicted_chi": chi1, "move_um": move,
                 "sources": src, "singular_values": sv_kept, "updated": upd})
    print(f"\n{a.objective} ({' '.join(chans)}): miss {rms0:.1f} um rms over {len(sel)} quantities ({chi0:.1f} sigma); "
          f"after this step (model) {rms1:.1f} um ({chi1:.1f} sigma); directions used {nkeep}")
    if a.objective == "overlap" and not a.channels:
        print("  (overlap uses y by default; --channels x1 x2 y1 y2 adds x, which the S2 x movers null mostly by changing "
              "BC20's R56" + (": the spacing hold below limits that)" if extra is not None else ")"))
    if hold:
        k = int(np.argmax(np.abs(dq[hold] / s[hold])))
        print(f"  largest predicted change outside the objective: {names[hold[k]]} {dq[hold[k]]:+.0f} um "
              f"({dq[hold[k]] / s[hold[k]]:+.1f} sigma); rms {np.sqrt(np.mean((dq[hold] / s[hold]) ** 2)):.1f} sigma")
    print(f"  singular values (relative) " + " ".join(f"{v:.2f}" for v in sv_kept)
          + (f"; weakest direction used: " + " ".join(f"{x} {v:+.2f}" for x, v in weak.items()) if weak else ""))
    if skipped:
        print(f"  not used (no pair yet): {' '.join(skipped)}")
    print("\nMOVE TABLE  (type into the sextupole GUI; this program writes no PV)")
    print(f"  {'axis':8s} {'GUI setpoint PV':22s} {'now mm':>8s} {'move um':>8s} {'new mm':>8s}  column")
    for x in AXES:
        if move[x] != 0:
            print(f"  {x:8s} {GUI_PV[x]:22s} {st['setpoints'][x]:+8.3f} {move[x]:+8.0f} "
                  f"{st['setpoints'][x] + move[x] * 1e-3:+8.3f}  {src[x]}")
    if not any(move.values()):
        print("  (no move)")
    for n in dict.fromkeys(notes):
        print("  NOTE: " + n)
    if spg is not None:
        u = np.array([move[x] for x in AXES])
        tot = np.array([(st["setpoints"][x] - st["setpoints_start"][x]) * 1e3 + move[x] for x in AXES])
        unk = [x for j, x in enumerate(AXES) if tot[j] != 0 and not np.isfinite(spg["spacing_um_per_mm"][j])]
        print(f"  model, at the pairs' scales: drive - witness spacing {np.nansum(spg['spacing_um_per_mm'] * u):+.1f} um and "
              f"drive sigma_z {np.nansum(spg['drive_sz_um_per_mm'] * u):+.1f} um this step; since the start "
              f"{np.nansum(spg['spacing_um_per_mm'] * tot):+.1f} / {np.nansum(spg['drive_sz_um_per_mm'] * tot):+.1f} um"
              + (f" (without {' '.join(unk)}: no pair)" if unk else "")
              + (f"; spacing change since the start held to ~{tol:g} um (soft)" if extra is not None else ""))
    print("then: applied --work ... (typed as proposed), applied --setpoints AXIS=MM ... (values typed), "
          "or applied --discard (nothing typed); take the next scan AFTER typing")


def cmd_applied(a):
    lk = lock(a.work)  # noqa: F841
    st = load_state(a.work)
    p = st["pending"]
    if p is None or p.get("applied"):
        die("no move table waiting to be marked")
    if a.discard:
        st["pending"] = None
        save_state(a.work, st)
        log(a.work, {"cmd": "applied", "discarded": True})
        print("move table discarded; setpoints unchanged")
        return
    prop = {x: st["setpoints"][x] + p["proposed_um"][x] * 1e-3 for x in AXES}
    if a.read_pvs:
        new = read_pvs()
    elif a.setpoints:
        typed = parse_setpoints(a.setpoints)
        missing = [x for x in AXES if p["proposed_um"][x] != 0 and x not in typed]
        if missing:
            die(f"--setpoints must list every axis of the move table; missing {' '.join(missing)}")
        new = dict(st["setpoints"])
        new.update(typed)
    else:
        new = prop
    print(f"  {'axis':8s} {'proposed mm':>12s} {'recorded mm':>12s} {'difference um':>14s}")
    differ = []
    for x in AXES:
        if p["proposed_um"][x] != 0 or abs(new[x] - st["setpoints"][x]) > 1e-9:
            print(f"  {x:8s} {prop[x]:+12.3f} {new[x]:+12.3f} {(new[x] - prop[x]) * 1e3:+14.0f}")
            if abs(new[x] - prop[x]) > TYPED_TOL_MM:
                differ.append(x)
    if differ and not a.confirm:
        die(f"the recorded setpoints of {' '.join(differ)} differ from the move table by > {TYPED_TOL_MM * 1e3:.0f} um "
            "(a typo, or different values typed on purpose?): check, then repeat with --confirm. Nothing was saved.")
    for w in check_limits(st, new):
        print("  WARNING: " + w)
    applied = {x: float(np.round((new[x] - st["setpoints"][x]) * 1e3)) for x in AXES}
    st["setpoints"], p["applied"], p["applied_um"], st["moved_at"] = new, True, applied, time.time()
    save_state(a.work, st)
    log(a.work, {"cmd": "applied", "applied_um": applied, "setpoints": new, "differ": differ})
    print("setpoints now (mm): " + "  ".join(f"{x} {new[x]:+.3f}" for x in AXES))
    if a.read_pvs:
        print("mover pots:")
        bad, unsure = pot_report(st, new, read_pots())
        if bad or unsure:
            print(f"WARNING: {' '.join(bad + unsure)} not at the setpoint yet: wait ~15 s for the movers BEFORE starting the "
                  "scan (a scan taken while a mover travels is wrong; step --check-pvs re-checks the pots)")
    print("take the next scan, then: step --work ... SCAN.h5")


def cmd_sync(a):
    lk = lock(a.work)  # noqa: F841
    st = load_state(a.work)
    sp = read_pvs() if a.read_pvs else parse_setpoints(a.setpoints)
    missing = [x for x in AXES if x not in sp]
    if missing:
        die(f"sync needs all 8 setpoints; missing {' '.join(missing)}")
    changed = {x: (sp[x] - st["setpoints"][x]) * 1e3 for x in AXES if abs(sp[x] - st["setpoints"][x]) > 1e-9}
    if st["pending"] is not None and not st["pending"].get("applied"):
        print("the unmarked move table is replaced by these setpoints")
    st["setpoints"], st["pending"], st["last_scan"] = sp, None, None      # no column update across a hand move
    st["moved_at"] = time.time()
    for w in check_limits(st, sp):
        print("  WARNING: " + w)
    if a.read_pvs:
        print("mover pots:")
        bad, unsure = pot_report(st, sp, read_pots())
        if bad or unsure:
            print(f"WARNING: {' '.join(bad + unsure)} not at the setpoint yet: wait ~15 s for the movers BEFORE starting the "
                  "scan")
    save_state(a.work, st)
    log(a.work, {"cmd": "sync", "setpoints": sp, "changed_um": changed})
    print("recorded (no column update across this): "
          + ("  ".join(f"{x} {v:+.0f} um" for x, v in changed.items()) or "no change"))


def cmd_status(a):
    st = load_state(a.work)
    print(f"work {st['work']}; response {st['response']['state']} at L1 {st['grid_point']['L1_deg']:.2f} / "
          f"L2 {st['grid_point']['L2_deg']:.2f} deg; limits {st['limits']}")
    if st["ref"]:
        r = st["ref"]
        print(f"reference: {[m['file'] for m in r['files']]}, cut {r['cut_GeV']:.3f} GeV, shift "
              f"{r['shift_GeV'] * 1e3:+.0f} MeV, r {r['align_r']:.3f}" + (" (POOR MATCH accepted)" if r.get("poor_match") else ""))
    print(f"  {'axis':8s} {'start mm':>9s} {'now mm':>9s} {'from start um':>14s}  sign  column")
    for x in AXES:
        ax = st["axes"][x]
        print(f"  {x:8s} {st['setpoints_start'][x]:+9.3f} {st['setpoints'][x]:+9.3f} "
              f"{(st['setpoints'][x] - st['setpoints_start'][x]) * 1e3:+14.0f}  {ax['sign']:+d}    {ax['source']}")
    p = st["pending"]
    if p and not p.get("applied"):
        print("move table NOT marked yet: " + " ".join(f"{x} {v:+.0f}" for x, v in p["proposed_um"].items() if v))
    back = [x for x in AXES if abs(st["setpoints"][x] - st["setpoints_start"][x]) > 0.0005]
    print("to go back to the start setpoints: "
          + ("  ".join(f"{x} {st['setpoints_start'][x]:+.3f}" for x in back) or "at start"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")                 # (required= needs Python 3.7)
    p = sub.add_parser("init")
    p.add_argument("--work", required=True)
    p.add_argument("--response", required=True)
    p.add_argument("--l1-deg", type=float, default=None, help="the model's L1 phase tonight (deg; the re-anchor prints it)")
    p.add_argument("--l2-deg", type=float, default=None, help="the model's L2 phase tonight (deg; the re-anchor prints it)")
    p.add_argument("--dl1", type=float, default=0.0, help="or: L1 phase - the response row's (deg)")
    p.add_argument("--dl2", type=float, default=0.0, help="or: L2 phase - the response row's (deg)")
    p.add_argument("--setpoints", nargs="+", metavar="AXIS=MM")
    p.add_argument("--read-pvs", action="store_true")
    p.add_argument("--trust-um", type=float, default=200.0, help="largest move per axis per step")
    p.add_argument("--max-excursion-mm", type=float, default=0.6, help="largest distance from the start setpoint")
    p.add_argument("--max-abs-mm", type=float, default=1.5, help="largest |setpoint|")
    p.add_argument("--no-time-check", action="store_true", help="scans without a readable timestamp attribute")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("ref")
    p.add_argument("--work", required=True)
    p.add_argument("files", nargs="+")
    p.add_argument("--cut-GeV", type=float, default=None)
    p.add_argument("--window-GeV", type=float, default=None, help="a fixed jaw window, if energy vs jaw is not linear")
    p.add_argument("--shift-MeV", type=float, default=None, help="pin the model's energy shift (default: fitted, +-150)")
    p.add_argument("--accept-poor-match", action="store_true")
    p = sub.add_parser("pair")
    p.add_argument("--work", required=True)
    p.add_argument("axis")
    p.add_argument("zero")
    p.add_argument("plus")
    p.add_argument("zero2")
    p.add_argument("minus")
    p.add_argument("--h-um", type=float, required=True, help="the GUI move of the pair (um)")
    p = sub.add_parser("step")
    p.add_argument("--work", required=True)
    p.add_argument("scan")
    p.add_argument("--objective", choices=["return", "overlap"], required=True)
    p.add_argument("--axes", nargs="+")
    p.add_argument("--channels", nargs="+", choices=list(CH), help="default: all for return, y1 y2 for overlap")
    p.add_argument("--gain", type=float, default=0.7)
    p.add_argument("--rcond", type=float, default=0.05)
    p.add_argument("--hold", type=float, default=0.3, help="overlap: weight per sigma holding the other quantities")
    p.add_argument("--no-update", action="store_true")
    p.add_argument("--check-pvs", action="store_true", help="refuse if the GUI setpoints differ from this tool's, or a "
                   "mover pot from its setpoint")
    p.add_argument("--pot-tol-mm", type=float, default=POT_TOL_MM, help="--check-pvs: pot - setpoint tolerance (mm), "
                   "less the pot's offset at init")
    p.add_argument("--spacing-tol-um", type=float, default=None, help="soft limit on the model's spacing change since the "
                   "start setpoints (um; default 1 for overlap, off for return; 0 = off)")
    p.add_argument("--force-scan", action="store_true", help="accept a scan that shows none of the last moves' change")
    p = sub.add_parser("applied")
    p.add_argument("--work", required=True)
    p.add_argument("--setpoints", nargs="+", metavar="AXIS=MM")
    p.add_argument("--read-pvs", action="store_true", help="record the GUI setpoints read back (not with --setpoints)")
    p.add_argument("--confirm", action="store_true", help="accept recorded values that differ from the move table")
    p.add_argument("--discard", action="store_true")
    p = sub.add_parser("sync")
    p.add_argument("--work", required=True)
    p.add_argument("--setpoints", nargs="+", metavar="AXIS=MM")
    p.add_argument("--read-pvs", action="store_true")
    p = sub.add_parser("status")
    p.add_argument("--work", required=True)
    a = ap.parse_args()
    if a.cmd is None:
        ap.print_help()
        sys.exit(2)
    if getattr(a, "read_pvs", False) and getattr(a, "setpoints", None):
        die("--read-pvs and --setpoints: give one of them")
    {"init": cmd_init, "ref": cmd_ref, "pair": cmd_pair, "step": cmd_step, "applied": cmd_applied, "sync": cmd_sync,
     "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
