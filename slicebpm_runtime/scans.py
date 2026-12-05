"""pySliceBPM scan files: reading the valid shots, the bookkeeping that uses each scan once and in time order, and the
checks of a scan against the reference (Q0D, BC20 energy feedback, jaw gap, transmission)."""
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .config import AXES, CH, GAP_NOTE_MM, GAP_SET_TOL_MM, MIN_SHOTS, SCAN_ROOT, TRANS_DROP, TYPED_TOL_MM
from .pvs import GUI_PV
from .util import die, norm_state, now_iso, parse_time, sha, text

try:
    import h5py
except ImportError:                                  # facet-srv01's python3 has it (ACR anaconda python3_rhel7_env)
    h5py = None

# pySliceBPM's continuous scans: pySliceBPM_00002_cont_2026-12-03-105753.h5, with -microseconds added when two would
# share a name (slice_bpm._make_save_path); step scans (_step_) have another layout and are not read here
SCAN_NAME = re.compile(r"^pySliceBPM_\d+_cont_(\d{4}-\d{2}-\d{2}-\d{6})(-\d{6})?\.h5$")
NUM_PAR_TO_NC = 1.602e-10                            # pySliceBPM's TMIT -> nC (its analyzed/charge)


def newest_scans(n, root=SCAN_ROOT, now=None):
    """The n newest pySliceBPM files in today's and yesterday's folders under root, oldest first (the order taken),
    by the time in their names (when pySliceBPM saved them); each printed with its age, so the operator sees which
    files a call will use."""
    now = now or datetime.now()
    found = []
    for day in (now - timedelta(days=1), now):
        for p in (Path(root) / f"{day:%Y}" / f"{day:%Y-%m}" / f"{day:%Y-%m-%d}").glob("pySliceBPM_*.h5"):
            m = SCAN_NAME.match(p.name)
            if m:
                t = datetime.strptime(m.group(1), "%Y-%m-%d-%H%M%S")
                found.append((t.replace(microsecond=int((m.group(2) or "-0")[1:])), p))
    if len(found) < n:
        die(f"{len(found)} pySliceBPM file(s) under {root} for today and yesterday, not the {n} asked for")
    picked = sorted(found)[-n:]
    for t, p in picked:
        print(f"  {p.name}  (saved {(now - t).total_seconds() / 60:.1f} min ago)")
    return [p for _, p in picked]


def scan_time(m, st):
    """A scan's start in epoch seconds: raw t_start, else its end timestamp (refused unless init(no_time_check=True))."""
    if np.isfinite(m.get("t_start", np.nan)):
        return float(m["t_start"])
    t = parse_time(m["timestamp"])
    if t is None:
        if st.get("no_time_check"):
            return None
        die(f"{m['file']}: no t_start and no readable timestamp (init(no_time_check=True) turns the time checks off)")
    return t.timestamp()


def analyzed_rows(raw_e, raw_q, e, q):
    """The raw shot of each row of analyzed/. pySliceBPM saves only the shots its filters keep under analyzed/ (in raw
    order) and every shot under raw/, so the rows are a subsequence of the raw shots: matched in order on energy
    (pySliceBPM's E0 + E_SLOPE x BPM 2445 x) and, when saved, charge (TMIT 2445). A shot with no BPM 2445 x has no
    energy in either (NaN; the GUI's version of 12-04 keeps such shots); it lines up on charge alone and is dropped
    later with the other non-finite shots. None if they do not line up."""
    def same_e(a, b):
        return abs(a - b) <= 1e-9 or (np.isnan(a) and np.isnan(b))
    idx, i = [], 0
    for j in range(len(e)):
        while i < len(raw_e) and not (same_e(raw_e[i], e[j]) and (q is None or abs(raw_q[i] - q[j]) <= 1e-9 * abs(q[j]))):
            i += 1
        if i == len(raw_e):
            return None
        idx.append(i)
        i += 1
    return np.array(idx, int)


def _number(v):
    try:
        v = float(v)
    except (TypeError, ValueError):                  # pySliceBPM writes 'None' for a PV that did not answer
        return None
    return v if np.isfinite(v) else None


def recorded_settings(ms):
    """The sextupole settings pySliceBPM records with each scan since 12-04 (machine_state, read at the end of the
    sweep): the 8 mover setpoints {axis: mm} and the 4 strengths' readbacks {supply: kG}; None when absent."""
    sp = {a: _number(ms.get(f"sext_mover:{GUI_PV[a]}")) for a in AXES}
    bact = {k.split(":", 1)[1]: _number(v) for k, v in ms.items() if k.startswith("sext_bact:")}
    return ({a: v for a, v in sp.items() if v is not None} or None,
            {k: v for k, v in bact.items() if v is not None} or None)


def gap_set(ms):
    """The jaw gap pySliceBPM set for a scan (mm): right - left jaw setpoint in its machine_state; None if absent."""
    left, right = _number(ms.get("left_jaw_set")), _number(ms.get("right_jaw_set"))
    return None if left is None or right is None else right - left


def gap_set_of_file(path):
    """gap_set of a scan file; None if the file or its record is missing."""
    if h5py is None or not Path(path).is_file():
        return None
    with h5py.File(path, "r") as f:
        return gap_set(dict(f["machine_state"].attrs) if "machine_state" in f else {})


def check_setpoints(meta, expected, what):
    """Refuse a scan whose recorded mover setpoints differ from expected by more than TYPED_TOL_MM: taken before the
    move table was typed, a pair file out of place, or a mover moved by hand. A scan that records none (the pySliceBPM
    GUI, or Yiheng's notebooks before 12-04) is noted, not checked."""
    rec = meta.get("setpoints")
    name = Path(meta["file"]).name
    if not rec:
        print(f"  NOTE: {name} records no mover setpoints (the pySliceBPM GUI, or its notebooks before 12-04): "
              "not checked; make sure no mover moved since the last applied()")
        return
    bad = {a: (v, expected[a]) for a, v in rec.items() if abs(v - expected[a]) > TYPED_TOL_MM}
    if bad:
        die(f"{name} was taken with mover setpoints other than {what}: "
            + ", ".join(f"{a} {r:+.3f} mm in the scan, {e:+.3f} expected" for a, (r, e) in bad.items())
            + " (a scan from before the table was typed? a file out of place? a mover moved by hand: sync). "
            "Nothing was saved.")


def read_scan(path):
    """Valid shots of one pySliceBPM scan: energy (GeV), charge weight (TMIT 2445), x / y at 3156 / 3218 (um), jaw; the
    file's transport matrix (BPM 3156 -> 3218) and z_target (m) for the IP offsets (None / NaN if absent)."""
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
            cols = {k: np.asarray(raw[k][()], float) for k in ("X_2445", "TMIT_2445", "TMIT_3218", *CH.values())}
            e = np.asarray(f["analyzed/energy"][()], float)
            jl, jr = np.asarray(f["analyzed/jaw_left"][()], float), np.asarray(f["analyzed/jaw_right"][()], float)
            q_an = np.asarray(f["analyzed/charge"][()], float) if "charge" in f["analyzed"] else None
        except KeyError as exc:
            die(f"{path}: missing dataset {exc}")
        e0, e_slope = float(f.attrs.get("E0_GeV", np.nan)), float(f.attrs.get("E_SLOPE_GeV_mm", np.nan))
        ms = dict(f["machine_state"].attrs) if "machine_state" in f else {}
        q0d = float(f.attrs.get("Q0D_B", np.nan))
        M = np.asarray(f["transport_matrix"][()], float) if "transport_matrix" in f else None    # BPM 3156 -> 3218
        cfg = dict(f["config"].attrs) if "config" in f else {}
        try:                                                            # z_target may be a name ('IPWS1'); pySliceBPM
            z_target = float(text(cfg.get("z_target_m", cfg.get("z_target", "nan"))))   # stores the number too
        except (TypeError, ValueError):                                 # neither a number: no IP offsets; the scan reads
            z_target = np.nan
        t0 = float(raw.parent.attrs.get("t_start", np.nan)) if "raw" in f else np.nan
        setpoints, sext_bact = recorded_settings(ms)
        meta = {"file": str(path.resolve()), "timestamp": text(f.attrs.get("timestamp", "")), "sha": sha(path),
                "setpoints": setpoints, "sext_bact": sext_bact,
                "Q0D_B": q0d, "Q0D_source": text(f.attrs.get("Q0D_source", "")),
                "bc20_efb": norm_state(ms.get("bc20_efb", "")), "n_shots": int(len(e)), "t_start": t0,
                "gap_set_mm": gap_set(ms)}
    if not np.isfinite(q0d):
        die(f"{path}: no Q0D_B attribute (the Q0D check needs it)")
    n = min(len(v) for v in cols.values())                              # as pySliceBPM: the shortest raw array
    cols = {k: v[:n] for k, v in cols.items()}
    if np.isfinite(e0) and np.isfinite(e_slope):
        rows = analyzed_rows(e0 + e_slope * cols["X_2445"], cols["TMIT_2445"] * NUM_PAR_TO_NC, e, q_an)
        if rows is None:
            die(f"{path}: the shots under analyzed/ do not line up with raw/ (energy, charge)")
        cols = {k: v[rows] for k, v in cols.items()}
        meta["n_dropped_by_pySliceBPM"] = int(n - len(rows))
    elif len(e) != n:
        die(f"{path}: analyzed/ has {len(e)} shots, raw/ {n}, and no E0_GeV / E_SLOPE_GeV_mm to line them up")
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
    sc = {"E": e[ok], "q": q[ok], "jaw": 0.5 * (jl + jr)[ok], "gap": (jr - jl)[ok], "meta": meta, "M": M,
          "z_target": z_target}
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
                    f"({datetime.fromtimestamp(changed).isoformat(timespec='seconds')}): type the moves, run applied(), then scan")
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
    for k, v in (ref.get("sext_bact") or {}).items():
        now = (m.get("sext_bact") or {}).get(k)
        if now is not None and abs(now - v) > 1e-3 * abs(v):
            die(f"{m['file']}: sextupole supply {k} reads {now:.1f}, the reference's {v:.1f}: the model columns no "
                "longer apply; take a new reference (ref) after deciding with Ryan")
    # The jaw setting decides the window; the measured gap wanders on its own during the sweep (12-04: 0.15-0.27 mm
    # at one 0.3 mm setting), so it is compared only when a scan records no setting.
    gap = float(np.median(sc["gap"]))
    set_ref = ref.get("gap_set_mm")
    if set_ref is None and ref.get("files"):           # a reference made before this check: its first scan's record
        set_ref = gap_set_of_file(ref["files"][0]["file"])
    set_now = m.get("gap_set_mm")
    if set_ref is not None and set_now is not None:
        if abs(set_now - set_ref) > GAP_SET_TOL_MM:
            die(f"{m['file']}: jaw gap set to {set_now:.3f} mm, the reference's {set_ref:.3f}: the jaw settings "
                "changed; take a new reference (ref)")
        if abs(gap - ref["gap_mm"]) > GAP_NOTE_MM:
            print(f"  NOTE: {Path(m['file']).name}: measured median jaw gap {gap:.3f} mm (reference {ref['gap_mm']:.3f}) "
                  f"at the same setting ({set_now:.3f} mm): the jaws' gap wanders during the sweep; not refused")
    elif abs(gap - ref["gap_mm"]) > 0.03:
        die(f"{m['file']}: median jaw gap {gap:.3f} mm differs from the reference's {ref['gap_mm']:.3f}: "
            "take a new reference (ref)")
