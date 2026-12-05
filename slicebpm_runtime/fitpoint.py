"""The 12-03 fit point's machine PVs: the reference made off-site from the fit's step records, and the comparison with
values read now, by the rule of the re-anchor's set-up check (xtcav-gpsr-tuning stageG_d1203_targets.setup_warnings)."""
import json
from pathlib import Path

from .pvs import FIT_POINT_BEAM, FIT_POINT_MAGNETS, FIT_POINT_SLOW
from .util import die

DESCRIPTION = {**FIT_POINT_MAGNETS, **FIT_POINT_SLOW, **FIT_POINT_BEAM}


def load_reference(path):
    try:
        ref = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        die(f"{path}: {exc}")
    if ref.get("schema") != "fit_point_pvs/1":
        die(f"{path}: not a fit_point_pvs/1 file")
    return ref


def reading(v):
    """A value as the step records keep it: None for no answer or a sentinel (station off: <= -9999, or -800)."""
    return None if v is None or v <= -9999 or v == -800 else v


def compare(ref, now):
    """One row per PV, in pvs.py's order: (PV, value now, 12-03 median, tolerance, flag). The flag is "" when within
    the tolerance, "OFF" outside it, "no reading now" or "no reading on 12-03" (e.g. a station back on)."""
    rows = []
    for pv in [*DESCRIPTION, *sorted(set(ref["pvs"]) - set(DESCRIPTION))]:
        r, v = ref["pvs"].get(pv), reading(now.get(pv))
        if r is None:
            flag = "" if v is None else "no reading on 12-03"
        elif v is None:
            flag = "no reading now"
        else:
            flag = "OFF" if abs(v - r["median"]) > r["tol"] else ""
        rows.append((pv, v, None if r is None else r["median"], None if r is None else r["tol"], flag))
    return rows


def fit_point_text(ref, rows, show_all=False):
    """The flagged rows (all with show_all) as a table, under a line saying what they were compared with."""
    def num(v):
        return "-" if v is None else f"{v:+.6g}"
    flagged = [r for r in rows if r[4]]
    out = [f"machine against the 12-03 fit point ({ref['records']}, {ref['n_steps']} steps): {len(flagged)} of "
           f"{len(rows)} PVs flagged (outside max(0.1 %, 12-03's 5-95 % spread); mover setpoints and pots are flagged "
           "once this block has moved them)",
           f"  {'PV':32s} {'now':>13s} {'12-03':>13s} {'tolerance':>10s} {'off/tol':>8s}  flag  what"]
    for pv, v, m, tol, flag in (rows if show_all else flagged):
        z = f"{(v - m) / tol:+8.1f}" if v is not None and m is not None else f"{'':8s}"
        t = "-" if tol is None else f"{tol:.2g}"
        out.append(f"  {pv:32s} {num(v):>13s} {num(m):>13s} {t:>10s} {z}  {flag or 'ok'}  {DESCRIPTION.get(pv, '')}")
    return "\n".join(out)
