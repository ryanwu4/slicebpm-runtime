"""Channel Access reads: the eight GUI setpoints, the eight mover pots, and the 12-03 fit point's PVs. The only module
that talks to the machine, and it only reads (pyepics caget)."""
import time

import numpy as np

from .config import AXES, BEAM_READ_PAUSE_S, BEAM_READS, POT_TOL_MM
from .pvs import FIT_POINT_BEAM, FIT_POINT_MAGNETS, FIT_POINT_SLOW, GUI_PV, POT_PV
from .util import die


def pyepics_version():
    try:
        import epics
    except ImportError:
        return None
    return epics.__version__


def read_pvs():
    try:
        import epics
    except ImportError:
        die("read_pvs / check_pvs need pyepics")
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


def read_fit_point(reads=BEAM_READS, pause_s=BEAM_READ_PAUSE_S):
    """The fit point's PVs now: magnets and slow PVs read once; beam PVs (BSA, at beam rate) the median of `reads` reads
    `pause_s` apart, a PV that does not answer the first read is not read again. None for no answer."""
    try:
        import epics
    except ImportError:
        die("machine needs pyepics")

    def get(pv):
        v = epics.caget(pv, timeout=3.0)
        try:
            return None if v is None else float(v)
        except (TypeError, ValueError):
            return None
    now = {pv: get(pv) for pv in (*FIT_POINT_MAGNETS, *FIT_POINT_SLOW)}
    beam = {pv: [] for pv in FIT_POINT_BEAM}
    for i in range(reads):
        if i:
            time.sleep(pause_s)
        for pv, vals in beam.items():
            if i == 0 or vals:
                v = get(pv)
                if v is not None:
                    vals.append(v)
    now.update({pv: float(np.median(vals)) if vals else None for pv, vals in beam.items()})
    return now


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
