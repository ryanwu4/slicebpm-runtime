"""Channel Access reads: the eight GUI setpoints and the eight mover pots. The only module that talks to the machine,
and it only reads (pyepics caget)."""
from .config import AXES, POT_TOL_MM
from .pvs import GUI_PV, POT_PV
from .util import die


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
