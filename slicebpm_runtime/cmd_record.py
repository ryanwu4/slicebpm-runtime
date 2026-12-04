"""Commands that record what was done: applied (the move table typed, or discarded), sync (setpoints moved by hand)
and status."""
import time

import numpy as np

from .config import AXES, TYPED_TOL_MM
from .machine import pot_report, read_pots, read_pvs
from .state import check_limits, load_state, lock, log, parse_setpoints, save_state
from .util import die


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
