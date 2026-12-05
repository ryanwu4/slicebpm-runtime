"""pair: one axis's column from four scans (0, +h, 0, -h), fitted as c x the model column."""
import numpy as np

from .config import AXES, C_SIGNIF, CHI2_SHAPE
from .measure import poor_note, scan_quantities
from .scans import check_setpoints, register_scans
from .state import load_state, log, save_state
from .util import die, now_iso


def cmd_pair(a):
    st = load_state(a.work)
    if st["pending"] is not None and not st["pending"].get("applied"):
        die("a move table is not marked: run applied() (or applied(discard=True)) first")
    if a.axis not in AXES:
        die(f"unknown axis {a.axis}")
    files = [a.zero, a.plus, a.zero2, a.minus]
    q = [scan_quantities(st, f) for f in files]
    if len({qq[2]["meta"]["sha"] for qq in q}) < 4:
        die("the four pair files are not four different scans")
    register_scans(st, [qq[2] for qq in q], f"pair {a.axis}")
    for role, off, qq in zip(("0", "+h", "0", "-h"), (0.0, a.h_um, 0.0, -a.h_um), q):
        want = dict(st["setpoints"], **{a.axis: st["setpoints"][a.axis] + off * 1e-3})
        check_setpoints(qq[2]["meta"], want, f"{a.axis} at its setpoint {role}")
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
    return {"axis": a.axis, "h_um": a.h_um, "names": names, "column": dict(zip(names, col.tolist())),
            "sigma": dict(zip(names, sig.tolist())), "model_column": dict(zip(names, (c * model).tolist())), "c": c,
            "c_err": c_err, "chi2_shape": chi2, "counts": bool(abs(c) >= C_SIGNIF * c_err), "source": ax["source"],
            "slice_edges_GeV": st["ref"]["slice_edges_GeV"], "cut_GeV": st["ref"]["cut_GeV"]}
