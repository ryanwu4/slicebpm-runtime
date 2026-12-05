"""step: the column update from the last moves, the move table for the objective (return or overlap), the predicted
changes, and the checks before it (pending table, GUI setpoints, mover pots, stale scan)."""
import numpy as np

from .config import AXES, BROYDEN, CH, MIN_UPDATE_UM
from .machine import pot_report, read_pots, read_pvs
from .measure import ip_offsets, ip_text, poor_note, scan_quantities
from .model import gui_jacobian, spacing_gui
from .pvs import GUI_PV
from .scans import check_setpoints, register_scans
from .solve import solve_step
from .state import load_state, log, save_state
from .util import die, now_iso


def cmd_step(a):
    st = load_state(a.work)
    ref = st["ref"]
    if ref is None:
        die("no reference: run ref first")
    p = st["pending"]
    if p is not None and not p.get("applied"):
        die("the last move table is not marked: run applied() (typed as proposed), applied(setpoints={...}) (the values "
            "typed) or applied(discard=True) (nothing typed)")
    if a.check_pvs:
        gui = read_pvs()
        off = {x: gui[x] - st["setpoints"][x] for x in AXES if abs(gui[x] - st["setpoints"][x]) > 0.001}
        if off:
            die("the GUI setpoints differ from this tool's: " + " ".join(f"{x} {v * 1e3:+.0f} um" for x, v in off.items())
                + " (sync(read_pvs=True) if they were moved by hand)")
        print("mover pots:")
        bad, unsure = pot_report(st, gui, read_pots(), a.pot_tol_mm)
        if unsure:
            print(f"WARNING: {' '.join(unsure)}: pot - setpoint > {a.pot_tol_mm * 1e3:.0f} um, but no pot offset was read at init "
                  "(init(read_pvs=True) records it): not judged")
        if bad:
            die(f"the pots of {' '.join(bad)} are more than {a.pot_tol_mm * 1e3:.0f} um from their setpoints (less their offset "
                "at init): a mover still moving, so this scan may have been taken before it arrived (wait for the pots, "
                "then take a NEW scan; this one was not used), or one that did not move (check it in the GUI). A stopped "
                "mover can sit up to ~0.1 mm off; pot_tol_mm loosens the check. Nothing was saved.")
    vals, sig, sc = scan_quantities(st, a.scan)
    register_scans(st, [sc], "step")
    check_setpoints(sc["meta"], st["setpoints"], "the tool's record")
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
                    "before the moves were typed? Take a new scan (or force_scan=True if the moves really did little). "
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
    ip = ip_offsets(ref, sc)                         # before the save: an error here leaves no unprinted table
    save_state(a.work, st)
    log(a.work, {"cmd": "step", "scan": sc["meta"], "objective": a.objective, "channels": chans, "axes": axes,
                 "gain": a.gain, "hold": a.hold, "miss_rms_um": rms0, "chi": chi0, "predicted_chi": chi1, "move_um": move,
                 "sources": src, "singular_values": sv_kept, "updated": upd, "ip_witness_minus_drive": ip})
    print(f"\n{a.objective} ({' '.join(chans)}): miss {rms0:.1f} um rms over {len(sel)} quantities ({chi0:.1f} sigma); "
          f"after this step (model) {rms1:.1f} um ({chi1:.1f} sigma); directions used {nkeep}")
    print(ip_text(ip))
    if a.objective == "overlap" and not a.channels:
        print("  (overlap uses y by default; channels=['x1', 'x2', 'y1', 'y2'] adds x, which the S2 x movers null mostly by changing "
              "BC20's R56" + (": the spacing hold below limits that)" if extra is not None else ")"))
    if hold:
        k = int(np.argmax(np.abs(dq[hold] / s[hold])))
        print(f"  largest predicted change outside the objective: {names[hold[k]]} {dq[hold[k]]:+.0f} um "
              f"({dq[hold[k]] / s[hold[k]]:+.1f} sigma); rms {np.sqrt(np.mean((dq[hold] / s[hold]) ** 2)):.1f} sigma")
    print("  singular values (relative) " + " ".join(f"{v:.2f}" for v in sv_kept)
          + ("; weakest direction used: " + " ".join(f"{x} {v:+.2f}" for x, v in weak.items()) if weak else ""))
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
    print("then: applied() (typed as proposed), applied(setpoints={...}) (the values typed) or applied(discard=True) "
          "(nothing typed); take the next scan AFTER applied")
    return {"objective": a.objective, "scan": sc["meta"]["file"], "names": names, "selected": [names[i] for i in sel],
            "measured": vals, "sigma": sig, "reference": ref["values"], "predicted_change": dict(zip(names, dq.tolist())),
            "move_um": move, "slice_edges_GeV": ref["slice_edges_GeV"], "cut_GeV": ref["cut_GeV"]}
