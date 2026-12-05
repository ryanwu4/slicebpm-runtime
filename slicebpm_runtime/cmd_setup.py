"""Commands that start a block: init (the work folder, response grid point, start setpoints, pot offsets) and ref
(the reference scan: cut, slices, noise, the model lined up, columns rebuilt)."""
import json
from pathlib import Path

import numpy as np

from .config import AXES, CH, EDGE_Q, GAP_SET_TOL_MM, MODEL_AXIS, NSLICE, POT_TOL_MM, SPACING_SENS, WITNESS_SHARE_MIN
from .machine import pot_report, read_pots, read_pvs
from .measure import auto_cut, ip_offsets, ip_text, measured_quantities, text_profile, trend_fit, windows
from .model import align_energy, model_quantities
from .scans import check_setpoints, read_scan, register_scans
from .state import load_state, log, parse_setpoints, save_state
from .util import die, now_iso, sha


def cmd_init(a):
    work = Path(a.work).resolve()
    if (work / "state.json").exists() and not a.force:
        die(f"{work}/state.json exists (a block in progress); use a new work folder, or force=True")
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
        die(f"setpoints missing for {' '.join(missing)} (give all 8, mm as in the GUI, or read_pvs=True)")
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
                  "moving: if moving, wait and init again with force=True)")
    if st["response"]["state"] not in SPACING_SENS:
        print(f"NOTE: no spacing sensitivity for response state {st['response']['state']}: no spacing prediction or hold")


def cmd_ref(a):
    st = load_state(a.work)
    if st["pending"] is not None and not st["pending"].get("applied"):
        die("a move table is not marked: run applied() (or applied(discard=True)) first")
    scans = [read_scan(f) for f in a.files]
    for s in scans[1:]:
        if abs(s["meta"]["Q0D_B"] - scans[0]["meta"]["Q0D_B"]) > 1e-3 * abs(scans[0]["meta"]["Q0D_B"]):
            die("Q0D differs between the reference scans")
        if s["meta"]["bc20_efb"] != scans[0]["meta"]["bc20_efb"]:
            die("the BC20 energy feedback state differs between the reference scans")
        g0, g = scans[0]["meta"]["gap_set_mm"], s["meta"]["gap_set_mm"]
        if g0 is not None and g is not None and abs(g - g0) > GAP_SET_TOL_MM:
            die("the jaw gap setting differs between the reference scans")
    if len({s["meta"]["sha"] for s in scans}) < len(scans):
        die("the same scan is given twice")
    register_scans(st, scans, "ref")
    for s in scans:
        check_setpoints(s["meta"], st["setpoints"], "the tool's record")
    sc = {k: np.concatenate([s[k] for s in scans]) for k in ("E", "q", "jaw", "gap", *CH)}
    sc["M"], sc["z_target"] = scans[0]["M"], scans[0]["z_target"]          # for the IP offsets
    c = np.polyfit(sc["jaw"], sc["E"], 1)
    r_jaw = float(np.corrcoef(sc["jaw"], sc["E"])[0, 1])
    e_jit = float(np.std(sc["E"] - np.polyval(c, sc["jaw"])))
    if abs(r_jaw) < 0.9 and a.window_GeV is None:
        die(f"energy vs jaw position is not linear (r {r_jaw:+.3f}): give window_GeV")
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
           "bc20_efb": scans[0]["meta"]["bc20_efb"], "sext_bact": scans[0]["meta"]["sext_bact"],
           "gap_set_mm": scans[0]["meta"]["gap_set_mm"],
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
    ref["ip_witness_minus_drive"] = ip_offsets(ref, sc)
    print(ip_text(ref["ip_witness_minus_drive"]))
    if poor and not (a.accept_poor_match or a.shift_MeV is not None):
        die("POOR MATCH between the model's charge profile and this scan (needs r >= 0.8, witness centres within 15 MeV, "
            "model witness share >= 80 %): check the scan range, the cut and the re-anchor; shift_MeV pins the shift, "
            "accept_poor_match=True keeps it (the model columns are then less trustworthy). Nothing was saved.")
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
