"""Measured quantities on the reference's slices: the drive / witness cut, the energy slices, the per-shot noise about
the energy trend, and the values and noise of x / y per slice and of drive - witness per channel."""
import numpy as np

from .config import CH, MIN_SLICE_SHOTS, NOISE_FLOOR_UM
from .scans import check_against_ref, read_scan
from .util import die


def windows(ref, sc):
    """Each shot's jaw window in energy (GeV): its gap x the reference's energy-per-jaw slope (or a fixed width)."""
    if ref["window_fixed_GeV"] is not None:
        return np.full(len(sc["E"]), ref["window_fixed_GeV"])
    return np.abs(ref["jaw_GeV_per_mm"]) * sc["gap"]


def groups(ref, E):
    """(name, shot mask): the NSLICE energy slices of the reference, then drive / witness (either side of the cut),
    all within the reference's slice range."""
    ed = np.asarray(ref["slice_edges_GeV"])
    inr = (E >= ed[0]) & (E < ed[-1])
    for k in range(len(ed) - 1):
        yield f"[{k}]", (E >= ed[k]) & (E < ed[k + 1])
    yield "_drive", inr & (E >= ref["cut_GeV"])
    yield "_witness", inr & (E < ref["cut_GeV"])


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
