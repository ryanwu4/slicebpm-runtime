"""The model side: the response file's bins lined up with a scan (energy shift), the model's values and Jacobian on the
reference's slices, the columns per um of GUI setpoint, and the model's spacing change per um of GUI setpoint."""
import numpy as np

from .config import AXES, CH, SHIFT_MAX_GEV, SPACING_SENS, WITNESS_SHARE_MIN
from .measure import groups, windows
from .util import die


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
