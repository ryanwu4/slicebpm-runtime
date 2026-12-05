"""The step: damped least squares on the objective's rows, soft hold rows, the trust region and the mover limits."""
import numpy as np

from .config import AXES


def solve_step(st, a, Jg, r, s, sel, use, hold, extra=None):
    """Damped LSQ on the rows sel (miss r, noise s) over the usable axes, plus soft rows that hold the quantities in
    `hold` at their present values (weight a.hold per sigma) and the extra rows (row per um of GUI move, present value;
    both already weighted; target 0); whole step scaled to the trust, an axis that would pass its limits held there
    and the others re-solved."""
    lim = st["limits"]
    rows = [Jg[np.ix_(sel, use)] / s[sel, None], a.hold * Jg[np.ix_(hold, use)] / s[hold, None]]
    bs = [r[sel] / s[sel], np.zeros(len(hold))]
    if extra is not None:
        rows.append(np.atleast_2d(extra[0])[:, use])
        bs.append(np.atleast_1d(extra[1]))
    A, b = np.vstack(rows), np.concatenate(bs)
    lo_um, hi_um = [], []                            # this step's room per axis: excursion and absolute limits
    for j in use:
        x = AXES[j]
        now, start = st["setpoints"][x], st["setpoints_start"][x]
        lo_um.append(min(0.0, (max(start - lim["excursion_mm"], -lim["abs_mm"]) - now) * 1e3))
        hi_um.append(max(0.0, (min(start + lim["excursion_mm"], lim["abs_mm"]) - now) * 1e3))
    du, held, notes, sv_kept, weak = np.zeros(len(use)), {}, [], [], None
    for _ in range(len(use) + 1):
        free = [k for k in range(len(use)) if k not in held]
        if not free:
            break
        bb = b + A[:, list(held)] @ np.array(list(held.values())) if held else b
        U, sv, Vt = np.linalg.svd(A[:, free], full_matrices=False)
        keep = sv >= a.rcond * sv[0]
        sv_kept = (sv / sv[0]).tolist()
        k_w = int(np.nonzero(keep)[0][-1])
        weak = {AXES[use[free[i]]]: float(Vt[k_w, i]) for i in range(len(free)) if abs(Vt[k_w, i]) > 0.3}
        d = -(Vt[keep].T @ ((U[:, keep].T @ bb) / sv[keep])) * a.gain
        d *= min(1.0, lim["trust_um"] / max(np.abs(d).max(), 1e-12))     # whole step scaled, direction kept
        out = [k for k, v in zip(free, d) if v < lo_um[k] - 1e-9 or v > hi_um[k] + 1e-9]
        du[free] = d
        if not out:
            break
        for k in out:
            held[k] = float(np.clip(du[k], lo_um[k], hi_um[k]))
            notes.append(f"{AXES[use[k]]} held at its limit (excursion {lim['excursion_mm']} mm from start, "
                         f"|setpoint| {lim['abs_mm']} mm); the other axes re-solved")
    for k, v in held.items():
        du[k] = v
    return np.round(du), notes, sv_kept, weak
