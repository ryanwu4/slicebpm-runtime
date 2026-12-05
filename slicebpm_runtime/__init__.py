"""Sextupole-mover corrections from slice-BPM scans, run on facet-srv01 during the 12-04 slice-BPM block from the console
notebook (console.ipynb), which calls the functions in block.py. Needs Python >= 3.6, numpy and h5py (pyepics for the
reads; matplotlib for figures.py).

Reads pySliceBPM scans (schema 2) and a model response file made off-site (stageG_slicebpm_response.py: the surrogate's
beam at BPMs 3156 / 3218 per fine energy bin, and its change per um of each mover), and prints a move table for the
operator to type into the sextupole GUI. Nothing here writes a PV: read_pvs / check_pvs only read the 8 GUI setpoints
and their pots, and machine() reads the 12-03 fit point's magnets, slow and beam PVs. Scan files are opened read-only;
everything this writes goes in the work folder (state.json, log.jsonl).

Quantities (fixed by the reference scan for the block): x and y at both BPMs (x1 y1 = 3156, x2 y2 = 3218) in NSLICE
equal-charge energy slices of the reference scan (2 % to 98 % of its charge; slices narrower than the jaw window
or 3 x the shot energy jitter merged), and drive - witness per channel (shots
above minus below the energy cut, within the same range). Model values on the same slices: the response file's bins,
lined up with the reference's charge profile (an energy shift, anchored on the model's witness) and averaged over each
shot's jaw window, so model and measurement share the slices whatever the energy calibration.

Columns are per um of GUI setpoint. A model column needs its axis's GUI -> model sign, which no measurement has settled
yet, so an axis is usable once a pair (0, +h, 0, -h, in that order) has been taken on it: the pair's column is fitted as
c x the model column; c (sign and size) counts when |c| >= 3 x its error; the model's shape is kept if the residual
chi2 per quantity <= 2, else the measured column is used. After each applied step the next scan updates the columns of
the axes moved >= 50 um (damped Broyden; every other known move subtracted first), unless no_update. A step is
scaled down as a whole to the per-step trust; an axis that would pass its excursion or absolute limit is held there
and the others re-solved.

Bookkeeping guards: every scan is used once (sha256). Times are the scans' start (raw t_start, epoch seconds): a step's
scan must start after the last applied() / sync() (so: type the moves, run applied(), THEN scan) and after the scans used
before; a pair's four scans must be in time order and start after the last applied() / sync(). A step also refuses a
scan whose change along the predicted change of the last moves is < 0.5 of it when that is measured to +-0.15 (taken
before the moves were typed?). ref / pair / step refuse while a move table is not marked (applied() /
applied(discard=True)); sync() records setpoints moved by hand; applied(setpoints=...) must list every proposed axis and
match the proposal within 5 um unless confirm=True. One call at a time per work folder (a lock).

Overlap: the drive - witness quantities of the chosen channels (default y1 y2) go to zero while every other quantity is
held near its present value by soft rows of weight hold (default 0.3 per sigma); the move table prints the largest
predicted change outside the objective.

Added 12-04 from Sergei Kladov's 11-19 BC20 tuning: (A) check_pvs / read_pvs also read each mover's pot (setpoint PV
+ 2; the LVDT is unusable): step(check_pvs=True) refuses while a pot is > 0.1 mm from its setpoint (less its offset at
init: a slipped pot), applied / sync warn; (B) per move table the model's change of the drive - witness spacing and
drive sigma_z (x offsets in S2EL / S2ER change BC20's R56), at the pairs' scales, this step and since the start;
overlap holds the spacing change since the start softly (spacing_tol_um, default 1 um); (C) each scan's transmission
TMIT 3218 / 2445 against the reference's, with a warning below 95 %.
"""
import hashlib
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")                  # a shared control-room server: keep numpy to 2 threads


def code_sha256():
    """sha256 over the package's .py files (name and content, in name order): the same on every copy of a commit."""
    h = hashlib.sha256()
    for f in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()
