"""The axes, the measured channels, every threshold the tool uses, and where its files are."""
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
SCAN_ROOT = "/u1/facet/matlab/data"   # pySliceBPM's files on facet-srv01, by day: YYYY/YYYY-MM/YYYY-MM-DD/

AXES = ["S1EL_x", "S1EL_y", "S2EL_x", "S2EL_y", "S2ER_x", "S2ER_y", "S1ER_x", "S1ER_y"]
MODEL_AXIS = {a: a.replace("_x", "_xOffset").replace("_y", "_yOffset") for a in AXES}
CH = {"x1": "X_3156", "y1": "Y_3156", "x2": "X_3218", "y2": "Y_3218"}

# slices and shots
NSLICE = 8
EDGE_Q = 0.02                # slices span the reference's 2 % to 98 % charge quantiles
MIN_SHOTS = 40               # valid shots per scan
MIN_SLICE_SHOTS = 3
NOISE_FLOOR_UM = 2.0

# pairs, column updates, applied setpoints
C_SIGNIF = 3.0               # |c| / its error needed for a pair to count
CHI2_SHAPE = 2.0             # residual chi2 per quantity up to which the model's column shape is kept
BROYDEN = 0.5
MIN_UPDATE_UM = 50.0
TYPED_TOL_MM = 0.005         # recorded vs proposed setpoint

# lining the model up with the reference
SHIFT_MAX_GEV = 0.15
WITNESS_SHARE_MIN = 0.8      # model-witness share of the predicted charge below the cut

# witness - drive offsets at the IP, in Sergei Kladov's convention (bunch_measure)
BPM_3156_Z_M = 1991.31       # z of BPM 3156 (his bunch_bpm.py; with it the IP values equal pySliceBPM's analyzed x, xp)
IP_TARGET = 20.0             # his dispersion_correct target per component (um, urad)

# checks added 12-04 from Sergei Kladov's 11-19 BC20 tuning
POT_TOL_MM = 0.10            # pot - setpoint, less its value at init, beyond which a mover has not arrived (Sergei's
                             # tolerance: a stopped S1 mover's pot repeated to ~0.08 mm on 11-19)
TRANS_DROP = 0.05            # warn when a scan's TMIT 3218 / 2445 falls this much below the reference's
GAP_SET_TOL_MM = 0.005       # jaw gap setting (right - left jaw setpoint) vs the reference's: a changed setting
GAP_NOTE_MM = 0.03           # measured median gap vs the reference's beyond which a scan is noted (12-04: it wanders
                             # 0.15-0.27 mm from scan to scan at one 0.3 mm setting)
# drive - witness spacing (|z_d - z_w|) and drive sigma_z change per mm of MODEL mover offset, surrogate at the response
# state (xtcav-gpsr-tuning scripts/stageG_d1203_mover_r56.py, central differences +-0.2 mm; response/spacing_sens_*.json):
# x offsets in S2EL / S2ER change BC20's R56 (Sergei's 11-19 note: S2EL_X + S2ER_X, 1.7 mm R56 per 0.8 mm)
SPACING_SENS = {"D1203_E_B10_2": {
    "spacing_um_per_mm": {"S1EL_x": -5.82, "S1EL_y": -1.50, "S2EL_x": 35.24, "S2EL_y": 0.42, "S2ER_x": 32.08,
                          "S2ER_y": 1.07, "S1ER_x": -7.12, "S1ER_y": 1.68},
    "drive_sz_um_per_mm": {"S1EL_x": -1.74, "S1EL_y": -0.31, "S2EL_x": 7.57, "S2EL_y": -0.15, "S2ER_x": 6.13,
                           "S2ER_y": 0.09, "S1ER_x": -1.25, "S1ER_y": 0.28}}}

# `machine`: the 12-03 fit point's PVs against their values now (on demand; prints only)
FIT_POINT_FILE = REPO_DIR / "response/fit_point_pvs_D1203.json"   # xtcav-gpsr-tuning scripts/stageG_d1203_fit_point_pvs.py
BEAM_READS = 20              # beam PVs (BSA, at beam rate): the median of this many reads ...
BEAM_READ_PAUSE_S = 0.25     # ... this far apart (5 s at the 5 Hz of 12-03)
