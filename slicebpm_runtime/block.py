"""The calls of a slice-BPM block, for the console notebook (console.ipynb): one function per step of the block.

Each function checks its arguments, holds the work folder for the call (one call at a time), and hands the arguments
as one namespace to its command's module (cmd_*.py), which does the work and prints what the operator needs. A
refusal raises Refused with the reason; nothing is saved by a refused call unless its message says otherwise.
"""
import platform
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import code_sha256
from .cmd_machine import cmd_machine
from .cmd_pair import cmd_pair
from .cmd_record import cmd_applied, cmd_status, cmd_sync
from .cmd_setup import cmd_init, cmd_ref
from .cmd_step import cmd_step
from .config import BEAM_READS, CH, FIT_POINT_FILE, POT_TOL_MM, REPO_DIR, SCAN_ROOT
from .machine import pyepics_version
from .scans import h5py, newest_scans
from .state import lock
from .util import die, sha


def _paths(scans):
    """Scan files as the state keeps them (str); one file or a list."""
    return [str(scans)] if isinstance(scans, (str, Path)) else [str(s) for s in scans]


def _one_of(read_pvs, setpoints):
    if read_pvs and setpoints:
        die("read_pvs=True and setpoints: give one of them")


def init(work, response, l1_deg=None, l2_deg=None, dl1=0.0, dl2=0.0, setpoints=None, read_pvs=False,
         trust_um=200.0, max_excursion_mm=0.6, max_abs_mm=1.5, no_time_check=False, force=False):
    """Start a block in the work folder: the response file's grid point nearest tonight's L1 / L2 phases (l1_deg /
    l2_deg from the re-anchor, or dl1 / dl2 from the response's base row), the start setpoints (read_pvs=True: the GUI
    and the pots; or setpoints={axis: mm} for all 8), and the limits: trust_um per axis per step, max_excursion_mm
    from the start setpoint, max_abs_mm absolute. no_time_check: scans without a readable start time."""
    _one_of(read_pvs, setpoints)
    with lock(work, init=True):
        cmd_init(SimpleNamespace(work=str(work), response=str(response), l1_deg=l1_deg, l2_deg=l2_deg, dl1=dl1, dl2=dl2,
                                 setpoints=setpoints, read_pvs=read_pvs, trust_um=trust_um,
                                 max_excursion_mm=max_excursion_mm, max_abs_mm=max_abs_mm, no_time_check=no_time_check,
                                 force=force))


def ref(work, scans, cut_GeV=None, window_GeV=None, shift_MeV=None, accept_poor_match=False):
    """The reference from one or more scans (a list of files): the drive / witness cut (cut_GeV to give it), the
    energy slices, the per-shot noise, the model lined up (shift_MeV pins its energy shift). window_GeV: a fixed jaw
    window, if energy vs jaw is not linear. accept_poor_match=True keeps a poor match of the model's charge profile."""
    with lock(work):
        cmd_ref(SimpleNamespace(work=str(work), files=_paths(scans), cut_GeV=cut_GeV, window_GeV=window_GeV, shift_MeV=shift_MeV,
                                accept_poor_match=accept_poor_match))


def pair(work, axis, scans, h_um):
    """One axis's column from four scans in the order taken, at GUI offsets 0, +h_um, 0, -h_um from its setpoint.
    Returns the result for figures.pair."""
    scans = _paths(scans)
    if len(scans) != 4:
        die(f"a pair needs four scans (0, +h, 0, -h), not {len(scans)}")
    with lock(work):
        return cmd_pair(SimpleNamespace(work=str(work), axis=axis, zero=scans[0], plus=scans[1], zero2=scans[2],
                                        minus=scans[3], h_um=float(h_um)))


def step(work, scan, objective, axes=None, channels=None, gain=0.7, rcond=0.05, hold=0.3, no_update=False,
         check_pvs=False, pot_tol_mm=POT_TOL_MM, spacing_tol_um=None, force_scan=False):
    """The move table from one scan, for objective "return" (back to the reference) or "overlap" (drive - witness to
    zero in channels, default y1 y2; the rest held with weight hold per sigma). axes: the movers to use (default all
    paired). check_pvs=True: refuse unless the GUI setpoints are the tool's and the pots have arrived (within
    pot_tol_mm). spacing_tol_um: the soft hold of the model's spacing change since the start (default 1 for overlap,
    off for return; 0 = off). force_scan=True: accept a scan showing none of the last moves' change. Returns the result
    for figures.step."""
    if objective not in ("return", "overlap"):
        die(f"objective {objective!r}: \"return\" or \"overlap\"")
    bad = [c for c in channels or [] if c not in CH]
    if bad:
        die(f"unknown channel(s) {' '.join(bad)} (channels: {' '.join(CH)})")
    with lock(work):
        return cmd_step(SimpleNamespace(work=str(work), scan=str(scan), objective=objective, axes=axes, channels=channels,
                                        gain=gain, rcond=rcond, hold=hold, no_update=no_update, check_pvs=check_pvs,
                                        pot_tol_mm=pot_tol_mm, spacing_tol_um=spacing_tol_um, force_scan=force_scan))


def applied(work, setpoints=None, read_pvs=False, confirm=False, discard=False):
    """Mark the last move table: typed as proposed (no arguments), typed with other values (setpoints={axis: mm},
    every axis of the table; confirm=True if they differ from it by more than 5 um), read back from the GUI
    (read_pvs=True), or not typed at all (discard=True)."""
    _one_of(read_pvs, setpoints)
    with lock(work):
        cmd_applied(SimpleNamespace(work=str(work), setpoints=setpoints, read_pvs=read_pvs, confirm=confirm, discard=discard))


def sync(work, setpoints=None, read_pvs=False):
    """Record setpoints moved by hand (a detune): read_pvs=True, or setpoints={axis: mm} for all 8."""
    _one_of(read_pvs, setpoints)
    with lock(work):
        cmd_sync(SimpleNamespace(work=str(work), setpoints=setpoints, read_pvs=read_pvs))


def status(work):
    """The block so far: reference, setpoints against the start, each axis's sign and column, an unmarked table."""
    cmd_status(SimpleNamespace(work=str(work)))


def machine(reference=FIT_POINT_FILE, reads=BEAM_READS, show_all=False, work=None):
    """The 12-03 fit point's PVs read now against their 12-03 values; the flagged ones (show_all: every one). work:
    also log the values in that block's log.jsonl. Prints only; returns the rows."""
    return cmd_machine(SimpleNamespace(reference=str(reference), reads=reads, show_all=show_all,
                                       work=None if work is None else str(work)))


def latest_scan(root=None):
    """The newest pySliceBPM file under root (default SCAN_ROOT, pySliceBPM's folder), printed with its age."""
    return newest_scans(1, root or SCAN_ROOT)[0]


def latest_scans(n, root=None):
    """The n newest pySliceBPM files under root (default SCAN_ROOT), oldest first: the order they were taken (printed
    with their ages)."""
    return newest_scans(n, root or SCAN_ROOT)


def check_env():
    """Which code and Python run here, their libraries, today's scan folder, and the files in response/ with their
    sha256: the code hash must be the release's (`pixi run code-hash` off-site)."""
    try:
        import matplotlib
        mpl = matplotlib.__version__
    except ImportError:
        mpl = None
    today = Path(SCAN_ROOT) / f"{datetime.now():%Y/%Y-%m/%Y-%m-%d}"
    info = {"code_sha256": code_sha256(), "python": f"{sys.executable} ({platform.python_version()})",
            "numpy": np.__version__, "h5py": getattr(h5py, "__version__", None), "pyepics": pyepics_version(),
            "matplotlib": mpl, "scan_folder_today": f"{today} ({'exists' if today.is_dir() else 'NOT FOUND'})",
            "response_files": {f.name: sha(f)[:8] for f in sorted((REPO_DIR / "response").glob("*.json"))}}
    for k, v in info.items():
        print(f"{k:18s} {v}")
    return info


__all__ = ["check_env", "latest_scan", "latest_scans", "init", "ref", "pair", "step", "applied", "sync", "status", "machine"]
