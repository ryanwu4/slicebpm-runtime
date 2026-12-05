"""The command line: one subcommand per step of the block (python -m slicebpm_runtime COMMAND --help)."""
import argparse
import sys

from . import __doc__ as PACKAGE_DOC
from . import code_sha256
from .cmd_machine import cmd_machine
from .cmd_pair import cmd_pair
from .cmd_record import cmd_applied, cmd_status, cmd_sync
from .cmd_setup import cmd_init, cmd_ref
from .cmd_step import cmd_step
from .config import BEAM_READS, CH, FIT_POINT_FILE, POT_TOL_MM
from .util import die


def main():
    ap = argparse.ArgumentParser(prog="python3 -m slicebpm_runtime", description=PACKAGE_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")                 # (required= needs Python 3.7)
    p = sub.add_parser("init")
    p.add_argument("--work", required=True)
    p.add_argument("--response", required=True)
    p.add_argument("--l1-deg", type=float, default=None, help="the model's L1 phase tonight (deg; the re-anchor prints it)")
    p.add_argument("--l2-deg", type=float, default=None, help="the model's L2 phase tonight (deg; the re-anchor prints it)")
    p.add_argument("--dl1", type=float, default=0.0, help="or: L1 phase - the response row's (deg)")
    p.add_argument("--dl2", type=float, default=0.0, help="or: L2 phase - the response row's (deg)")
    p.add_argument("--setpoints", nargs="+", metavar="AXIS=MM")
    p.add_argument("--read-pvs", action="store_true")
    p.add_argument("--trust-um", type=float, default=200.0, help="largest move per axis per step")
    p.add_argument("--max-excursion-mm", type=float, default=0.6, help="largest distance from the start setpoint")
    p.add_argument("--max-abs-mm", type=float, default=1.5, help="largest |setpoint|")
    p.add_argument("--no-time-check", action="store_true", help="scans without a readable timestamp attribute")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("ref")
    p.add_argument("--work", required=True)
    p.add_argument("files", nargs="+")
    p.add_argument("--cut-GeV", type=float, default=None)
    p.add_argument("--window-GeV", type=float, default=None, help="a fixed jaw window, if energy vs jaw is not linear")
    p.add_argument("--shift-MeV", type=float, default=None, help="pin the model's energy shift (default: fitted, +-150)")
    p.add_argument("--accept-poor-match", action="store_true")
    p = sub.add_parser("pair")
    p.add_argument("--work", required=True)
    p.add_argument("axis")
    p.add_argument("zero")
    p.add_argument("plus")
    p.add_argument("zero2")
    p.add_argument("minus")
    p.add_argument("--h-um", type=float, required=True, help="the GUI move of the pair (um)")
    p = sub.add_parser("step")
    p.add_argument("--work", required=True)
    p.add_argument("scan")
    p.add_argument("--objective", choices=["return", "overlap"], required=True)
    p.add_argument("--axes", nargs="+")
    p.add_argument("--channels", nargs="+", choices=list(CH), help="default: all for return, y1 y2 for overlap")
    p.add_argument("--gain", type=float, default=0.7)
    p.add_argument("--rcond", type=float, default=0.05)
    p.add_argument("--hold", type=float, default=0.3, help="overlap: weight per sigma holding the other quantities")
    p.add_argument("--no-update", action="store_true")
    p.add_argument("--check-pvs", action="store_true", help="refuse if the GUI setpoints differ from this tool's, or a "
                   "mover pot from its setpoint")
    p.add_argument("--pot-tol-mm", type=float, default=POT_TOL_MM, help="--check-pvs: pot - setpoint tolerance (mm), "
                   "less the pot's offset at init")
    p.add_argument("--spacing-tol-um", type=float, default=None, help="soft limit on the model's spacing change since the "
                   "start setpoints (um; default 1 for overlap, off for return; 0 = off)")
    p.add_argument("--force-scan", action="store_true", help="accept a scan that shows none of the last moves' change")
    p = sub.add_parser("applied")
    p.add_argument("--work", required=True)
    p.add_argument("--setpoints", nargs="+", metavar="AXIS=MM")
    p.add_argument("--read-pvs", action="store_true", help="record the GUI setpoints read back (not with --setpoints)")
    p.add_argument("--confirm", action="store_true", help="accept recorded values that differ from the move table")
    p.add_argument("--discard", action="store_true")
    p = sub.add_parser("sync")
    p.add_argument("--work", required=True)
    p.add_argument("--setpoints", nargs="+", metavar="AXIS=MM")
    p.add_argument("--read-pvs", action="store_true")
    p = sub.add_parser("status")
    p.add_argument("--work", required=True)
    p = sub.add_parser("machine", help="the 12-03 fit point's PVs read now against their 12-03 values (prints only)")
    p.add_argument("--reference", default=FIT_POINT_FILE, help="the fit point's PVs (run from the repo root)")
    p.add_argument("--reads", type=int, default=BEAM_READS, help="beam PVs: the median of this many reads, 0.25 s apart")
    p.add_argument("--all", action="store_true", help="print every PV, not only the flagged ones")
    p.add_argument("--work", help="also log the values in this block's log.jsonl")
    sub.add_parser("version")
    a = ap.parse_args()
    if a.cmd is None:
        ap.print_help()
        sys.exit(2)
    if a.cmd == "version":
        print(code_sha256())
        return
    if getattr(a, "read_pvs", False) and getattr(a, "setpoints", None):
        die("--read-pvs and --setpoints: give one of them")
    {"init": cmd_init, "ref": cmd_ref, "pair": cmd_pair, "step": cmd_step, "applied": cmd_applied, "sync": cmd_sync,
     "status": cmd_status, "machine": cmd_machine}[a.cmd](a)
