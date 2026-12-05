"""machine: the 12-03 fit point's PVs read now against their 12-03 values. On demand; prints, refuses nothing."""
from .fitpoint import compare, fit_point_text, load_reference
from .machine import read_fit_point
from .state import lock, log
from .util import sha


def cmd_machine(a):
    ref = load_reference(a.reference)
    now = read_fit_point(a.reads)
    rows = compare(ref, now)
    print(fit_point_text(ref, rows, a.all))
    if a.work:
        lk = lock(a.work)  # noqa: F841
        log(a.work, {"cmd": "machine", "reference": a.reference, "reference_sha": sha(a.reference), "values": now,
                     "flagged": [r[0] for r in rows if r[4]]})
