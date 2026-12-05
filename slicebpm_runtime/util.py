"""Small helpers shared by the modules: refusals, times, hashes, HDF5 attribute text."""
import hashlib
from datetime import datetime
from pathlib import Path


class Refused(Exception):
    """A call refused: it says why, and that nothing was saved where that matters. A notebook shows the message only."""

    def _render_traceback_(self):                   # IPython's hook: the message instead of a traceback
        return [f"REFUSED: {self}"]


def die(msg):
    raise Refused(msg)


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def text(v):
    """An HDF5 attribute as str (older h5py returns bytes)."""
    return v.decode() if isinstance(v, bytes) else str(v)


def parse_time(s):
    """ISO time 'YYYY-MM-DDTHH:MM:SS[.ffffff]' as a naive local datetime, or None (Python 3.6 has no fromisoformat)."""
    s = text(s).strip()
    if hasattr(datetime, "fromisoformat"):
        try:
            t = datetime.fromisoformat(s)
        except ValueError:
            return None
        return t.astimezone().replace(tzinfo=None) if t.tzinfo else t
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_state(v):
    """A machine-state attribute as a comparable string (0 and 0.0 alike)."""
    v = text(v) if isinstance(v, bytes) else v
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)
