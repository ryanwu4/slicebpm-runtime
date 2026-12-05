"""The package writes nothing to the machine and nothing outside the work folder.

Every line of the package is checked against FORBIDDEN; PV names may appear only in pvs.py, pyepics only in
machine.py (which may only caget), files may be opened for writing only in state.py (the work folder), and scan files
only read. The last tests check the patterns themselves.
"""
import re
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "slicebpm_runtime"

FORBIDDEN = {
    r"\bput\b": "pyepics PV.put / ca.put",
    r"caput|pvput": "pyepics caput, EPICS command-line writes",
    r"\.value\s*=(?!=)": "assigning PV.value writes the PV in pyepics",
    r"\b(Device|Motor|PV)\(": "pyepics objects (their attribute assignment can write)",
    r"\bcaproto\b|\bp4p\b|\brpc\b": "Channel Access / PVAccess clients other than pyepics, AIDA-PVA calls",
    r"subprocess|os\.system|os\.popen": "shell commands (could run caput)",
}
PV_NAME = r"[\"'][A-Z0-9_]+(:[A-Za-z0-9_]+){2,}"
WRITE_OPEN = r"open\([^)]*[\"'][wa]\+?[\"']|write_text|write_bytes|h5py\.File\([^)]*[\"'](w|a|r\+)[\"']"


def lines():
    for f in sorted(PKG.glob("*.py")):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            yield f.name, i, line


def code(line):
    """The line without its comment and string contents (so documentation may name what it forbids)."""
    line = re.sub(r"#.*$", "", line)
    return re.sub(r"\"[^\"]*\"|'[^']*'", "''", line)


@pytest.mark.parametrize("pattern", FORBIDDEN)
def test_no_write_calls(pattern):
    hits = [f"{f}:{i}: {line.strip()}" for f, i, line in lines() if re.search(pattern, code(line))]
    assert not hits, f"{FORBIDDEN[pattern]}:\n" + "\n".join(hits)


def test_pv_names_only_in_pvs():
    hits = [f"{f}:{i}" for f, i, line in lines() if f != "pvs.py" and re.search(PV_NAME, line)]
    assert not hits, hits


def test_pyepics_only_in_machine_and_only_caget():
    hits = [f"{f}:{i}" for f, i, line in lines() if f != "machine.py" and re.search(r"\bepics\b", code(line))]
    assert not hits, hits
    calls = {m for f, _, line in lines() if f == "machine.py" for m in re.findall(r"epics\.(\w+)", code(line))}
    assert calls == {"caget"}


def test_files_written_only_in_the_work_folder_module():
    hits = [f"{f}:{i}" for f, i, line in lines() if f != "state.py" and re.search(WRITE_OPEN, line)]
    assert not hits, hits


def test_scan_files_opened_read_only():
    opens = [line for f, _, line in lines() if "h5py.File(" in line]
    assert opens and all(re.search(r"h5py\.File\([^)]*[\"']r[\"']\)", o) for o in opens), opens


@pytest.mark.parametrize("bad", ["epics.caput(pv, 1)", "pv.put(3)", "x.value = 2", "PV('A:B:C')",
                                 "subprocess.run(['caput'])", "from p4p.client.thread import Context"])
def test_patterns_catch_writes(bad):
    assert any(re.search(p, code(bad)) for p in FORBIDDEN)


@pytest.mark.parametrize("ok", ["v = epics.caget(GUI_PV[a], timeout=3.0)", "if x.value == 2:", "output = 1",
                                "print('pv.put is forbidden')"])
def test_patterns_pass_reads(ok):
    assert not any(re.search(p, code(ok)) for p in FORBIDDEN)


def test_pattern_catches_pv_names():
    assert re.search(PV_NAME, '"SIOC:SYS1:ML00:AO551"') and not re.search(PV_NAME, '"S2EL_x"')
