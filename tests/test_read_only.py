"""The package writes nothing to the machine and nothing outside the work folder.

Every line of the package's code (comments and string contents blanked) is checked against FORBIDDEN. PV names may
appear only in pvs.py; pyepics only in machine.py, which may only caget; files may be opened or changed only in
state.py (the work folder, which init makes there); scan files are opened read-only. The last tests check the
patterns themselves. This is a lint: it catches a write added by accident, not one disguised on purpose.
"""
import io
import re
import tokenize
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
    r"__import__|importlib|(?<!\.)\b(eval|exec|compile|setattr)\(|getattr\(\s*(epics|ca)\b":
        "dynamic imports, code or attribute access (could reach a write the patterns miss)",
}
PV_NAME = r"[\"'][A-Z0-9_]+(:[A-Za-z0-9_]+){2,}"
FILE_OPS = (r"\bopen\(|\bos\.(?!environ\b)|\bshutil\b|\bremove\("
            r"|\.(write_text|write_bytes|unlink|rename|rmdir|touch|symlink_to|chmod|mkdir)\(")
FILE_OPS_ALLOWED = {"state.py": FILE_OPS}                    # the work folder: lock, state.json, log.jsonl


def blank(text):
    """The source's lines with comments and string contents replaced by spaces (so documentation may name what it
    forbids); the code inside f-string braces is kept."""
    rows = [list(s) for s in text.splitlines()]
    kinds = {tokenize.COMMENT, tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", -1)}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type in kinds:
            (r0, c0), (r1, c1) = tok.start, tok.end
            for r in range(r0, r1 + 1):
                a, b = (c0 if r == r0 else 0), (c1 if r == r1 else len(rows[r - 1]))
                rows[r - 1][a:b] = " " * (b - a)
    return ["".join(s) for s in rows]


def code(line):
    return blank(line)[0]


def lines():
    """(file, line number, the line as written, its code)."""
    for f in sorted(PKG.glob("*.py")):
        text = f.read_text()
        for i, (line, c) in enumerate(zip(text.splitlines(), blank(text)), 1):
            yield f.name, i, line, c


@pytest.mark.parametrize("pattern", FORBIDDEN)
def test_no_write_calls(pattern):
    hits = [f"{f}:{i}: {line.strip()}" for f, i, line, c in lines() if re.search(pattern, c)]
    assert not hits, f"{FORBIDDEN[pattern]}:\n" + "\n".join(hits)


def test_pv_names_only_in_pvs():
    hits = [f"{f}:{i}" for f, i, line, _ in lines() if f != "pvs.py" and re.search(PV_NAME, line)]
    assert not hits, hits


def test_pyepics_only_in_machine_and_only_caget():
    hits = [f"{f}:{i}" for f, i, _, c in lines() if f != "machine.py" and re.search(r"\bepics\b", c)]
    assert not hits, hits
    uses = [c for f, _, _, c in lines() if f == "machine.py" and re.search(r"\bepics\b", c)]
    allowed = r"\bimport epics\b|\bepics\.caget\(|\bepics\.__version__\b"
    assert uses and not [c for c in uses if re.search(r"\bepics\b", re.sub(allowed, "", c))]


def test_files_opened_or_changed_only_in_the_work_folder_modules():
    hits = [f"{f}:{i}: {line.strip()}" for f, i, line, c in lines()
            if re.search(FILE_OPS, re.sub(FILE_OPS_ALLOWED.get(f, r"(?!)"), "", c))]
    assert not hits, hits


def test_scan_files_opened_read_only():
    opens = [line for _, _, line, c in lines() if "h5py.File(" in c]
    assert opens and all(re.search(r"h5py\.File\([^)]*[\"']r[\"']\)", o) for o in opens), opens


@pytest.mark.parametrize("bad", ["epics.caput(pv, 1)", "pv.put(3)", "x.value = 2", "PV('A:B:C')",
                                 "subprocess.run(['caput'])", "from p4p.client.thread import Context",
                                 "getattr(epics, 'caput')(pv, 1)", "__import__('epics')", "s = '#'; epics.caput(pv, 1)",
                                 "exec(code)", "compile(src, 'f', 'exec')"])
def test_patterns_catch_writes(bad):
    assert any(re.search(p, code(bad)) for p in FORBIDDEN)


@pytest.mark.parametrize("ok", ["v = epics.caget(GUI_PV[a], timeout=3.0)", "if x.value == 2:", "output = 1",
                                "print('pv.put is forbidden')", "print(f'{x:+.3f} put')  # caput",
                                "NAME = re.compile(r'^pySliceBPM_.*')"])
def test_patterns_pass_reads(ok):
    assert not any(re.search(p, code(ok)) for p in FORBIDDEN)


@pytest.mark.parametrize("bad", ["open(p, 'wb')", "open(p, mode)", "with open(p, 'r+') as f:", "os.remove(p)",
                                 "Path(p).unlink()", "shutil.rmtree(d)", "p.write_text(s)", "os.replace(a, b)"])
def test_pattern_catches_file_changes(bad):
    assert re.search(FILE_OPS, code(bad))


@pytest.mark.parametrize("ok", ["os.environ.setdefault(v, '2')", "s.replace('_x', '_xOffset')", "f.read_text()"])
def test_pattern_passes_file_reads(ok):
    assert not re.search(FILE_OPS, code(ok))


def test_pattern_catches_pv_names():
    assert re.search(PV_NAME, '"SIOC:SYS1:ML00:AO551"') and not re.search(PV_NAME, '"S2EL_x"')
