"""The work folder: lock, atomic state, log, setpoints given by hand, limits."""
import json

import pytest

from conftest import make_state
from slicebpm_runtime.config import AXES
from slicebpm_runtime.state import check_limits, load_state, lock, log, parse_setpoints, save_state
from slicebpm_runtime.util import Refused


def test_save_and_load(tmp_path):
    save_state(tmp_path, {"a": 1})
    assert load_state(tmp_path) == {"a": 1} and not list(tmp_path.glob("*.tmp"))


def test_one_call_at_a_time(tmp_path):
    save_state(tmp_path, {})
    with lock(tmp_path):
        with pytest.raises(Refused, match="another slicebpm_runtime call"):
            with lock(tmp_path):
                pass
    with lock(tmp_path):                                # released at the end of the first
        pass


def test_a_refusal_releases_the_lock_while_its_traceback_is_kept(tmp_path):
    """A notebook keeps the last exception and its frames: the refused call's lock must not stay held."""
    save_state(tmp_path, {})
    try:
        with lock(tmp_path):
            raise Refused("refused inside the call")
    except Refused as exc:
        kept = exc
    with lock(tmp_path):
        pass
    assert kept.__traceback__ is not None


def test_lock_needs_a_state(tmp_path):
    with pytest.raises(Refused, match="run init first"):
        with lock(tmp_path):
            pass


def test_init_lock_makes_the_folder(tmp_path):
    with lock(tmp_path / "w", init=True):
        assert (tmp_path / "w").is_dir()


def test_log_appends(tmp_path):
    log(tmp_path, {"cmd": "x"})
    log(tmp_path, {"cmd": "y"})
    lines = [json.loads(s) for s in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [e["cmd"] for e in lines] == ["x", "y"] and all("time" in e for e in lines)


def test_parse_setpoints():
    assert parse_setpoints({"S2EL_x": 0.861, "S1ER_y": "-0.5"}) == {"S2EL_x": 0.861, "S1ER_y": -0.5}
    with pytest.raises(Refused, match="unknown axis"):
        parse_setpoints({"S3EL_x": 0.1})
    with pytest.raises(Refused, match="not a number"):
        parse_setpoints({"S2EL_x": "abc"})


def test_check_limits():
    st = make_state()
    sp = {a: 0.0 for a in AXES}
    assert check_limits(st, sp) == []
    sp["S2EL_x"] = 0.7
    assert any("from its start" in w for w in check_limits(st, sp))
    st["setpoints_start"]["S2ER_x"] = sp["S2ER_x"] = 1.6
    assert any("absolute limit" in w for w in check_limits(st, sp))
