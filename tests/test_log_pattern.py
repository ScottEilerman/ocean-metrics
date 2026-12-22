"""``health.log_pattern``: count the lines of a log that match, for a ``check:`` page."""

from __future__ import annotations

import shutil
import subprocess
import textwrap

import pytest

from ocean_metrics import limits
from ocean_metrics.checks import UNEVALUATED, judge
from ocean_metrics.run_health import log_pattern

LOG = """\
STEP 1 ok
NaN in temp at step 2
ERROR: blow-up detected
error: disk write retry
warning: NaN ignored in diagnostics
all fine
Blowing up soon
"""


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "run.log"
    path.write_text(LOG)
    return path


def test_the_value_is_the_count_of_lines_matching_any_pattern(log):
    (rec,) = log_pattern(log, ["nan", "blow"])
    assert rec.id == "health.log_pattern"
    assert rec.value == 4  # NaN, blow-up, NaN ignored, Blowing
    assert rec.level is None
    assert rec.source == str(log)


def test_patterns_are_case_insensitive_regexes(log):
    assert log_pattern(log, [r"^error:"])[0].value == 2
    assert log_pattern(log, [r"step \d+ ok"])[0].value == 1


def test_an_excluded_line_is_not_counted(log):
    (rec,) = log_pattern(log, ["nan", "error"], exclude=["ignored", "retry"])
    assert rec.value == 2


def test_no_match_counts_zero(log):
    (rec,) = log_pattern(log, ["segfault"])
    assert rec.value == 0
    assert "0 log lines" in rec.message


def test_the_message_names_the_count_and_quotes_five_lines(tmp_path):
    path = tmp_path / "many.log"
    path.write_text("".join(f"bad line {i}\n" for i in range(8)) + "good\n")
    (rec,) = log_pattern(path, ["bad"])
    assert rec.value == 8
    assert "8 log lines" in rec.message
    assert "'bad line 4'" in rec.message
    assert "'bad line 5'" not in rec.message


def test_a_last_line_with_no_newline_counts(tmp_path):
    path = tmp_path / "x.log"
    path.write_text("a\nbad")
    assert log_pattern(path, ["bad"])[0].value == 1


def test_a_missing_log_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        log_pattern(tmp_path / "none.log", ["x"])


@pytest.mark.parametrize("text", ["", "\n", " \r\n\t\n"])
def test_an_empty_or_blank_log_raises(tmp_path, text):
    path = tmp_path / "empty.log"
    path.write_text(text)
    with pytest.raises(ValueError, match="empty"):
        log_pattern(path, ["x"])


def test_no_pattern_raises(log):
    with pytest.raises(ValueError, match="at least one pattern"):
        log_pattern(log, [])


@pytest.mark.parametrize(
    "kw", [{"patterns": "nan"}, {"patterns": ["a"], "exclude": "b"}]
)
def test_a_bare_string_for_a_list_raises(log, kw):
    with pytest.raises(TypeError, match="list of regular expressions"):
        log_pattern(log, **kw)


def test_the_limits_file_judges_the_count(log, tmp_path):
    path = tmp_path / "site.yaml"
    path.write_text(
        textwrap.dedent(
            """
            checks:
              health.log_pattern: {stop: {above: 0}, basis: b}
            """
        )
    )
    (rec,) = log_pattern(log, ["nan"])
    assert judge(rec, limits.load(path)).level == "stop"
    assert judge(rec, None).level == UNEVALUATED  # no limit, no level


@pytest.mark.skipif(shutil.which("grep") is None, reason="needs grep")
def test_it_counts_what_grep_counts(log):
    patterns, exclude = ["nan", "blow", r"retry|^step"], ["ignored"]
    out = subprocess.run(
        f"grep -i -E '{'|'.join(patterns)}' {log} | grep -v -i -E '{'|'.join(exclude)}' | wc -l",
        shell=True,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert log_pattern(log, patterns, exclude)[0].value == int(out)


def test_a_bare_carriage_return_does_not_end_a_line(tmp_path):
    # a progress bar rewrites its line with CR: grep counts that as one line
    path = tmp_path / "cr.log"
    path.write_bytes(b"step 1 nan\rstep 2 nan\rstep 3 nan\nok\nnan again\n")
    assert log_pattern(path, ["nan"])[0].value == 2
    if shutil.which("grep"):
        out = subprocess.run(
            ["grep", "-c", "-i", "nan", str(path)], capture_output=True, text=True
        )
        assert int(out.stdout) == 2


def test_bytes_that_are_not_utf8_do_not_stop_the_count(tmp_path):
    path = tmp_path / "bad.log"
    path.write_bytes(b"nan \xff\xfe here\nok\n")
    assert log_pattern(path, ["nan"])[0].value == 1
