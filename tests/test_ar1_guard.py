"""Tests for the AR1 / Termux Claude Code hook (.claude/hooks/ar1_guard.py)."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOK = os.path.join(ROOT, ".claude", "hooks", "ar1_guard.py")

GOOD = """cat << 'PYEOF' > ~/s.py && python -c "import ast,os; ast.parse(open(os.path.expanduser('~/s.py')).read())" && python ~/s.py
def gate(name, ok):
    print(name, "PASS" if bool(ok) else "FAIL")
open(os.path.expanduser('~/out.json'), 'w')
PYEOF
"""


def run(mode, payload):
    p = subprocess.run([sys.executable, HOOK, mode], input=json.dumps(payload),
                       capture_output=True, text=True, timeout=30)
    return p.returncode, p.stdout, p.stderr


def pre(content, key="content"):
    return run("pre", {"tool_name": "Write", "tool_input": {"file_path": "x.sh", key: content}})


def test_good_termux_script_passes():
    assert pre(GOOD)[0] == 0


@pytest.mark.parametrize("bad,needle", [
    (GOOD.replace("~/out.json", "/tmp/out.json"), "/tmp/"),
    (GOOD.replace("\nPYEOF\n", "\nPYEOF && python ~/s.py\n"), "&&"),
    (GOOD.replace("\nPYEOF\n", "\nPYEOF \n"), "whitespace"),
    (GOOD.replace("bool(ok)", "ok is True"), "bool(ok)"),
])
def test_bad_patterns_are_blocked(bad, needle):
    code, _, err = pre(bad)
    assert code == 2
    assert needle in err


def test_edit_new_string_is_checked():
    assert pre("if ok is True:\n    pass\n", key="new_string")[0] == 2


def test_tmp_outside_heredoc_is_allowed():
    # Plain Linux code (CI, container) may use /tmp; the rule is Termux-only.
    assert pre("path = '/tmp/x'\n")[0] == 0


def _stop(text, active=False):
    return run("stop", {"last_assistant_message": text, "stop_hook_active": active})


def test_stop_blocks_untagged_measurement():
    code, out, _ = _stop("Throughput is 12.9 MB/s and ratio 99.98%.")
    assert code == 0
    assert json.loads(out)["decision"] == "block"


def test_stop_allows_tagged_measurement():
    assert _stop("Throughput 12.9 MB/s [PEWNY-CT], seed 0.")[1].strip() == ""


def test_stop_ignores_numbers_in_code():
    assert _stop("Run:\n```\nbench --n 100 # 50%\n```\nDone.")[1].strip() == ""


def test_stop_never_loops():
    assert _stop("ratio 99%", active=True)[1].strip() == ""


def test_stop_reads_transcript(tmp_path):
    t = tmp_path / "t.jsonl"
    lines = [
        {"type": "user", "message": {"content": "go"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "speedup 1.26×"}]}},
    ]
    t.write_text("\n".join(json.dumps(l) for l in lines))
    code, out, _ = run("stop", {"transcript_path": str(t)})
    assert json.loads(out)["decision"] == "block"


def test_garbage_input_never_breaks_session():
    p = subprocess.run([sys.executable, HOOK, "pre"], input="not json",
                       capture_output=True, text=True, timeout=30)
    assert p.returncode == 0
