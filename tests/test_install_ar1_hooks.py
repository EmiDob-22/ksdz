"""Tests for tools/install_ar1_hooks.py: merge-safe, idempotent, reversible."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "install_ar1_hooks.py")

EXISTING = {
    "model": "opus",
    "permissions": {"allow": ["Bash(git *)"]},
    "hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo mine"}]}]},
}


def run(cfg, *args):
    env = dict(os.environ, CLAUDE_CONFIG_DIR=str(cfg))
    subprocess.run([sys.executable, TOOL, *args], env=env, check=True, capture_output=True, text=True)
    p = cfg / "settings.json"
    return json.loads(p.read_text()) if p.exists() else None


def test_fresh_install(tmp_path):
    s = run(tmp_path)
    assert (tmp_path / "hooks" / "ar1_guard.py").exists()
    assert "ar1_guard.py" in s["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    assert "ar1_guard.py" in s["hooks"]["Stop"][0]["hooks"][0]["command"]


def test_merge_keeps_existing_settings(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps(EXISTING))
    s = run(tmp_path)
    assert s["model"] == "opus"
    assert s["permissions"] == EXISTING["permissions"]
    cmds = [h["command"] for g in s["hooks"]["PreToolUse"] for h in g["hooks"]]
    assert "echo mine" in cmds and any("ar1_guard.py" in c for c in cmds)
    assert list(tmp_path.glob("settings.json.bak-*"))


def test_idempotent(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps(EXISTING))
    a = run(tmp_path)
    b = run(tmp_path)
    assert a == b
    assert sum("ar1_guard.py" in h["command"] for g in b["hooks"]["PreToolUse"] for h in g["hooks"]) == 1


def test_remove_restores_original(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps(EXISTING))
    run(tmp_path)
    s = run(tmp_path, "--remove")
    assert s == EXISTING
    assert not (tmp_path / "hooks" / "ar1_guard.py").exists()
