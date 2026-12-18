#!/usr/bin/env python3
"""Install the AR1 / Termux guard hooks into the user-level Claude Code settings.

    python tools/install_ar1_hooks.py            # install / update
    python tools/install_ar1_hooks.py --remove   # uninstall

Copies .claude/hooks/ar1_guard.py to ~/.claude/hooks/ and merges two hook
entries into ~/.claude/settings.json. Existing settings and hooks are kept;
a timestamped backup is written first. Running it twice changes nothing.
Honours $CLAUDE_CONFIG_DIR if set.
"""
import json
import os
import shutil
import sys
import time

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".claude", "hooks", "ar1_guard.py")
CFG = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(os.path.expanduser("~"), ".claude")
DST = os.path.join(CFG, "hooks", "ar1_guard.py")
SETTINGS = os.path.join(CFG, "settings.json")
MARK = "ar1_guard.py"
CMD = 'python3 "{}" {}'.format(DST, "{}")

ENTRIES = {
    "PreToolUse": {"matcher": "Write|Edit",
                   "hooks": [{"type": "command", "command": CMD.format("pre"), "timeout": 10,
                              "statusMessage": "AR1 guard"}]},
    "Stop": {"hooks": [{"type": "command", "command": CMD.format("stop"), "timeout": 10}]},
}


def _is_ours(group):
    return any(MARK in h.get("command", "") for h in group.get("hooks", []))


def load():
    if not os.path.exists(SETTINGS):
        return {}
    with open(SETTINGS, encoding="utf-8") as f:
        text = f.read()
    return json.loads(text) if text.strip() else {}


def save(data):
    os.makedirs(CFG, exist_ok=True)
    if os.path.exists(SETTINGS):
        shutil.copy2(SETTINGS, SETTINGS + ".bak-" + time.strftime("%Y%m%d-%H%M%S"))
    tmp = SETTINGS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, SETTINGS)


def install():
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    shutil.copy2(SRC, DST)
    data = load()
    hooks = data.setdefault("hooks", {})
    changed = False
    for event, entry in ENTRIES.items():
        groups = hooks.setdefault(event, [])
        kept = [g for g in groups if not _is_ours(g)]
        new = kept + [entry]
        if new != groups:
            hooks[event] = new
            changed = True
    if changed:
        save(data)
    print(("installed" if changed else "already up to date") + f": {DST} + {SETTINGS}")


def remove():
    data = load()
    hooks = data.get("hooks", {})
    changed = False
    for event in list(ENTRIES):
        groups = hooks.get(event, [])
        kept = [g for g in groups if not _is_ours(g)]
        if kept != groups:
            changed = True
            if kept:
                hooks[event] = kept
            else:
                hooks.pop(event)
    if not hooks and "hooks" in data:
        data.pop("hooks")
    if changed:
        save(data)
    if os.path.exists(DST):
        os.remove(DST)
    print(("removed" if changed else "nothing to remove") + f": {SETTINGS}")


if __name__ == "__main__":
    remove() if "--remove" in sys.argv[1:] else install()
