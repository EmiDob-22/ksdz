#!/usr/bin/env python3
"""AR1 / Termux guard hooks for Claude Code.

Usage (from .claude/settings.json):
    ar1_guard.py pre   -> PreToolUse on Write|Edit: blocks known-bad Termux patterns
    ar1_guard.py stop  -> Stop: asks once for AR1 tags when measured numbers are untagged

Reads the hook payload as JSON on stdin. Exit 0 = allow; exit 2 = block
(stderr is fed back to Claude). Never crashes the session: any internal
error exits 0.
"""
import json
import re
import sys

TAGS = re.compile(r"\[(PEWNY(-CT)?|H|ODRZ\.|NIEZWER\.)\]")
# Numbers that look like measurements: percent, throughput, FLOPs, time, speedup, dB.
MEASURE = re.compile(
    r"(?<![\w.])\d+(?:[.,]\d+)?\s*(?:%|×|x\b|GF(?:LOPS)?\b|MB/s|GB/s|ms\b|µs\b|us\b|dB\b|s\b)"
)
CODE_BLOCK = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`]*`")


def pre_check(text):
    """Return a list of violation messages for file content written by Claude."""
    problems = []
    if not text:
        return problems
    is_termux_heredoc = "PYEOF" in text or "RSEOF" in text or "TOMLEOF" in text
    if is_termux_heredoc:
        if re.search(r"(?<![\w~])/tmp/", text):
            problems.append("Termux heredoc script uses /tmp/ - on Termux use ~/ (TERMUX KOD rule).")
        word = r"(PYEOF|RSEOF|TOMLEOF)"
        for s in text.splitlines():
            # The opening line `cat << 'PYEOF' > ...` never starts with the word; a terminator
            # must be exactly the bare word on its own line.
            if re.match(rf"^\s*{word}\s*&&", s):
                problems.append(
                    "Heredoc terminator followed by `&&` ([ODRZ.]: the heredoc never closes). "
                    "Put the run command on the first line, end with a bare PYEOF."
                )
            elif re.fullmatch(rf"\s*{word}\s*", s) and s != s.strip():
                problems.append(f"Heredoc terminator has surrounding whitespace: {s!r}")
            elif re.match(rf"^{word}\s+\S", s):
                problems.append(f"Heredoc terminator line must be the bare word, got: {s!r}")
    if re.search(r"\bok\s+is\s+True\b", text):
        problems.append("gate(): use bool(ok), never `ok is True` (numpy.bool_ is not True).")
    return problems


def last_assistant_text(payload):
    if isinstance(payload.get("last_assistant_message"), str):
        return payload["last_assistant_message"]
    path = payload.get("transcript_path")
    if not path:
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            entries = [json.loads(l) for l in f if l.strip()]
    except (OSError, ValueError):
        return ""
    chunks = []
    for e in reversed(entries):
        t = e.get("type")
        msg = e.get("message") or {}
        content = msg.get("content")
        if t == "user":
            # A real user turn (not a tool_result) ends the current assistant turn.
            if isinstance(content, str) or (
                isinstance(content, list) and any(c.get("type") != "tool_result" for c in content if isinstance(c, dict))
            ):
                break
            continue
        if t == "assistant" and isinstance(content, list):
            for c in reversed(content):
                if isinstance(c, dict) and c.get("type") == "text":
                    chunks.append(c.get("text", ""))
    return "\n".join(reversed(chunks))


def stop_check(text):
    """Return a reason string if measured numbers appear with no AR1 tag at all."""
    prose = INLINE_CODE.sub("", CODE_BLOCK.sub("", text or ""))
    if TAGS.search(prose):
        return None
    hits = [m.group(0).strip() for m in MEASURE.finditer(prose)]
    if not hits:
        return None
    sample = ", ".join(dict.fromkeys(hits[:5]))
    return (
        "AR1: the reply states measured values (" + sample + ") without any evidence tag. "
        "Add [PEWNY] / [PEWNY-CT] / [H] / [NIEZWER.] / [ODRZ.] to each figure, with source, "
        "or say which test would settle it."
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        return 0
    if mode == "pre":
        ti = payload.get("tool_input") or {}
        text = ti.get("content") or ti.get("new_string") or ""
        problems = pre_check(text)
        if problems:
            print("AR1 guard blocked this write:\n- " + "\n- ".join(problems), file=sys.stderr)
            return 2
        return 0
    if mode == "stop":
        if payload.get("stop_hook_active"):
            return 0  # already asked once this turn; never loop
        reason = stop_check(last_assistant_text(payload))
        if reason:
            print(json.dumps({"decision": "block", "reason": reason}))
        return 0
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # a guard must never break the session
        sys.exit(0)
