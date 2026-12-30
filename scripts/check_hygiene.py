#!/usr/bin/env python3
"""Hygiene, leak, .pyc, math-delimiter, and optional issue-body format checker."""
from __future__ import annotations

import json
import os
import re
import sys

if not __debug__:
    sys.exit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_PATH = os.environ.get("PC_REF_PATH", "")
EXPECTED_HEADERS = [
    "### Problem",
    "### Which open part does this address?",
    "### Earlier submissions this builds on",
    "### Result",
    "### Claim",
    "### Checker verdict",
    "### Materials",
    "### AI trajectory",
    "### Sources used",
    "### Tools used",
    "### AI models and settings",
    "### Harness",
    "### Approximate AI working time",
    "### Tokens or cost",
    "### Contributors",
    "### Notes",
    "### Confirmation",
    "### Credit consent",
]
LEAK_PATTERNS = [
    r"answer_keys",
    r"/audit/",
    r"ghp_[A-Za-z0-9]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
    r"sk-[A-Za-z0-9]{20,}",
    r"AIza[A-Za-z0-9_-]{30,}",
    r"/global/homes/[^/\s]+/\.ssh",
    r"id_rsa",
    r"id_ed25519",
]


def check_repo() -> tuple[int, int]:
    pyc_count = 0
    leak_hits = 0
    for dp, dns, fns in os.walk(ROOT):
        if ".git" in dns:
            dns.remove(".git")
        for fn in fns:
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, ROOT)
            if fn.endswith((".pyc", ".pyo")) or "__pycache__" in dp.split(os.sep):
                pyc_count += 1
            if fn.endswith((".pdf", ".tex")):
                print(f"FORBIDDEN FILE: {rel}")
                leak_hits += 1
            if fn.endswith((".md", ".py", ".sh", ".json", ".jsonl", ".cpp")):
                if fn == "check_hygiene.py":
                    continue
                try:
                    txt = open(full, "r", encoding="utf-8", errors="ignore").read()
                except Exception:
                    continue
                for pat in LEAK_PATTERNS:
                    if re.search(pat, txt):
                        print(f"LEAK HIT ({pat}) in {rel}")
                        leak_hits += 1
    return pyc_count, leak_hits


def check_balanced_math(text: str, label: str) -> bool:
    ok = True
    # Strip fenced code blocks and inline code spans before counting $/$$
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    stripped = re.sub(r"`[^`\n]+`", "", stripped)
    # Remove escaped \$
    stripped = stripped.replace("\\$", "")
    dd_count = len(re.findall(r"\$\$", stripped))
    if dd_count % 2 != 0:
        print(f"UNBALANCED $$ in {label}: {dd_count}")
        ok = False
    rem = stripped.replace("$$", "")
    d_count = rem.count("$")
    if d_count % 2 != 0:
        print(f"UNBALANCED $ in {label}: {d_count}")
        ok = False
    if re.search(r">\s*```math", text):
        print(f"FORBIDDEN > ```math in {label}")
        ok = False
    return ok


def check_issue_body(path: str) -> bool:
    txt = open(path, "r", encoding="utf-8").read()
    ok = True
    # Exact 18 ### headers (and zero #### or nested ### inside fenced blocks)
    headers = [ln.strip() for ln in txt.splitlines() if ln.startswith("### ")]
    if headers != EXPECTED_HEADERS:
        print(f"HEADER MISMATCH: got {len(headers)} headers")
        for i, (a, b) in enumerate(zip(headers + [""] * 20, EXPECTED_HEADERS + [""] * 20)):
            if a != b and (a or b):
                print(f"  [{i}] got={a!r} expected={b!r}")
        ok = False
    nested = [ln for ln in txt.splitlines() if ln.startswith("####")]
    if nested:
        print(f"NESTED #### FOUND: {nested[:5]}")
        ok = False
    # Check byte-exact Contributors/Confirmation/Credit consent tail vs _ref_11303.json
    if os.path.exists(REF_PATH):
        ref_body = json.load(open(REF_PATH, encoding="utf-8"))["body"]
        for sec in ["### Contributors", "### Confirmation", "### Credit consent"]:
            m_ref = re.search(rf"({re.escape(sec)}.*?)(?=\n### |\Z)", ref_body, re.S)
            m_cur = re.search(rf"({re.escape(sec)}.*?)(?=\n### |\Z)", txt, re.S)
            if not m_ref or not m_cur or m_ref.group(1).strip() != m_cur.group(1).strip():
                print(f"TAIL MISMATCH in {sec}")
                ok = False
    if not check_balanced_math(txt, path):
        ok = False
    return ok


def main() -> None:
    pyc_count, leak_hits = check_repo()
    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={leak_hits}")
    ok = (pyc_count == 0 and leak_hits == 0)
    for md in ["README.md", "proof.md", "log.md"]:
        p = os.path.join(ROOT, md)
        if os.path.exists(p):
            if not check_balanced_math(open(p, encoding="utf-8").read(), md):
                ok = False
    if len(sys.argv) > 1 and sys.argv[1] == "--issue":
        if not check_issue_body(sys.argv[2]):
            ok = False
    if not ok:
        sys.exit(1)
    print("HYGIENE_OK=1")


if __name__ == "__main__":
    main()
