#!/usr/bin/env python3
"""Build or verify SHA-256 manifest.json for the PC-2232 repository."""
from __future__ import annotations

import hashlib
import json
import os
import sys

if not __debug__:
    sys.exit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN_PATH = os.path.join(ROOT, "manifest.json")
SKIP_DIRS = {".git", "__pycache__"}
SKIP_FILES = {"manifest.json"}
FORBID_EXTS = {".pdf", ".tex", ".pyc", ".pyo"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files() -> dict:
    files = {}
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
        for fn in sorted(fns):
            if fn in SKIP_FILES:
                continue
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, ROOT).replace(os.sep, "/")
            if rel.startswith("cpp/crosscheck") and not rel.endswith(".cpp"):
                continue  # compiled binary is ephemeral
            _, ext = os.path.splitext(fn)
            if ext.lower() in FORBID_EXTS:
                raise RuntimeError(f"Forbidden file in repo: {rel}")
            files[rel] = {"sha256": sha256_file(full), "bytes": os.path.getsize(full)}
    return files


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "build"
    files = collect_files()
    if mode == "build":
        doc = {
            "problem": "PC-2232",
            "id": "PC-002232",
            "file_count": len(files),
            "files": files,
        }
        with open(MAN_PATH, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"MANIFEST BUILT: {len(files)} files -> {MAN_PATH}")
    elif mode == "verify":
        with open(MAN_PATH, "r", encoding="utf-8") as f:
            doc = json.load(f)
        if doc["files"] != files:
            missing = set(doc["files"]) - set(files)
            extra = set(files) - set(doc["files"])
            changed = [k for k in set(doc["files"]) & set(files) if doc["files"][k] != files[k]]
            print(f"MANIFEST MISMATCH: missing={missing}, extra={extra}, changed={changed}")
            sys.exit(1)
        print(f"MANIFEST VERIFIED: {len(files)} files OK")
    else:
        print(f"Unknown mode: {mode}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
