"""Build and verify the submission archives (run from anywhere).

  python3 code/tools/package.py code --run final-500-v2  # -> ./code.zip
  python3 code/tools/package.py transcript                # -> ./agent-trace.zip and ./chat_transcript.zip

code.zip: the contents of code/ (so evaluation/evaluation.md sits at the archive root), plus the
final run's traces and usage ledger; without caches, logs, other runs, __pycache__, the dataset or
any generated submission file. The archive is test-extracted and scanned for secrets.

chat_transcript.zip: log.txt + agent-trace.zip at the root. agent-trace.zip holds the Claude Code
session JSONL files for this checkout, with email addresses redacted in the staged copies.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
REPO = CODE.parent
SECRET = re.compile(rb"sk-ant-[A-Za-z0-9_-]{10,}|ANTHROPIC_API_KEY\s*=\s*\S+|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
                    rb"ghp_[A-Za-z0-9]{20,}|xox[bp]-[A-Za-z0-9-]{10,}")
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SKIP_DIRS = {"__pycache__", "cache", "logs", ".venv", "node_modules", ".pytest_cache"}


def _move_aside(p: Path) -> None:
    if p.exists():
        old = p.with_suffix(p.suffix + ".prev")
        if old.exists():
            old.unlink()
        p.rename(old)
        print(f"moved earlier {p.name} aside -> {old.name}")


def build_code(run_id: str) -> Path:
    run = CODE / "runs" / run_id
    if not (run / "traces").is_dir():
        sys.exit(f"run {run} has no traces/")
    for req in ("evaluation/evaluation.md", "evaluation/usage_report.md", "README.md", "main.py", "requirements.txt"):
        if not (CODE / req).exists() or (CODE / req).stat().st_size == 0:
            sys.exit(f"missing or empty: code/{req}")
    stage = REPO / "submission-stage"
    if stage.exists():
        shutil.rmtree(stage)
    for src in CODE.rglob("*"):
        rel = src.relative_to(CODE)
        parts = set(rel.parts)
        if parts & SKIP_DIRS or src.suffix in {".pyc", ".prev"} or src.name in {".env", ".DS_Store"}:
            continue
        if rel.parts[0] == "runs" and (len(rel.parts) < 2 or rel.parts[1] != run_id):
            continue
        if src.name == "output.csv":
            continue
        dst = stage / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    out = REPO / "code.zip"
    _move_aside(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(stage).as_posix())
    _verify_zip(out, must=["evaluation/evaluation.md", "evaluation/usage_report.md", "README.md", "main.py",
                           "requirements.txt", f"runs/{run_id}/llm_calls.jsonl"])
    return out


def _verify_zip(path: Path, must: list[str]) -> None:
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            sys.exit(f"{path.name}: corrupt member {bad}")
        names = z.namelist()
        missing = [m for m in must if m not in names]
        if missing:
            sys.exit(f"{path.name}: missing {missing}")
        nested = [n for n in names if n.endswith(".zip")]
        hits = [n for n in names if SECRET.search(z.read(n))]
        with tempfile.TemporaryDirectory() as t:
            z.extractall(t)
    if path.name == "code.zip" and nested:
        sys.exit(f"code.zip must not contain archives: {nested}")
    if hits:
        sys.exit(f"{path.name}: possible secrets in {hits}")
    size = path.stat().st_size / 1e6
    print(f"{path.name}: {len(names)} files, {size:.1f} MB, extracts cleanly, no secrets found")


def build_transcript() -> Path:
    log = REPO / "log.txt"
    if not log.exists():
        sys.exit("log.txt missing at repo root")
    stage = REPO / "agent-trace"
    if stage.exists():
        shutil.rmtree(stage)
    dst = stage / "claude-code"
    dst.mkdir(parents=True)
    proj = Path.home() / ".claude" / "projects"
    n_files = n_redacted = 0
    for d in proj.iterdir() if proj.exists() else []:
        for f in d.glob("*.jsonl"):
            data = f.read_bytes()
            if b"hackerrank-orchestrate" not in data and b"/upstream" not in data:
                continue                         # not this challenge's session
            red, k = EMAIL.subn(b"<email redacted>", data)
            (dst / f.name).write_bytes(red)
            n_files += 1
            n_redacted += k
            sub = d / f.stem                     # subagent / tool-result files of the same session
            if sub.is_dir():
                for g in sub.rglob("*"):
                    if g.is_file():
                        t = dst / f.stem / g.relative_to(sub)
                        t.parent.mkdir(parents=True, exist_ok=True)
                        rb, k2 = EMAIL.subn(b"<email redacted>", g.read_bytes())
                        t.write_bytes(rb)
                        n_redacted += k2
    if not n_files:
        sys.exit("no Claude Code session files found for this checkout")
    trace_zip = REPO / "agent-trace.zip"
    _move_aside(trace_zip)
    with zipfile.ZipFile(trace_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(REPO).as_posix())
    _verify_zip(trace_zip, must=[])
    out = REPO / "chat_transcript.zip"
    _move_aside(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(log, "log.txt")
        z.write(trace_zip, "agent-trace.zip")
    _verify_zip(out, must=["log.txt", "agent-trace.zip"])
    print(f"staged {n_files} session file(s); redacted {n_redacted} email occurrences in the staged copies")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["code", "transcript"])
    ap.add_argument("--run", default="final-500-v2")
    a = ap.parse_args()
    build_code(a.run) if a.what == "code" else build_transcript()
