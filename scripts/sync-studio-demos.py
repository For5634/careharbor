#!/usr/bin/env python3
"""Package and sync CareHarbor runtime files to Hugging Face Spaces or ModelScope Studios.

Usage examples:
  # Stage a clean Hugging Face Space bundle locally for inspection
  python scripts/sync-studio-demos.py --target hf --dest target/hf-space-stage

  # Clean-sync into an existing local Space/Studio clone and commit + push
  python scripts/sync-studio-demos.py --target hf --dest ../hf-spaces/careharbor-demo --clean --commit --push
  python scripts/sync-studio-demos.py --target modelscope --dest ../modelscope-studios/careharbor-demo --clean --commit --push
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

TARGET_README_MAP = {
    "hf": ROOT / "deploy" / "hf-space" / "README.md",
    "modelscope": ROOT / "deploy" / "modelscope-studio" / "README.md",
}

RUNTIME_DIRS = (
    "app",
    "alembic",
    "skills",
    "docs/assets",
)

RUNTIME_FILES = (
    "alembic.ini",
    "requirements.txt",
    "run_studio.py",
    ".dockerignore",
    "models/careharbor-qwen2.5-7b-ft/Modelfile",
)

EXCLUDED_SUBTREES = frozenset({
    "app/eval_suite",
    "app/rag_eval",
    "app/harness",
})

EXCLUDED_NAMES = frozenset({
    "__pycache__",
    ".pytest_cache",
    ".DS_Store",
})

PRESERVED_DEST_ENTRIES = frozenset({
    ".git",
    ".gitattributes",
})


def _render_studio_dockerfile(source_dockerfile: Path) -> str:
    """Force STUDIO_MODE=true by default in Space/Studio bundles so port 7860 always boots."""
    text = source_dockerfile.read_text(encoding="utf-8")
    marker = "WORKDIR /app\n"
    studio_env = "WORKDIR /app\nENV STUDIO_MODE=true PORT=7860\n"
    if "ENV STUDIO_MODE=true" not in text and marker in text:
        text = text.replace(marker, studio_env, 1)
    return text


def _should_skip(rel_posix: str, name: str) -> bool:
    if name in EXCLUDED_NAMES or name.endswith((".pyc", ".pyo", ".sqlite3", ".db", ".xlsx")):
        return True
    for excluded in EXCLUDED_SUBTREES:
        if rel_posix == excluded or rel_posix.startswith(excluded + "/"):
            return True
    return False


def _copy_tree(src_root: Path, rel_dir: str, dest_root: Path) -> int:
    src_dir = src_root / rel_dir
    if not src_dir.is_dir():
        return 0
    copied = 0
    for path in sorted(src_dir.rglob("*")):
        rel_posix = path.relative_to(src_root).as_posix()
        if any(_should_skip(rel_posix, part) for part in path.relative_to(src_root).parts):
            continue
        if path.is_dir():
            continue
        target = dest_root / rel_posix
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied += 1
    return copied


def sync_bundle(
    *,
    target: str,
    dest: Path,
    source_root: Path = ROOT,
    clean: bool = False,
) -> dict[str, int | str]:
    if target not in TARGET_README_MAP:
        raise ValueError(f"Unsupported target: {target}")
    readme_src = source_root / TARGET_README_MAP[target].relative_to(ROOT)
    if not readme_src.is_file():
        raise FileNotFoundError(f"Missing target README template: {readme_src}")

    dest.mkdir(parents=True, exist_ok=True)
    removed = 0
    if clean:
        for child in list(dest.iterdir()):
            if child.name in PRESERVED_DEST_ENTRIES:
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed += 1

    copied = 0
    for rel_dir in RUNTIME_DIRS:
        copied += _copy_tree(source_root, rel_dir, dest)

    for rel_file in RUNTIME_FILES:
        src_file = source_root / rel_file
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing required runtime file: {src_file}")
        out_file = dest / rel_file
        out_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, out_file)
        copied += 1

    dockerfile_text = _render_studio_dockerfile(source_root / "Dockerfile")
    (dest / "Dockerfile").write_text(dockerfile_text, encoding="utf-8")
    copied += 1

    shutil.copy2(readme_src, dest / "README.md")
    copied += 1

    return {
        "target": target,
        "dest": str(dest),
        "copiedFiles": copied,
        "removedEntries": removed,
    }


def _run_git(dest: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=dest,
        check=True,
        text=True,
        capture_output=True,
    )
    return proc.stdout.strip()


def commit_and_push(dest: Path, *, message: str, push: bool, remote: str, branch: str) -> dict[str, str | bool]:
    if not (dest / ".git").exists():
        raise RuntimeError(f"Destination is not a Git repository: {dest}")
    _run_git(dest, "add", "-A")
    status = _run_git(dest, "status", "--porcelain")
    if not status:
        return {"committed": False, "pushed": False, "summary": "Working tree clean; nothing to commit."}
    _run_git(dest, "commit", "-m", message)
    commit_sha = _run_git(dest, "rev-parse", "--short", "HEAD")
    if push:
        _run_git(dest, "push", remote, f"HEAD:{branch}")
    return {
        "committed": True,
        "pushed": push,
        "commit": commit_sha,
        "summary": f"Committed {commit_sha}" + (f" and pushed to {remote}/{branch}" if push else ""),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync CareHarbor studio runtime to HF Spaces / ModelScope Studios.")
    parser.add_argument("--target", choices=["hf", "modelscope"], required=True)
    parser.add_argument("--dest", type=Path, required=True, help="Destination directory or local Space/Studio git clone.")
    parser.add_argument("--clean", action="store_true", help="Remove stale files in destination (preserves .git and .gitattributes).")
    parser.add_argument("--commit", action="store_true", help="Stage and commit changes inside destination git repo.")
    parser.add_argument("--push", action="store_true", help="Push committed changes to destination remote (implies --commit).")
    parser.add_argument("--remote", default="origin", help="Git remote name in destination repo (default: origin).")
    parser.add_argument("--branch", default="main", help="Git branch name to push (default: main).")
    parser.add_argument(
        "--message",
        default="sync: upgrade demo to CareHarbor (run_studio.py + multi-agent + observability)",
        help="Git commit message when --commit or --push is set.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = sync_bundle(target=args.target, dest=args.dest, clean=args.clean)
    print(f"Synced CareHarbor ({summary['target']}) -> {summary['dest']} "
          f"(copied={summary['copiedFiles']}, removed={summary['removedEntries']})")
    if args.commit or args.push:
        git_result = commit_and_push(
            args.dest,
            message=args.message,
            push=args.push,
            remote=args.remote,
            branch=args.branch,
        )
        print(git_result["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
