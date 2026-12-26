"""Make a Windows release: ``do-windows-release.cmd`` in the project's folder, or ``python tools/release_windows.py``

Checks that everything is committed, runs ruff and all tests, and then makes the package from a clean copy of the
commit (package_windows.py).  Stops at the first thing that is wrong.  It doesn't commit, tag or upload anything.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import package_windows

REPO = package_windows.REPO
AT_ONCE = 4  # each test process uses several threads itself
ONE_AFTER_ANOTHER = ("test_gpu.py", "test_gpu_film.py")  # they share the graphics card


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True, encoding="utf-8").stdout.rstrip()


def run_tests() -> bool:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FILMSIM_")}
    env["PYTHONPATH"] = str(REPO / "src")  # in a worktree too, where the installed package is another checkout

    def one(files: list[Path]) -> bool:
        t = time.monotonic()
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *map(str, files)], cwd=REPO, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        lines = r.stdout.strip().splitlines() or ["no output"]
        text = lines[-1] if r.returncode == 0 else r.stdout
        print(f"{'ok    ' if r.returncode == 0 else 'FAILED'} {' '.join(f.name for f in files)} ({time.monotonic() - t:.0f} s): {text}", flush=True)
        return r.returncode == 0

    files = sorted((REPO / "tests").glob("test_*.py"), key=lambda f: -f.stat().st_size)
    jobs = [[f for f in files if f.name in ONE_AFTER_ANOTHER], *([f] for f in files if f.name not in ONE_AFTER_ANOTHER)]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        return all(list(pool.map(one, jobs)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Make a Windows release")
    ap.add_argument("--skip-tests", action="store_true", help="only when they have just passed for this commit")
    args = ap.parse_args()
    if sys.platform != "win32":
        print("this makes a Windows package, on Windows", file=sys.stderr)
        return 1
    changed = git("status", "--porcelain")
    if changed:
        print(f"Commit these first, a release is made from a commit:\n{changed}", file=sys.stderr)
        return 1
    commit = git("rev-parse", "--short", "HEAD")
    print(f"Release of {commit} on {git('branch', '--show-current') or 'no branch'}: {git('log', '-1', '--format=%s')}", flush=True)
    if args.skip_tests:
        print("Tests skipped", flush=True)
    else:
        if subprocess.run([sys.executable, "-m", "ruff", "check", "src", "tests", "tools", "packaging"], cwd=REPO).returncode:
            return 1
        if not run_tests():
            print("Tests failed, no package made", file=sys.stderr)
            return 1
    # a clean copy: the project's folder may hold files left by an older build
    with tempfile.TemporaryDirectory(prefix="filmsim-release-") as tmp:
        git("archive", "--format=zip", "-o", str(Path(tmp) / "source.zip"), commit)
        with zipfile.ZipFile(Path(tmp) / "source.zip") as z:
            z.extractall(Path(tmp) / "source")
        return package_windows.main(Path(tmp) / "source", commit)


if __name__ == "__main__":
    sys.exit(main())
