"""Make the Windows package: ``python tools/package_windows.py``

Installs the app and PyInstaller into an environment of their own, builds, tries the result out on a
small picture and by opening the window unseen, and zips it.  Everything goes to a new folder ``dist/<version>-<time>``; older ones are left alone.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MOST_S = 600  # for the first render, which compiles the loops


def run(*args, **k) -> None:
    print(">", " ".join(map(str, args)), flush=True)
    subprocess.run([str(a) for a in args], check=True, **k)


def main(source: Path = REPO, commit: str = "") -> int:
    """``source``: the project's files to package; ``commit`` goes into the name of the zip."""
    if sys.platform != "win32":
        print("this makes a Windows package, on Windows", file=sys.stderr)
        return 1
    version = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    out = REPO / "dist" / f"{version}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    # an environment without anything else in it, so that nothing else gets into the package
    run(sys.executable, "-m", "venv", out / "venv")
    python = out / "venv" / "Scripts" / "python.exe"
    run(python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "pyinstaller>=6.10", source)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME") and not k.startswith("FILMSIM_")}
    run(python, "-m", "PyInstaller", "--noconfirm", "--log-level", "WARN", "--distpath", out, "--workpath", out / "work", source / "packaging" / "filmsim.spec", env=env, cwd=out)

    app = out / "filmsim"
    picture = "from PIL import Image; Image.linear_gradient('L').resize((900, 600)).convert('RGB').save('try-in.png')"
    run(python, "-c", picture, cwd=out)
    run(app / "filmsim.exe", "render", "session-example", "--input", out / "try-in.png", "-o", out / "try.png", env=env, cwd=out, timeout=MOST_S)
    if not (out / "try.png").is_file():
        print("the packaged app made no picture", file=sys.stderr)
        return 1
    # with settings of its own, so that the user's stay as they are
    run(app / "filmsim-gui.exe", "--check", env={**env, "QT_QPA_PLATFORM": "offscreen", "FILMSIM_USER_DIR": str(out / "try-settings")}, cwd=out, timeout=MOST_S)
    # what that compiled is for this processor only
    left = shutil.ignore_patterns("*.nbi", "*.nbc")
    shutil.copytree(app, out / "zip" / "filmsim", ignore=left)
    name = shutil.make_archive(str(out / "-".join(x for x in ("filmsim", version, commit, "windows") if x)), "zip", out / "zip", "filmsim")
    print(f"{name}: {os.path.getsize(name) / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
