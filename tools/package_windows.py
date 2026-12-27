"""Make the Windows package: ``python tools/package_windows.py``

Installs the app and PyInstaller into an environment of their own, builds, tries the result out on a
small picture and by opening the window unseen, and zips it.  Everything goes to a new folder ``dist/<version>-<time>``; older ones are left alone.
"""

from __future__ import annotations

import json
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


# what pip installs for the build only
BUILD_ONLY = {"pip", "altgraph", "pefile", "pyinstaller-hooks-contrib", "pywin32-ctypes"}
# packages whose wheels lack the licence text, and the files in packaging/licenses that hold it
OWN_TEXTS = {"pyside6-essentials": ("LGPL-3.0.txt", "GPL-3.0.txt"), "shiboken6": ("LGPL-3.0.txt", "GPL-3.0.txt"), "siphash24": ("Apache-2.0.txt",)}
# texts that a wheel lacks, besides its own: pyopencl's holds Khronos' OpenCL loader
MORE_TEXTS = {"pyopencl": ("Apache-2.0.txt",)}
# Anaconda's Python brings libraries of its own. Those without a licence text in Anaconda's package, and those that need none:
# python's is copied anyway, sqlite is in the public domain, the others are Microsoft's runtime
CONDA_TEXTS = {"tbb": "Apache-2.0.txt", "libmpdec": "libmpdec.txt"}
CONDA_NONE = {"python", "sqlite", "ucrt", "vs2015_runtime", "vc14_runtime", "vcomp14"}
LIST_PACKAGES = """
import importlib.metadata as m, json, re, sys
out = []
for d in m.distributions():
    i = d.metadata
    urls = dict(u.split(", ", 1) for u in i.get_all("Project-URL") or [])
    out.append({
        "name": re.sub("[-_.]+", "-", i["Name"]).lower(), "version": d.version,
        "licence": i.get("License-Expression") or (i.get("License") or "").strip().split("\\n")[0] or "see its folder",
        "url": urls.get("Repository") or urls.get("Source") or i.get("Home-page") or "https://pypi.org/project/" + i["Name"],
        "files": [str(d.locate_file(f)) for f in d.files or [] if ".dist-info" in str(f) and re.search("licen[cs]e|copying|notice|authors", str(f).split(".dist-info")[1], re.I)],
    })
print(json.dumps({"base": sys.base_prefix, "python": sys.version.split()[0], "packages": out}))
"""


# the project's files that go into the package, to run it with Python if the programs fail
SOURCE = ("src", "presets", "schemas", "tools", "tests", "packaging", "docs", "pyproject.toml", "README.md", "LICENSE", "do-windows-release.cmd")


def add_source(source: Path, app: Path, versions: str) -> None:
    for name in SOURCE:
        f, to = source / name, app / "source" / name
        if f.is_dir():
            shutil.copytree(f, to, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        else:
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, to)
    (app / "source" / "tested-versions.txt").write_text(versions, encoding="utf-8")
    guide = (source / "packaging" / "if-it-does-not-start.txt").read_text(encoding="utf-8")
    (app / "If filmsim does not start.txt").write_text(guide, encoding="utf-8", newline="\r\n")


def add_conda_licences(base: Path, internal: Path, own: Path, to: Path) -> list[str]:
    """The same for the DLLs that come from Anaconda.  Python from python.org has the licences of its DLLs in its own licence."""
    if not (base / "conda-meta").is_dir():
        return []
    owners: dict[str, dict[str, dict]] = {}
    for f in (base / "conda-meta").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        for name in d.get("files", []):
            if name.lower().endswith(".dll"):
                owners.setdefault(name.rsplit("/", 1)[-1].lower(), {})[d["name"]] = d
    used = {}
    for dll in internal.glob("*.dll"):
        if dll.name.lower().startswith("api-ms-"):  # Windows' own
            continue
        found = owners.get(dll.name.lower())
        if not found:
            raise SystemExit(f"{dll.name}: not known which library it belongs to, so its licence is missing")
        if not CONDA_NONE & found.keys():
            used |= found
    lines = []
    for name, d in sorted(used.items()):
        folder = Path(d.get("extracted_package_dir") or base / "pkgs" / f"{name}-{d['version']}-{d['build']}") / "info" / "licenses"
        texts = [f for f in folder.rglob("*") if f.is_file()] or ([own / CONDA_TEXTS[name]] if name in CONDA_TEXTS else [])
        if not texts:
            raise SystemExit(f"{name} {d['version']} has no licence text in {folder}: add it to packaging/licenses and CONDA_TEXTS")
        (to / name).mkdir(parents=True, exist_ok=True)
        for f in texts:
            shutil.copy(f, to / name / f.name)
        lines.append(f"{name} {d['version']}: {d.get('license') or 'see its folder'}, from Anaconda")
    return lines


def add_licences(python: Path, own: Path, to: Path) -> str:
    """Copy the licence of every library in the package, as it came with the installed version, to ``to``.  Returns the versions, for pip."""
    found = json.loads(subprocess.run([str(python), "-I", "-c", LIST_PACKAGES], check=True, capture_output=True, text=True, encoding="utf-8").stdout)
    lines = ["filmsim is under the MIT licence, see LICENSE.txt. It contains these libraries, their licences are in the folders here.", ""]
    base = Path(found["base"])
    python_text = next((p for p in (base / "LICENSE_PYTHON.txt", base / "LICENSE.txt") if p.is_file()), None)
    if python_text is None:
        raise SystemExit(f"no licence of Python in {base}")
    (to / "python").mkdir(parents=True)
    shutil.copy(python_text, to / "python" / "LICENSE.txt")
    shutil.copy(own.parents[1] / "LICENSE", to / "LICENSE.txt")
    versions = []
    lines.append(f"python {found['python']}: PSF-2.0, https://www.python.org")
    for p in sorted(found["packages"], key=lambda p: p["name"]):
        if p["name"] in BUILD_ONLY or p["name"] == "filmsim":
            continue
        texts = {Path(f).as_posix().split(".dist-info/")[1].removeprefix("licenses/"): Path(f) for f in p["files"]}
        if p["name"] in OWN_TEXTS:  # instead of what is there: for Qt that is only the commercial licence, which isn't the one used
            texts = {n: own / n for n in OWN_TEXTS[p["name"]]}
        texts |= {n: own / n for n in MORE_TEXTS.get(p["name"], ())}
        if not texts:
            raise SystemExit(f"{p['name']} {p['version']} has no licence text: add it to packaging/licenses and OWN_TEXTS")
        for name, f in texts.items():
            target = to / p["name"] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, target)
        versions.append(f"{p['name']}=={p['version']}\n")
        lines.append(f"{p['name']} {p['version']}: {p['licence']}, {p['url']}")
    lines += add_conda_licences(base, to.parent / "_internal", own, to)
    lines += ["", "Qt and PySide6 are used under the LGPL 3. Their files are in _internal/PySide6 and _internal/shiboken6 and can be replaced by your own build.",
              "Source of Qt: https://download.qt.io/official_releases/qt/ and of PySide6: https://download.qt.io/official_releases/QtForPython/pyside6/",
              "LibRaw (_internal/rawpy/raw_r.dll) is used under the LGPL 2.1. Source: https://github.com/LibRaw/LibRaw, as built by https://github.com/letmaik/rawpy"]
    (to / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "".join(versions)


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
    if commit:
        (out / "commit.txt").write_text(commit, encoding="utf-8")
    run(python, "-m", "PyInstaller", "--noconfirm", "--log-level", "WARN", "--distpath", out, "--workpath", out / "work", source / "packaging" / "filmsim.spec", env=env, cwd=out)

    app = out / "filmsim"
    versions = add_licences(python, source / "packaging" / "licenses", app / "licenses")
    add_source(source, app, versions)
    picture = "from PIL import Image; Image.linear_gradient('L').resize((900, 600)).convert('RGB').save('try-in.png')"
    run(python, "-c", picture, cwd=out)
    run(app / "filmsim.exe", "render", "session-example", "--input", out / "try-in.png", "-o", out / "try.png", env=env, cwd=out, timeout=MOST_S)
    if not (out / "try.png").is_file():
        print("the packaged app made no picture", file=sys.stderr)
        return 1
    # with settings of its own, so that the user's stay as they are
    run(app / "filmsim-gui.exe", "--check", env={**env, "QT_QPA_PLATFORM": "offscreen", "FILMSIM_USER_DIR": str(out / "try-settings")}, cwd=out, timeout=MOST_S)
    installed = subprocess.run([str(python), "-I", "-c", "import importlib.metadata as m; print(m.version('filmsim'))"], check=True, capture_output=True, text=True).stdout.strip()  # 0.2.0-beta1 becomes 0.2.0b1
    log = (out / "try-settings" / "filmsim.log").read_text(encoding="utf-8")
    print(log)
    if f"filmsim {installed}" not in log or "ERROR" in log or "CRITICAL" in log:
        print("the packaged app's log is wrong", file=sys.stderr)
        return 1
    # what that compiled is for this processor only
    left = shutil.ignore_patterns("*.nbi", "*.nbc")
    shutil.copytree(app, out / "zip" / "filmsim", ignore=left)
    name = shutil.make_archive(str(out / "-".join(x for x in ("filmsim", version, commit, "windows") if x)), "zip", out / "zip", "filmsim")
    print(f"{name}: {os.path.getsize(name) / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
