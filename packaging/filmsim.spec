# Used by tools/package_windows.py: two programs, filmsim-gui.exe and filmsim.exe, that share one folder.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

here = Path(SPECPATH)
commit = Path(DISTPATH) / "commit.txt"  # from package_windows.py, shown with the version
common = dict(
    datas=[(str(here.parent / "presets"), "presets"), (str(here.parent / "LICENSE"), "."), *([(str(commit), ".")] if commit.is_file() else []),
           *copy_metadata("filmsim"), *collect_data_files("filmsim", includes=["**/*.csv", "**/*.cl"])],
    hiddenimports=collect_submodules("filmsim"),
    hookspath=[str(here / "hooks")],
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "numba_cuda", "PyQt5", "PyQt6"],
)
parts = []
for name, script, console in (("filmsim-gui", "gui.py", False), ("filmsim", "cli.py", True)):
    a = Analysis([str(here / script)], **common)
    a.datas = [d for d in a.datas if Path(d[0]).name != "direct_url.json"]  # pip's note of the folder it was built in, with the user's name
    exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name=name, console=console, upx=False)
    parts += [exe, a.binaries, a.datas]
COLLECT(*parts, name="filmsim", upx=False)
