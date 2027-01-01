"""fit.py TOOL NAME [NAME ...]: fit films, each in its own process, at most 15 at a time over all agents."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
J = Path(__file__).resolve().parent; W = Path(r"C:\Users\Jordach\Desktop\Dev\rawdev\.claude\worktrees\missing-film-stocks")
ENV = os.environ | {"PYTHONPATH": "src", "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "FILM_FRAGMENTS": str(J / "fragments"), "PYTHONUTF8": "1"}
def slot():
    while True:
        for i in range(15):
            p = J / "slots" / str(i)
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd); return p
            except FileExistsError:
                try:
                    if time.time() - p.stat().st_mtime > 3600: p.unlink()
                except OSError: pass
            except PermissionError: pass
        time.sleep(1)
def run(tool, name):
    p = slot(); t = time.time(); log = J / "logs" / f"{name}.log"
    try:
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, f"tools/{tool}", "--fit", name], cwd=W, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    finally:
        p.unlink()
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-4:]
    print(f"== {name}: {'ok' if r.returncode == 0 else 'FAILED'} in {time.time() - t:.0f} s, log {log}\n   " + "\n   ".join(x[:300] for x in tail), flush=True)
    return r.returncode
tool, *names = sys.argv[1:]
with ThreadPoolExecutor(len(names)) as ex: sys.exit(max(ex.map(lambda n: run(tool, n), names)))
