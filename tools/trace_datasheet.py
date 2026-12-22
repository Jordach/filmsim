"""Read curves out of the vector charts in a film maker's datasheet (PDF).

    python tools/trace_datasheet.py tri-x-400 path/to/F-4017.pdf

Needs ``pip install pdfplumber`` (not a dependency of filmsim).  The PDFs are
copyrighted and stay out of the repository; the traced points go to
``tools/film_data/<name>.json``, with their source.

Charts drawn as vector paths give their curves exactly.  Each chart is located
by its frame, and an axis is set by the values at the two ends of that frame.
Check a new sheet by eye first: legends can be wrong (see ``SHEETS``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "film_data"

# frame: left, top, right, bottom in points; x, y: axis values at left/right and bottom/top
D76 = {"page": 8, "frame": (81.4, 63.5, 265.8, 248.0), "x": (-4, 1), "y": (0, 4), "at": np.arange(-3.4, 0.31, 0.1)}
SHEETS = {
    "tri-x-400": {
        "film": "Kodak Professional Tri-X 400 (400TX), 35 mm",
        "source": "Kodak Alaris publication F-4017, revised February 2016",
        "granularity": {"rms_x1000": 17, "net_density": 1.0, "aperture_um": 48, "developer": "HC-110 (B)"},
        "normal": {"developer": "D-76", "tank": "large", "temperature_c": 20, "minutes": 7.75, "contrast_index": 0.56},
        "notes": "The legend of the spectral sensitivity chart has its two densities the wrong way round: the "
                 "lower density needs less exposure, so it is the more sensitive (upper) curve. Used here as such.",
        "charts": {
            # line on the page (its number, see list_paths) → name
            "d76_large_tank": D76 | {"kind": "log H (lux·s) → diffuse density", "curves": {2: "6", 3: "8", 4: "10", 1: "12"}},
            "log_sensitivity": {"page": 7, "frame": (86.9, 291.7, 287.4, 443.0), "x": (250, 750), "y": (0, 4),
                                "at": np.arange(380, 666, 5), "kind": "nm → log10 1/(erg/cm²)",
                                "curves": {2: "0.3 above fog", 3: "1.0 above fog"}},
            "mtf_d76": {"page": 7, "frame": (84.8, 76.0, 287.3, 228.8), "x": (0, np.log10(600)), "y": (0, np.log10(200)),
                        "at": np.log10([2.5, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70]), "log": True,
                        "kind": "cycles/mm → response", "curves": {0: "mtf"}},
        },
    },
}


def polyline(path, steps: int = 24) -> np.ndarray:
    """Points along a PDF path, with its Bézier segments sampled."""
    pts: list = []
    for op, *p in path:
        if op in ("m", "l"):
            pts.append(p[0])
        elif op == "c":
            a, b, c, d = (np.array(v, float) for v in (pts[-1], *p))
            for t in np.linspace(0, 1, steps + 1)[1:]:
                pts.append(tuple((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t**3 * d))
        elif op != "h":
            raise ValueError(f"unsupported path operator {op!r}")
    return np.array(pts, float)


def list_paths(page) -> None:
    for i, c in enumerate(page.curves):
        print(f"{i:3} x {c['x0']:.1f}–{c['x1']:.1f}  y {c['top']:.1f}–{c['bottom']:.1f}  dash {c.get('dash')}")


def trace(page, chart: dict) -> dict[str, list[list[float]]]:
    x0, top, x1, bottom = chart["frame"]
    out = {}
    for index, name in chart["curves"].items():
        q = polyline(page.curves[index]["path"])
        x = chart["x"][0] + (q[:, 0] - x0) / (x1 - x0) * (chart["x"][1] - chart["x"][0])
        y = chart["y"][0] + (bottom - q[:, 1]) / (bottom - top) * (chart["y"][1] - chart["y"][0])
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
        at = np.asarray(chart["at"], float)
        at = at[(at >= x[0]) & (at <= x[-1])]
        v = np.interp(at, x, y)
        if chart.get("log"):
            at, v = 10**at, 10**v
        out[name] = [[round(float(a), 3), round(float(b), 4)] for a, b in zip(at, v, strict=True)]
    return out


def main(name: str, pdf: str) -> None:
    import pdfplumber

    sheet = dict(SHEETS[name])
    charts = sheet.pop("charts")
    with pdfplumber.open(pdf) as d:
        sheet["charts"] = {k: {"axes": c["kind"], "curves": trace(d.pages[c["page"] - 1], c)} for k, c in charts.items()}
    DATA.mkdir(exist_ok=True)
    text = json.dumps(sheet, indent=1, ensure_ascii=False)
    import re

    text = re.sub(r"\[\s+(-?[\d.e-]+),\s+(-?[\d.e-]+)\s+\]", r"[\1, \2]", text)  # one point per line
    (DATA / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SHEETS:
        sys.exit(f"usage: trace_datasheet.py {{{','.join(SHEETS)}}} datasheet.pdf")
    main(sys.argv[1], sys.argv[2])
