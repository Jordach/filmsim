"""overlay.py NAME PDF OUTDIR: draws the traced points of tools/film_data/NAME.json back on the sheet, one picture per chart, to check them by eye."""
import json, sys, os
from pathlib import Path
W = Path(r"C:\Users\Jordach\Desktop\Dev\rawdev\.claude\worktrees\missing-film-stocks"); sys.path.insert(0, str(W / "tools"))
import numpy as np, pypdfium2, pypdfium2.raw as raw
from PIL import Image, ImageDraw
import trace_datasheet as t
name, pdf, out = sys.argv[1:4]; Path(out).mkdir(parents=True, exist_ok=True)
data = json.loads((W / f"tools/film_data/{name}.json").read_text(encoding="utf-8"))["charts"]
INK = [(255, 0, 0), (0, 160, 0), (0, 0, 255), (255, 0, 255), (0, 170, 190), (230, 130, 0), (120, 60, 0), (90, 90, 255)]
def back(v, ticks):
    a = np.array(sorted(ticks, key=lambda q: q[1]), float); v = np.asarray(v, float)
    i = np.clip(np.searchsorted(a[:, 1], v) - 1, 0, len(a) - 2); return a[i, 0] + (v - a[i, 1]) * (a[i + 1, 0] - a[i, 0]) / (a[i + 1, 1] - a[i, 1])
for key, ch in t.SHEETS[name]["charts"].items():
    if key not in data or "strip" in ch or "minutes" in ch: continue
    doc = pypdfium2.PdfDocument(pdf); page = doc[ch["page"] - 1]; w, h = page.get_size(); z = 2.5
    if "images" in ch or "colours" in ch:
        if "clip" in ch: im = Image.fromarray((t.rendered(pdf, ch["page"], ch["clip"])[0][0] * 255).astype("uint8")).convert("RGB")
        elif "image" in ch or "grid" in ch:
            objs = [o for o in page.get_objects() if o.type == raw.FPDF_PAGEOBJ_IMAGE]; im = objs[ch.get("image", ch.get("grid"))].get_bitmap().to_pil().convert("RGB")
        else: continue
        xt, yt, s, off = ch["x_ticks"], ch["y_ticks"], 1, (0, 0)
    else:
        im = page.render(scale=z).to_pil().convert("RGB"); s, off = z, (0, 0)
        if "frame" in ch: x0, top, x1, bot = ch["frame"]
        xt = ch.get("x_ticks") or tuple(zip((x0, x1), ch["x"])); yt = ch.get("y_ticks") or tuple(zip((bot, top), ch["y"]))
    d = ImageDraw.Draw(im); allp = []
    for i, (c, pts) in enumerate(data[key]["curves"].items()):
        a = np.array(pts, float); x, y = a[:, 0], a[:, 1]
        if ch.get("log"): x, y = np.log10(x), np.log10(np.maximum(y, 1e-6))
        if ch.get("log_x"): x = np.log10(x)
        q = np.stack([back(x, xt), back(y, yt)], 1) * s
        for u, v in q: d.ellipse([u - 2, v - 2, u + 2, v + 2], outline=INK[i % 8])
        d.text((q[len(q) // 2][0] + 5, q[len(q) // 2][1] - 12), c, fill=INK[i % 8]); allp += q.tolist()
    a = np.array(allp); l, tp = np.maximum(a.min(0) - 60 * max(s / 2, 1), 0); r, b = a.max(0) + 60 * max(s / 2, 1)
    im = im.crop((int(l), int(tp), int(min(r, im.width)), int(min(b, im.height))))
    if max(im.size) < 700: im = im.resize((im.width * 2, im.height * 2))
    p = Path(out) / f"{name}-{key}.png"; im.save(p); print(p, im.size)
