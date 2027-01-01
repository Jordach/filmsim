"""page.py PDF PAGE OUT.png [DPI] [left top right bottom, in points]: a page, or part of it, as a picture."""
import sys, pypdfium2
pdf, page, out, *r = sys.argv[1:]; dpi = float(r[0]) if r else 110
p = pypdfium2.PdfDocument(pdf)[int(page) - 1]; w, h = p.get_size(); crop = (0, 0, 0, 0)
if len(r) > 1: l, t, x, b = map(float, r[1:5]); crop = (l, h - b, w - x, t)
p.render(scale=dpi / 72, crop=crop).to_pil().convert("RGB").save(out); print(w, h)
