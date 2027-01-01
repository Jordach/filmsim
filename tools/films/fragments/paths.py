"""paths.py PDF PAGE [left top right bottom]: curves, lines, rects and images on a page in points (y from the top), as trace_datasheet.py counts them."""
import sys, pdfplumber
pdf, page, *b = sys.argv[1:]; b = list(map(float, b)) or [0, 0, 1e4, 1e4]
with pdfplumber.open(pdf) as d:
    p = d.pages[int(page) - 1]; print("size", p.width, p.height)
    inside = lambda o: o["x0"] >= b[0] - 1 and o["x1"] <= b[2] + 1 and o["top"] >= b[1] - 1 and o["bottom"] <= b[3] + 1
    for kind in ("curves", "lines", "rects", "images"):
        objs = [(i, o) for i, o in enumerate(getattr(p, kind)) if inside(o)]
        print(f"-- {kind}: {len(objs)}")
        for i, o in objs[:150]:
            print(i, *(f"{o[k]:.1f}" for k in ("x0", "top", "x1", "bottom")), f"n={len(o.get('pts') or [])}", o.get("stroking_color"), o.get("linewidth"), "fill" if o.get("fill") else "")
    print("-- words"); print(" ".join(f"{w['text']}@{w['x0']:.0f},{w['top']:.0f}" for w in p.extract_words() if inside(w))[:6000])
