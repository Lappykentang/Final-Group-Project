"""
preview_pptx.py — render each slide of a .pptx to a PNG by reading the actual
shape geometry/colors/text with python-pptx (no LibreOffice needed). Faithful
for POSITIONS/SIZES/overlaps; text is approximate (for overflow checks).
Usage: python preview_pptx.py ../../Team2_Final_Presentation.pptx
"""
import sys, textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from pptx import Presentation
from pptx.util import Emu
from pptx.enum.shapes import MSO_SHAPE_TYPE
from PIL import Image

EMUIN = 914400
path = Path(sys.argv[1])
prs = Presentation(str(path))
SW = prs.slide_width / EMUIN
SH = prs.slide_height / EMUIN
OUT = path.parent / "_preview"
OUT.mkdir(exist_ok=True)


def hexof(color, default=None):
    try:
        return "#" + str(color.rgb)
    except Exception:
        return default


for idx, slide in enumerate(prs.slides, 1):
    fig, ax = plt.subplots(figsize=(SW, SH), dpi=110)
    ax.set_xlim(0, SW); ax.set_ylim(SH, 0); ax.axis("off")
    # background
    try:
        bg = "#" + str(slide.background.fill.fore_color.rgb)
    except Exception:
        bg = "#FFFFFF"
    ax.add_patch(Rectangle((0, 0), SW, SH, facecolor=bg, edgecolor="none", zorder=0))

    for sh in slide.shapes:
        x, y = sh.left / EMUIN, sh.top / EMUIN
        w, h = (sh.width or 0) / EMUIN, (sh.height or 0) / EMUIN
        # picture
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            try:
                im = Image.open(sh.image.blob and __import__("io").BytesIO(sh.image.blob))
                ax.imshow(im, extent=(x, x + w, y + h, y), zorder=3, aspect="auto")
            except Exception:
                ax.add_patch(Rectangle((x, y), w, h, facecolor="#cccccc", zorder=3))
            continue
        # table
        if sh.has_table:
            ax.add_patch(Rectangle((x, y), w, h, facecolor="none",
                         edgecolor="#999999", lw=0.8, zorder=2))
            tbl = sh.table
            rows = len(tbl.rows)
            for ri in range(rows):
                ry = y + h * ri / rows
                ax.plot([x, x + w], [ry, ry], color="#bbbbbb", lw=0.4, zorder=2)
                txt = " | ".join(c.text for c in tbl.rows[ri].cells)
                ax.text(x + 0.05, ry + h / rows / 2, txt[:70], fontsize=6.5,
                        va="center", ha="left", zorder=4, color="#222222")
            continue
        # autoshape fill
        fc = None
        try:
            if sh.fill.type is not None:
                fc = hexof(sh.fill.fore_color)
        except Exception:
            fc = None
        if fc:
            ax.add_patch(FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0,rounding_size=0.05",
                         facecolor=fc, edgecolor="none", zorder=1))
        # text (advance a y-cursor per wrapped line so multi-paragraph boxes
        # render vertically, like PowerPoint)
        if sh.has_text_frame and sh.text_frame.text.strip():
            cursor = y + 0.06
            for p in sh.text_frame.paragraphs:
                runs = p.runs
                if not runs:
                    continue
                s = "".join(r.text for r in runs)
                f0 = runs[0].font
                fs = (f0.size.pt if f0.size else 16)
                col = hexof(f0.color, "#2B2622")
                bold = bool(f0.bold)
                cpl = max(4, int(w / (fs * 0.0095)))
                lines = textwrap.wrap(s, cpl) or [""]
                al = {1: "left", 2: "center", 3: "right"}.get(
                    int(p.alignment) if p.alignment else 1, "left")
                hx = x + (w / 2 if al == "center" else (w - 0.1 if al == "right" else 0.08))
                lh = fs / 72.0 * 1.18  # line height in inches
                for ln in lines:
                    ax.text(hx, cursor, ln, fontsize=fs * 0.62, color=col,
                            ha=al, va="top", zorder=5,
                            weight="bold" if bold else "normal",
                            family="serif" if (f0.name or "").startswith("Geo") else "sans-serif")
                    cursor += lh
                cursor += fs / 72.0 * 0.45  # paragraph space-after
                if cursor > y + h + 0.4:  # overflow marker
                    ax.plot([x, x + w], [y + h, y + h], color="red", lw=0.8, zorder=6)
    fig.savefig(OUT / f"slide-{idx:02d}.png", dpi=110, bbox_inches="tight",
                pad_inches=0)
    plt.close(fig)
print("wrote", len(prs.slides._sldIdLst), "preview PNGs to", OUT)
