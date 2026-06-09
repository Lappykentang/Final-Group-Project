"""
build_deck.py — Team 2 final-project presentation (Drought Severity Prediction).
Drought-informed palette (earth / terracotta / teal), Georgia + Calibri.
Output: ../../Team2_Final_Presentation.pptx
All numbers come from the report / Kaggle CSV / logs (no invented values).
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
FIGS = REPO / "report" / "figs"
OUT = REPO / "Team2_Final_Presentation.pptx"

# ---------------- palette ----------------
DARK   = "2E2A26"   # espresso earth (dark slides)
DARK2  = "3B362F"   # card on dark
CREAM  = "F4EFE6"   # warm cream (content slides)
CARD   = "FFFFFF"   # white card
TERRA  = "BC5B3C"   # terracotta (primary accent)
TEAL   = "2F6E6B"   # deep teal (secondary / neural)
AMBER  = "D69A3C"   # warm amber (highlight)
INK    = "2B2622"   # dark text
MUTE   = "8C7E6E"   # muted brown-grey
WHITE  = "FFFFFF"
HEAD = "Georgia"
BODY = "Calibri"

EMUIN = 914400
SW, SH = 13.333, 7.5

prs = Presentation()
prs.slide_width  = Emu(int(SW * EMUIN))
prs.slide_height = Emu(int(SH * EMUIN))
BLANK = prs.slide_layouts[6]


def rgb(h): return RGBColor.from_string(h)


def slide(bg=CREAM):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(bg)
    return s


def rect(s, x, y, w, h, fill=None, line=None, lw=1.0, rounded=False, shadow=False):
    shp = s.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid(); shp.fill.fore_color.rgb = rgb(fill)
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = rgb(line); shp.line.width = Pt(lw)
    shp.shadow.inherit = False
    if shadow:
        el = shp._element.spPr
        ef = el.makeelement(qn('a:effectLst'), {}); el.append(ef)
        sh = ef.makeelement(qn('a:outerShdw'),
                            {'blurRad': '60000', 'dist': '25000',
                             'dir': '5400000', 'rotWithShape': '0'}); ef.append(sh)
        c = sh.makeelement(qn('a:srgbClr'), {'val': '2B2622'}); sh.append(c)
        a = c.makeelement(qn('a:alpha'), {'val': '22000'}); c.append(a)
    return shp


def text(s, runs, x, y, w, h, size=16, color=INK, bold=False, italic=False,
         font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, wrap=True,
         space_after=4, line_spacing=1.0):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    if isinstance(runs, str):
        runs = [[(runs, {})]]
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(space_after); p.space_before = Pt(0)
        p.line_spacing = line_spacing
        if isinstance(para, str):
            para = [(para, {})]
        for run in para:
            tx, o = (run, {}) if isinstance(run, str) else run
            r = p.add_run(); r.text = tx
            f = r.font
            f.size = Pt(o.get("size", size)); f.name = o.get("font", font)
            f.bold = o.get("bold", bold); f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def bullets(s, items, x, y, w, h, size=16, color=INK, gap=7, marker_color=TERRA):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap); p.space_before = Pt(0); p.line_spacing = 1.0
        if isinstance(it, str):
            it = [(it, {})]
        r0 = p.add_run(); r0.text = "■  "
        r0.font.size = Pt(size - 3); r0.font.color.rgb = rgb(marker_color); r0.font.name = BODY
        for run in it:
            tx, o = (run, {}) if isinstance(run, str) else run
            r = p.add_run(); r.text = tx; f = r.font
            f.size = Pt(o.get("size", size)); f.name = o.get("font", BODY)
            f.bold = o.get("bold", False); f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def header(s, kicker, title, dark=False):
    """Section kicker + title with a terracotta accent bar (motif)."""
    tcol = WHITE if dark else INK
    kcol = AMBER if dark else TERRA
    rect(s, 0.7, 0.62, 0.12, 0.95, fill=TERRA)
    text(s, kicker.upper(), 0.95, 0.6, 11, 0.3, size=12.5, color=kcol,
         bold=True, font=BODY)
    text(s, title, 0.95, 0.92, 11.9, 0.8, size=30, color=tcol, bold=True, font=HEAD)


def pic_card(s, img, x, y, w, pad=0.14, card=CARD):
    """White card with the image scaled to width w (inside padding)."""
    iw, ih = Image.open(img).size
    inner_w = w - 2 * pad
    inner_h = inner_w * ih / iw
    rect(s, x, y, w, inner_h + 2 * pad, fill=card, rounded=True, shadow=True)
    s.shapes.add_picture(str(img), Inches(x + pad), Inches(y + pad),
                         Inches(inner_w), Inches(inner_h))
    return inner_h + 2 * pad


def stat(s, x, y, w, num, label, ncolor=TERRA, lcolor=MUTE, h=1.3):
    text(s, num, x, y, w, 0.8, size=40, color=ncolor, bold=True, font=HEAD,
         align=PP_ALIGN.CENTER)
    text(s, label, x, y + 0.78, w, 0.5, size=12.5, color=lcolor, bold=True,
         font=BODY, align=PP_ALIGN.CENTER)


def page(s, n, dark=False):
    text(s, f"Team 2  ·  {n}", SW - 2.6, SH - 0.45, 2.0, 0.3, size=10,
         color=(MUTE if not dark else "7A7064"), align=PP_ALIGN.RIGHT)


# ============================================================ 1 · TITLE
s = slide(DARK)
rect(s, 0, 0, 0.35, SH, fill=TERRA)
rect(s, 0.35, 0, 0.10, SH, fill=AMBER)
text(s, "DATA MINING · SPRING 2026 · KAGGLE FINAL PROJECT", 1.0, 1.15, 11, 0.4,
     size=13, color=AMBER, bold=True, font=BODY)
text(s, "Drought Severity Prediction", 1.0, 1.7, 11.6, 1.0, size=46,
     color=WHITE, bold=True, font=HEAD)
text(s, [[("Beating the climate shift with an ", {}),
          ("evidential autoregressive GRU", {"bold": True, "color": AMBER}),
          (" + test-rate calibration", {})]],
     1.0, 2.75, 11.4, 0.6, size=19, color=CREAM, font=BODY)
rect(s, 1.0, 3.65, 4.7, 0.025, fill="5A5249")
text(s, [[("Best public LB  ", {"color": CREAM, "size": 16}),
          ("0.7598", {"color": AMBER, "bold": True, "size": 30, "font": HEAD}),
          ("   MAE", {"color": MUTE, "size": 14})]],
     1.0, 3.85, 7, 0.6, size=16)
text(s, [["Joshua Jeftha    ·    Michael Wu    ·    Jefferson Christofelix"]],
     1.0, 5.5, 11, 0.4, size=16, color=WHITE, bold=True, font=BODY)
text(s, "Group 2   ·   github.com/Lappykentang/Final-Group-Project",
     1.0, 5.95, 11, 0.35, size=13, color=MUTE, font=BODY)

# ============================================================ 2 · TASK
s = slide(CREAM)
header(s, "The task", "Predict drought severity, five weeks ahead")
text(s, [[("From ", {}), ("91 days", {"bold": True, "color": TERRA}),
          (" of daily weather for a region, forecast its weekly drought "
           "severity score for the ", {}),
          ("next 5 weeks", {"bold": True, "color": TERRA}),
          (". Scored by Mean Absolute Error (lower is better).", {})]],
     0.95, 2.05, 11.5, 0.9, size=17, color=INK, line_spacing=1.1)
cards = [("0–5", "severity score\n(integer)"), ("2,248", "U.S. regions"),
         ("5", "weekly horizons"), ("91", "input days"), ("MAE", "metric")]
n = len(cards); gap = 0.3; cw = (11.93 - (n - 1) * gap) / n
for i, (num, lab) in enumerate(cards):
    x = 0.7 + i * (cw + gap)
    rect(s, x, 3.3, cw, 2.3, fill=CARD, rounded=True, shadow=True)
    rect(s, x, 3.3, cw, 0.16, fill=(TEAL if i % 2 else TERRA))
    text(s, num, x, 3.95, cw, 0.8, size=34, color=INK, bold=True, font=HEAD,
         align=PP_ALIGN.CENTER)
    text(s, lab.replace("\n", "  "), x + 0.1, 4.85, cw - 0.2, 0.6, size=12.5,
         color=MUTE, bold=True, align=PP_ALIGN.CENTER)
text(s, [[("Predictions may be integers or floats; ", {"italic": True}),
          ("under MAE the optimal estimate is the conditional median.",
           {"italic": True, "bold": True, "color": TEAL})]],
     0.95, 6.1, 11.5, 0.5, size=14, color=MUTE)
page(s, 2)

# ============================================================ 3 · DATASET
s = slide(CREAM)
header(s, "Dataset", "Big, weekly-sparse, and distribution-shifted")
left = [("12.3 M", "training rows"), ("5,480", "days / region (train)"),
        ("14", "weather features"), ("~14%", "rows are scored (weekly)")]
for i, (num, lab) in enumerate(left):
    y = 2.15 + i * 1.18
    rect(s, 0.7, y, 0.12, 0.95, fill=TERRA)
    text(s, num, 0.95, y - 0.05, 2.6, 0.7, size=27, color=INK, bold=True, font=HEAD)
    text(s, lab, 3.4, y + 0.12, 3.0, 0.6, size=14, color=MUTE, bold=True)
# the twist card
rect(s, 6.95, 2.1, 5.65, 4.6, fill=DARK, rounded=True, shadow=True)
text(s, "THE DEFINING TWIST", 7.35, 2.45, 5, 0.4, size=13, color=AMBER, bold=True)
text(s, "Train ≠ Test climate", 7.35, 2.85, 5, 0.6, size=24, color=WHITE,
     bold=True, font=HEAD)
text(s, [[("Training is ", {"color": CREAM}),
          ("~60% drought-free", {"color": AMBER, "bold": True}),
          (".", {"color": CREAM})]], 7.35, 3.7, 5, 0.5, size=16, color=CREAM)
text(s, [[("The test windows are warmer & drier — the LB-optimal zero "
           "rate is only ", {"color": CREAM}),
          ("~18–20%", {"color": AMBER, "bold": True}),
          (".", {"color": CREAM})]], 7.35, 4.25, 5, 1.0, size=16, color=CREAM,
     line_spacing=1.15)
text(s, "→  A model that just fits training is miscalibrated at test time.",
     7.35, 5.55, 5, 0.8, size=15, color=AMBER, bold=True, italic=True)
page(s, 3)

# ============================================================ 4 · TWO INSIGHTS
s = slide(DARK)
header(s, "Why this is hard", "Two insights drive the whole method", dark=True)
box = [("01", "Model the distribution, decode the median", TERRA,
        "MAE is minimized by the conditional median. So we predict the full "
        "6-class score distribution P(s|x) and decode its median — not a "
        "real-valued regression that smears between integers."),
       ("02", "Robustness to the train→test shift", TEAL,
        "The dominant error source is distribution shift. We need a model that "
        "abstains instead of confidently extrapolating training climate, plus an "
        "explicit recalibration to the test drought rate.")]
for i, (no, t, c, body) in enumerate(box):
    x = 0.7 + i * 6.1
    rect(s, x, 2.2, 5.75, 4.4, fill=DARK2, rounded=True, shadow=True)
    rect(s, x, 2.2, 5.75, 0.16, fill=c)
    text(s, no, x + 0.4, 2.55, 2, 0.9, size=44, color=c, bold=True, font=HEAD)
    text(s, t, x + 0.4, 3.55, 5.0, 0.9, size=20, color=WHITE, bold=True, font=HEAD)
    text(s, body, x + 0.4, 4.55, 5.0, 1.9, size=15, color=CREAM, line_spacing=1.15)
page(s, 4, dark=True)

# ============================================================ 5 · JOURNEY (figure)
s = slide(CREAM)
header(s, "The journey", "From 1.04 to 0.7598 on the public leaderboard")
h = pic_card(s, FIGS / "lb_trajectory.png", 0.9, 2.0, 8.5)
text(s, "Each point is the best public MAE of a milestone (from our Kaggle CSV).",
     0.95, 2.0 + h + 0.05, 8.5, 0.4, size=12, color=MUTE, italic=True)
rect(s, 9.8, 2.0, 2.85, 4.5, fill=CARD, rounded=True, shadow=True)
text(s, "TAKEAWAYS", 10.05, 2.3, 2.4, 0.35, size=12.5, color=TERRA, bold=True)
bullets(s, [[("Feature tweaks stalled at ~0.90", {"size": 13})],
            [("Objective change broke through", {"size": 13})],
            [("Neural era made the big jump", {"size": 13})],
            [("Ensemble sealed the best score", {"size": 13})]],
        10.05, 2.75, 2.45, 3.5, size=13, gap=10)
page(s, 5)

# ============================================================ 6 · METHOD (figure)
s = slide(CREAM)
header(s, "Proposed method", "An autoregressive GRU with swappable heads")
h = pic_card(s, FIGS / "framework.png", 1.67, 1.95, 10.0)
text(s, "Evidential and CORN are separate models on a shared backbone; their "
     "probabilities are averaged, then calibrated to the test drought rate.",
     1.67, 1.95 + h + 0.07, 10.0, 0.6, size=12.5, color=MUTE, italic=True,
     align=PP_ALIGN.CENTER, line_spacing=1.05)
page(s, 6)

# ============================================================ 7 · TWO HEADS
s = slide(CREAM)
header(s, "The model levers", "Two decorrelated output heads")
heads = [("Evidential (Dirichlet) head", TERRA,
          ["Places a Dirichlet over the class probabilities (Sensoy et al. 2018).",
           "Only accumulates evidence where data support it → abstains "
           "under shift instead of over-confident extrapolation.",
           "THE single biggest model lever: 0.846 → 0.803 at fixed "
           "calibration."]),
         ("CORN ordinal head", TEAL,
          ["Rank-consistent ordinal regression (Shi et al. 2023): cumulative "
           "P(s>k) as a product of sigmoids.",
           "Respects the natural order 0<1<…<5 by construction.",
           "Errors decorrelated from the evidential head → ideal ensemble "
           "partner."])]
for i, (t, c, items) in enumerate(heads):
    x = 0.7 + i * 6.1
    rect(s, x, 2.1, 5.75, 4.5, fill=CARD, rounded=True, shadow=True)
    rect(s, x, 2.1, 5.75, 0.16, fill=c)
    text(s, t, x + 0.4, 2.45, 5.0, 0.6, size=20, color=INK, bold=True, font=HEAD)
    bullets(s, [[(it, {"size": 14})] for it in items], x + 0.4, 3.25, 5.05, 3.1,
            size=14, gap=10, marker_color=c)
page(s, 7)

# ============================================================ 8 · CALIBRATION
s = slide(TEAL)
header(s, "The dominant post-hoc lever", "Calibrate to the TEST drought rate",
       dark=True)
text(s, [[("Training is ~60% zeros, but the test climate wants far fewer. We "
           "threshold each horizon's P(s=0) so only a target fraction stay "
           "zero, then decode severity at a milder quantile.",
           {"color": WHITE})]],
     0.95, 2.05, 11.5, 0.9, size=17, color=WHITE, line_spacing=1.15)
# before / after
pairs = [("~60%", "zeros in training", "5A8C89"),
         ("~18–20%", "calibrated for test (frac_zero)", DARK),
         ("+0.03–0.05", "MAE gained on the LB", AMBER)]
for i, (num, lab, c) in enumerate(pairs):
    x = 0.7 + i * 4.0
    rect(s, x, 3.35, 3.7, 2.5, fill=c, rounded=True, shadow=True)
    cc = INK if c == AMBER else WHITE
    text(s, num, x, 3.95, 3.7, 0.9, size=34, color=cc, bold=True, font=HEAD,
         align=PP_ALIGN.CENTER)
    text(s, lab, x + 0.25, 4.95, 3.2, 0.7, size=14, color=cc, bold=True,
         align=PP_ALIGN.CENTER)
text(s, "Calibration is decisive — and it saturates around frac_zero 18–20%, "
     "matching the data.", 0.95, 6.2, 11.5, 0.5, size=15, color=WHITE,
     italic=True, bold=True)
page(s, 8, dark=True)

# ============================================================ 9 · RESULTS TABLE
s = slide(CREAM)
header(s, "Results", "Best public MAE per milestone")
rows = [("Milestone", "Key idea", "MAE"),
        ("Naive baseline", "region/month median", "1.0415"),
        ("V6 LightGBM", "multiclass + median", "0.8858"),
        ("V10 GBDT", "LightGBM + CatBoost", "0.8523"),
        ("Evidential AR-GRU", "Dirichlet head", "0.7955"),
        ("CORN AR-GRU", "ordinal head", "0.7982"),
        ("Ensemble (evid+CORN)", "probability averaging", "0.7809"),
        ("Mega ensemble  ★", "LB-weighted blend", "0.7598")]
tbl_x, tbl_y, tbl_w = 0.9, 2.1, 8.4
tw = prs.slides[-1].shapes.add_table(len(rows), 3, Inches(tbl_x), Inches(tbl_y),
                                     Inches(tbl_w), Inches(4.6)).table
tw.columns[0].width = Inches(3.5); tw.columns[1].width = Inches(3.3)
tw.columns[2].width = Inches(1.6)
for r, row in enumerate(rows):
    tw.rows[r].height = Inches(0.56)
    best = (r == len(rows) - 1)
    for c, val in enumerate(row):
        cell = tw.cell(r, c)
        cell.margin_left = Inches(0.12); cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        if r == 0:
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(DARK)
        elif best:
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(TERRA)
        else:
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(CARD if r % 2 else "ECE4D7")
        p = cell.text_frame.paragraphs[0]; p.alignment = (PP_ALIGN.RIGHT if c == 2 else PP_ALIGN.LEFT)
        run = p.add_run(); run.text = val; f = run.font
        f.name = BODY if r else HEAD; f.size = Pt(14 if r else 13.5)
        f.bold = (r == 0 or best or c == 2)
        f.color.rgb = rgb(WHITE if (r == 0 or best) else INK)
# side callout
rect(s, 9.65, 2.1, 3.0, 4.6, fill=DARK, rounded=True, shadow=True)
text(s, "BEST", 9.95, 2.45, 2.4, 0.35, size=13, color=AMBER, bold=True)
text(s, "0.7598", 9.95, 2.8, 2.5, 0.8, size=40, color=WHITE, bold=True, font=HEAD)
text(s, [[("0.093 better than our best GBDT, and well under Baseline-2 "
           "(0.8623).", {"color": CREAM})]],
     9.95, 3.8, 2.45, 1.6, size=14.5, color=CREAM, line_spacing=1.15)
text(s, "▼  lower is better", 9.95, 6.15, 2.4, 0.4, size=12, color=AMBER, bold=True)
page(s, 9)

# ============================================================ 10 · ABLATION
s = slide(CREAM)
header(s, "Ablation", "Each lever, isolated by a clean A/B")
steps = [("Softmax head, drop region-emb", "0.8456", MUTE),
         ("+ Evidential head", "0.8033", TERRA),
         ("+ Test-rate calibration (fz20)", "0.7955", TERRA),
         ("+ CORN model (decorrelated)", "0.7982", TEAL),
         ("+ Ensemble (evid + CORN)", "0.7809", TEAL),
         ("+ Mega ensemble", "0.7598", AMBER)]
y0 = 2.2
for i, (lab, val, c) in enumerate(steps):
    y = y0 + i * 0.78
    rect(s, 0.9, y, 8.0, 0.62, fill=(CARD if i % 2 == 0 else "ECE4D7"), rounded=True)
    rect(s, 0.9, y, 0.12, 0.62, fill=c)
    text(s, lab, 1.2, y, 6.5, 0.62, size=15, color=INK, bold=True,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, val, 7.0, y, 1.7, 0.62, size=16, color=c, bold=True, font=HEAD,
         align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 9.4, 2.2, 3.25, 4.45, fill=CARD, rounded=True, shadow=True)
text(s, "READS TOP → BOTTOM", 9.65, 2.5, 2.8, 0.35, size=12, color=TERRA, bold=True)
bullets(s, [[("Evidential head = the model lever", {"size": 13.5})],
            [("Calibration = the post-hoc lever", {"size": 13.5})],
            [("Ensembling decorrelated heads adds the rest", {"size": 13.5})]],
        9.65, 2.95, 2.75, 3.4, size=13.5, gap=12)
page(s, 10)

# ============================================================ 11 · WHAT DIDN'T WORK
s = slide(CREAM)
header(s, "Honest negatives", "Validation is rank-INVERTED vs the leaderboard")
text(s, [[("Validation is in-distribution (~60% zeros); the test set is "
           "shifted. For any shift-targeting choice the val↔LB ranking "
           "flips — so we select by the LB, not validation.",
           {})]], 0.95, 2.0, 11.6, 0.8, size=16, color=INK, line_spacing=1.1)
rows = [("Choice", "Val MAE", "Public MAE", "Verdict"),
        ("SAITS imputation", "0.2575  (best)", "0.8802  (worst)", "shift artifact"),
        ("Evidential head", "0.2946", "0.7955  (best)", "shift-robust"),
        ("Val-weighted blend", "0.2811", "0.8203", "< single model"),
        ("DANN (domain-adversarial)", "—", "0.8753", "no gain")]
t = prs.slides[-1].shapes.add_table(len(rows), 4, Inches(0.9), Inches(3.0),
                                    Inches(11.5), Inches(3.1)).table
widths = [3.7, 2.7, 2.9, 2.2]
for c, wv in enumerate(widths):
    t.columns[c].width = Inches(wv)
for r, row in enumerate(rows):
    t.rows[r].height = Inches(0.6)
    for c, val in enumerate(row):
        cell = t.cell(r, c); cell.margin_left = Inches(0.12)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
        if r == 0:
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(DARK)
        else:
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(CARD if r % 2 else "ECE4D7")
        p = cell.text_frame.paragraphs[0]
        run = p.add_run(); run.text = val; f = run.font
        f.name = BODY; f.size = Pt(13.5); f.bold = (r == 0)
        f.color.rgb = rgb(WHITE if r == 0 else INK)
text(s, "Also dropped: class-weighting, XGBoost 3rd family, feature pruning, "
     "the KL dial — each falsified by a clean A/B.",
     0.95, 6.35, 11.5, 0.4, size=13, color=MUTE, italic=True)
page(s, 11)

# ============================================================ 12 · CONCLUSION
s = slide(DARK)
rect(s, 0, 0, 0.35, SH, fill=TERRA)
rect(s, 0.35, 0, 0.10, SH, fill=AMBER)
text(s, "CONCLUSION", 1.0, 1.0, 11, 0.4, size=14, color=AMBER, bold=True)
text(s, "Calibration beats the climate shift", 1.0, 1.5, 11.5, 1.0, size=38,
     color=WHITE, bold=True, font=HEAD)
take = ["Reframing regression as classification + median decode broke the 0.90 floor.",
        "An evidential head gives shift robustness; test-rate calibration is the dominant post-hoc lever.",
        "An LB-weighted ensemble of decorrelated heads reaches the best public MAE = 0.7598.",
        "Fully reproducible from the public repo (see README.md); every number traces to code, logs, or Kaggle."]
bullets(s, [[(t, {"size": 16, "color": CREAM})] for t in take],
        1.0, 2.8, 11.3, 2.4, size=16, gap=11, marker_color=AMBER)
text(s, "Thank you", 1.0, 5.45, 6, 0.6, size=26, color=WHITE, bold=True, font=HEAD)
rect(s, 1.0, 6.35, 11.3, 0.025, fill="5A5249")
text(s, [[("Group 2", {"color": WHITE, "bold": True}),
          ("    ·    Joshua Jeftha · Michael Wu · Jefferson Christofelix",
           {"color": MUTE})]], 1.0, 6.5, 11.4, 0.32, size=12.5)
text(s, "github.com/Lappykentang/Final-Group-Project", 1.0, 6.86, 11.4, 0.3,
     size=12.5, color=AMBER)

prs.save(str(OUT))
print("wrote", OUT, "with", len(prs.slides._sldIdLst), "slides")
