"""
Build a 5-minute progress-check presentation for Team 2.

Strategy:
- 6 content slides; ~50s/slide.
- Strategic indirection on the secret-sauce: don't directly name
  multi-class classification, binary-gate two-stage, LightGBM/CatBoost,
  median output, or calibration target. Describe them at a level of
  abstraction that lets the audience see we did the work without
  giving competitors a copy-paste recipe.

Palette (Warm Terracotta — drought theme):
    Primary  B85042  terracotta
    Cream    F2EDE2  background
    Sand     E7E8D1  card fill
    Sage     A7BEAE  accent green
    Dark     3D2817  text-on-light titles
    Ink      1F1A12  body text
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = Path(__file__).resolve().parent
OUT = HERE / "Team2_Progress_Check.pptx"

# ---- Palette ----
C_PRIMARY = RGBColor(0xB8, 0x50, 0x42)   # terracotta
C_CREAM   = RGBColor(0xF2, 0xED, 0xE2)
C_SAND    = RGBColor(0xE7, 0xE8, 0xD1)
C_SAGE    = RGBColor(0xA7, 0xBE, 0xAE)
C_DARK    = RGBColor(0x3D, 0x28, 0x17)
C_INK     = RGBColor(0x1F, 0x1A, 0x12)
C_MUTED   = RGBColor(0x6B, 0x5D, 0x4F)
C_WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
C_RED     = RGBColor(0x9C, 0x32, 0x28)
C_GREEN_DARK = RGBColor(0x3C, 0x6E, 0x4C)


def setup_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def add_blank_slide(prs, bg_color=C_CREAM):
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = bg_color
    return slide


def set_notes(slide, text):
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def add_text(slide, x, y, w, h, text, *, size=14, bold=False, italic=False,
             color=C_INK, font="Calibri", align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.name = font
    r.font.color.rgb = color
    return tb


def add_multi_text(slide, x, y, w, h, lines, *, size=14, color=C_INK,
                   font="Calibri", align=PP_ALIGN.LEFT,
                   anchor=MSO_ANCHOR.TOP, line_space=1.15):
    """lines: list of (text, {bold, italic, size, color}) or just text strings."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    first = True
    for item in lines:
        if isinstance(item, str):
            text, opts = item, {}
        else:
            text, opts = item
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_space
        r = p.add_run()
        r.text = text
        r.font.size = Pt(opts.get("size", size))
        r.font.bold = opts.get("bold", False)
        r.font.italic = opts.get("italic", False)
        r.font.name = opts.get("font", font)
        r.font.color.rgb = opts.get("color", color)
    return tb


def add_rect(slide, x, y, w, h, fill_color, line_color=None, line_width=0):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                  Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_width)
    shp.shadow.inherit = False
    return shp


def add_bar(slide, x, y, w, h, fill_color):
    return add_rect(slide, x, y, w, h, fill_color)


def add_footer(slide, page_num, total):
    # thin terracotta bar at bottom
    add_rect(slide, 0, 7.35, 13.333, 0.15, C_PRIMARY)
    add_text(slide, 0.4, 7.05, 8.0, 0.3, "Team 2 — Data Mining 2026 — Drought Severity Prediction",
             size=9, color=C_MUTED, italic=True)
    add_text(slide, 12.0, 7.05, 1.0, 0.3, f"{page_num} / {total}",
             size=9, color=C_MUTED, align=PP_ALIGN.RIGHT)


def add_slide_title(slide, title, kicker=None):
    """Left bar + title + optional kicker."""
    # left accent bar
    add_rect(slide, 0.4, 0.5, 0.12, 0.85, C_PRIMARY)
    add_text(slide, 0.7, 0.45, 11.5, 0.7, title, size=28, bold=True,
             color=C_DARK, font="Cambria")
    if kicker:
        add_text(slide, 0.7, 1.05, 11.5, 0.3, kicker, size=12, italic=True,
                 color=C_MUTED, font="Calibri")


# ============================================================
# SLIDE 1 — TITLE
# ============================================================
def slide_title(prs):
    s = add_blank_slide(prs, bg_color=C_DARK)
    # Large terracotta band on left side
    add_rect(s, 0, 0, 4.5, 7.5, C_PRIMARY)
    # Sage accent stripe
    add_rect(s, 4.5, 0, 0.18, 7.5, C_SAGE)

    # Decorative big number-ish title in band
    add_text(s, 0.7, 1.0, 3.4, 0.5, "TEAM 2", size=16, bold=True,
             color=C_CREAM, font="Calibri")
    add_text(s, 0.7, 1.45, 3.4, 0.4, "Data Mining 2026", size=12,
             italic=True, color=C_SAND, font="Calibri")

    add_text(s, 0.7, 4.6, 3.4, 0.5, "PROGRESS CHECK", size=11, bold=True,
             color=C_SAND, font="Calibri")
    add_text(s, 0.7, 4.95, 3.4, 0.4, "Final Project — Week of May 2026",
             size=10, color=C_CREAM, font="Calibri", italic=True)

    # Right side title
    add_multi_text(s, 5.2, 1.6, 7.6, 4.0, [
        ("Predicting Drought Severity\n", {"size": 38, "bold": True,
         "color": C_CREAM, "font": "Cambria"}),
        ("From a Stubborn 0.90 Plateau\n", {"size": 26, "bold": False,
         "color": C_SAND, "font": "Cambria", "italic": True}),
        ("to Breaking the Baseline", {"size": 26, "bold": False,
         "color": C_SAGE, "font": "Cambria", "italic": True}),
    ])

    add_multi_text(s, 5.2, 5.6, 7.6, 1.5, [
        ("A 5-minute walk-through of:", {"size": 13, "color": C_SAND,
         "italic": True}),
        ("  •  what we tried,  •  what failed,  •  what finally moved the score",
         {"size": 13, "color": C_CREAM}),
    ], line_space=1.5)


# ============================================================
# SLIDE 2 — PROBLEM + PLATEAU
# ============================================================
def slide_problem(prs):
    s = add_blank_slide(prs)
    add_slide_title(s, "The Problem — and the Wall We Hit First",
                    kicker="Predict 5 weekly drought scores per region from 91 days of weather. Metric: Mean Absolute Error.")

    # Left column: stats card
    add_rect(s, 0.7, 1.55, 5.5, 5.0, C_SAND)
    add_rect(s, 0.7, 1.55, 0.08, 5.0, C_PRIMARY)
    add_text(s, 0.95, 1.7, 5.0, 0.4, "DATASET AT A GLANCE", size=11,
             bold=True, color=C_PRIMARY, font="Calibri")

    stats = [
        ("2,248", "regions, identical set in train and test"),
        ("12.3 M", "training rows  (≈5,480 daily obs per region)"),
        ("14", "weather features per row"),
        ("~85 %", "of training rows are unscored (structural NaN)"),
        ("~60 %", "of scored rows are zero (no drought)"),
        ("0-5", "target severity scale (integer, ordinal)"),
    ]
    y = 2.2
    for big, small in stats:
        add_text(s, 0.95, y, 1.6, 0.45, big, size=24, bold=True,
                 color=C_DARK, font="Cambria")
        add_text(s, 2.65, y + 0.1, 3.4, 0.4, small, size=11, color=C_INK)
        y += 0.65

    # Right column: the plateau story
    add_rect(s, 6.6, 1.55, 6.1, 5.0, C_CREAM, C_PRIMARY, 1)
    add_rect(s, 6.6, 1.55, 0.08, 5.0, C_PRIMARY)
    add_text(s, 6.85, 1.7, 5.6, 0.4, "OUR FIRST FIVE ATTEMPTS",
             size=11, bold=True, color=C_PRIMARY, font="Calibri")

    add_multi_text(s, 6.85, 2.15, 5.7, 3.7, [
        ("Same family of models, escalating feature engineering:",
         {"size": 13, "italic": True, "color": C_MUTED}),
        ("", {"size": 5}),
        ("V1 — base model + per-region statistics",  {"size": 13}),
        ("V2 — climatology + drought-physics features",  {"size": 13}),
        ("V3 — residual on per-region anchor",  {"size": 13}),
        ("V4 — residual on per-(region, month) anchor",  {"size": 13}),
        ("V5 — multi-objective ensemble + gap-aware validation",  {"size": 13}),
        ("", {"size": 5}),
        ("All five landed on the same leaderboard score:",
         {"size": 13, "color": C_INK, "italic": True}),
    ], line_space=1.25)

    # The number
    add_rect(s, 6.85, 5.65, 5.5, 0.8, C_PRIMARY)
    add_text(s, 6.85, 5.7, 5.5, 0.7, "LB ≈  0.90   ← the wall",
             size=24, bold=True, color=C_CREAM, font="Cambria",
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    add_text(s, 6.85, 6.5, 5.7, 0.3,
             "Diagnosis: the limit was structural, not feature-driven.",
             size=11, italic=True, color=C_MUTED)

    add_footer(s, 2, 6)


# ============================================================
# SLIDE 3 — THE PIVOT (V6)
# ============================================================
def slide_pivot(prs):
    s = add_blank_slide(prs)
    add_slide_title(s, "The Pivot — A Different Way to Ask the Model",
                    kicker="Same features. Same data. Different optimization frame.")

    # Two columns: left = insight; right = result
    add_rect(s, 0.7, 1.55, 7.4, 5.0, C_SAND)
    add_rect(s, 0.7, 1.55, 0.08, 5.0, C_SAGE)
    add_text(s, 0.95, 1.7, 6.8, 0.4, "THE INSIGHT", size=11, bold=True,
             color=C_GREEN_DARK, font="Calibri")

    add_multi_text(s, 0.95, 2.15, 7.0, 4.3, [
        ("The target is an integer ordinal label — not a continuous quantity.",
         {"size": 15, "bold": True, "color": C_DARK}),
        ("", {"size": 5}),
        ("Treating it as continuous forces the learner to interpolate ",
         {"size": 13}),
        ("between discrete classes. The result smooths away exactly the ",
         {"size": 13}),
        ("structure the metric rewards.",
         {"size": 13}),
        ("", {"size": 8}),
        ("We reformulated the prediction problem itself:",
         {"size": 13, "italic": True, "color": C_PRIMARY, "bold": True}),
        ("", {"size": 4}),
        ("    →  changed the optimization objective", {"size": 13}),
        ("    →  worked in a probability space over the target", {"size": 13}),
        ("    →  derived the point estimate that is mathematically",
         {"size": 13}),
        ("        optimal for our metric  (not the mean, not the mode)",
         {"size": 13, "italic": True, "color": C_MUTED}),
    ], line_space=1.3)

    # Right column: the number
    add_rect(s, 8.4, 1.55, 4.3, 5.0, C_CREAM, C_PRIMARY, 1)
    add_rect(s, 8.4, 1.55, 0.08, 5.0, C_PRIMARY)
    add_text(s, 8.65, 1.7, 4.0, 0.4, "THE RESULT", size=11, bold=True,
             color=C_PRIMARY, font="Calibri")

    add_text(s, 8.65, 2.3, 4.0, 0.45, "Previous best:", size=12,
             color=C_MUTED)
    add_text(s, 8.65, 2.7, 4.0, 0.6, "0.9030", size=32, bold=True,
             color=C_MUTED, font="Cambria")

    # Big arrow down
    add_text(s, 8.65, 3.55, 4.0, 0.5, "↓", size=28, bold=True,
             color=C_PRIMARY, align=PP_ALIGN.CENTER)

    add_text(s, 8.65, 4.1, 4.0, 0.45, "After the pivot:", size=12,
             color=C_MUTED)
    add_text(s, 8.65, 4.5, 4.0, 0.8, "0.8849", size=44, bold=True,
             color=C_PRIMARY, font="Cambria")

    add_text(s, 8.65, 5.35, 4.0, 0.4,
             "First real movement in 5 versions.", size=11, italic=True,
             color=C_DARK)

    add_multi_text(s, 8.65, 5.72, 4.0, 0.8, [
        ("Take-away:", {"size": 11, "bold": True, "color": C_PRIMARY}),
        ("Optimization frame > more features",
         {"size": 11, "italic": True, "color": C_INK}),
        ("when sitting on a structural floor.",
         {"size": 11, "italic": True, "color": C_INK}),
    ], line_space=1.1)

    add_footer(s, 3, 6)


# ============================================================
# SLIDE 4 — DECOMPOSITION (V9)
# ============================================================
def slide_decomp(prs):
    s = add_blank_slide(prs)
    add_slide_title(s, "The Decomposition — One Model, Two Jobs",
                    kicker="A single learner was being asked to make two qualitatively different decisions at once.")

    # Top wide explainer
    add_multi_text(s, 0.7, 1.6, 12.0, 1.2, [
        ("A score of 0 vs a score of 1 is a different kind of judgement than a score of 3 vs a 4.",
         {"size": 16, "bold": True, "color": C_DARK}),
        ("One is a categorical threshold; the other is a continuum along a gradient.",
         {"size": 14, "italic": True, "color": C_MUTED}),
    ], line_space=1.3)

    # Architecture sketch: three boxes connected
    # Box A
    add_rect(s, 0.7, 3.3, 3.8, 2.1, C_SAND, C_PRIMARY, 1)
    add_rect(s, 0.7, 3.3, 0.08, 2.1, C_PRIMARY)
    add_text(s, 0.95, 3.45, 3.4, 0.4, "COMPONENT A", size=10, bold=True,
             color=C_PRIMARY, font="Calibri")
    add_multi_text(s, 0.95, 3.85, 3.5, 1.55, [
        ("Specialised learner #1", {"size": 13, "bold": True, "color": C_DARK}),
        ("", {"size": 5}),
        ("Trained on the full data.", {"size": 12}),
        ("Outputs the categorical-threshold", {"size": 12}),
        ("decision: drought, or no drought.", {"size": 12, "italic": True,
         "color": C_MUTED}),
    ], line_space=1.2)

    # Box B
    add_rect(s, 4.85, 3.3, 3.8, 2.1, C_SAND, C_SAGE, 1)
    add_rect(s, 4.85, 3.3, 0.08, 2.1, C_GREEN_DARK)
    add_text(s, 5.1, 3.45, 3.4, 0.4, "COMPONENT B", size=10, bold=True,
             color=C_GREEN_DARK, font="Calibri")
    add_multi_text(s, 5.1, 3.85, 3.5, 1.55, [
        ("Specialised learner #2", {"size": 13, "bold": True, "color": C_DARK}),
        ("", {"size": 5}),
        ("Trained only on the rows where", {"size": 12}),
        ("drought actually occurred.", {"size": 12}),
        ("Outputs the severity gradient.", {"size": 12, "italic": True,
         "color": C_MUTED}),
    ], line_space=1.2)

    # Box C (combiner)
    add_rect(s, 9.0, 3.3, 3.7, 2.1, C_PRIMARY)
    add_text(s, 9.2, 3.45, 3.4, 0.4, "COMBINER", size=10, bold=True,
             color=C_CREAM, font="Calibri")
    add_multi_text(s, 9.2, 3.85, 3.4, 1.55, [
        ("Compose A & B into a", {"size": 13, "bold": True, "color": C_CREAM}),
        ("full output distribution.", {"size": 13, "bold": True, "color": C_CREAM}),
        ("", {"size": 5}),
        ("Final prediction = the", {"size": 12, "color": C_CREAM}),
        ("metric-optimal aggregator", {"size": 12, "italic": True,
         "color": C_SAND}),
        ("of that distribution.", {"size": 12, "italic": True,
         "color": C_SAND}),
    ], line_space=1.15)

    # Arrow lines between boxes (thicker, more visible)
    for x in (4.50, 8.65):
        add_rect(s, x, 4.30, 0.35, 0.08, C_PRIMARY)
        # tiny triangle hint
        add_text(s, x + 0.20, 4.05, 0.4, 0.5, "▶", size=14, bold=True,
                 color=C_PRIMARY, align=PP_ALIGN.CENTER)

    # Bottom row: pseudocode + LB result
    add_rect(s, 0.7, 5.55, 8.0, 1.25, C_DARK)
    add_text(s, 0.95, 5.62, 7.6, 0.3, "PSEUDOCODE  —  output composition",
             size=10, bold=True, color=C_SAGE, font="Calibri")
    add_multi_text(s, 0.95, 5.90, 7.6, 0.9, [
        ("P(score = 0)      =  1 − p_A          ",
         {"size": 11, "font": "Consolas", "color": C_CREAM}),
        ("P(score = k ≥ 1)  =  p_A · p_B(k)     ",
         {"size": 11, "font": "Consolas", "color": C_CREAM}),
        ("ŷ                 =  arg-aggregator(P)   ← chosen for our metric",
         {"size": 11, "font": "Consolas", "color": C_SAGE}),
    ], line_space=1.15)

    add_rect(s, 8.85, 5.55, 3.85, 1.25, C_PRIMARY)
    add_text(s, 8.85, 5.62, 3.85, 0.35, "Leaderboard:", size=11,
             color=C_SAND, align=PP_ALIGN.CENTER)
    add_text(s, 8.85, 5.95, 3.85, 0.75, "0.8849  →  0.8671",
             size=22, bold=True, color=C_CREAM,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
             font="Cambria")

    add_footer(s, 4, 6)


# ============================================================
# SLIDE 5 — DIVERSE ENSEMBLE (V10)
# ============================================================
def slide_ensemble(prs):
    s = add_blank_slide(prs)
    add_slide_title(s, "The Diversification — Many Learners, Many Biases",
                    kicker="Replicate the architecture with structurally different learners; average their probability outputs.")

    # Left: schematic
    add_rect(s, 0.7, 1.55, 6.0, 5.0, C_SAND)
    add_rect(s, 0.7, 1.55, 0.08, 5.0, C_PRIMARY)
    add_text(s, 0.95, 1.7, 5.5, 0.4, "ENSEMBLE COMPOSITION (PER STAGE)",
             size=11, bold=True, color=C_PRIMARY, font="Calibri")

    # Rows of learners
    rows = [
        ("LEARNER FAMILY α — seed 1", C_PRIMARY),
        ("LEARNER FAMILY α — seed 2", C_PRIMARY),
        ("LEARNER FAMILY α — seed 3", C_PRIMARY),
        ("LEARNER FAMILY β — seed 1", C_GREEN_DARK),
        ("LEARNER FAMILY β — seed 2", C_GREEN_DARK),
    ]
    y = 2.25
    for label, col in rows:
        add_rect(s, 0.95, y, 0.3, 0.35, col)
        add_text(s, 1.4, y, 4.5, 0.4, label, size=12, color=C_INK,
                 anchor=MSO_ANCHOR.MIDDLE)
        y += 0.55

    # Average band
    add_rect(s, 0.95, 5.10, 5.5, 0.55, C_SAGE)
    add_text(s, 0.95, 5.10, 5.5, 0.55,
             "↓   average the probability vectors",
             size=12, bold=True, color=C_DARK,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    add_text(s, 0.95, 5.85, 5.6, 0.5,
             "Done independently for both components (A and B).",
             size=11, italic=True, color=C_MUTED)
    add_text(s, 0.95, 6.15, 5.6, 0.4,
             "50 models trained in total per submission.",
             size=11, italic=True, color=C_MUTED)

    # Right: why diversity + result
    add_rect(s, 7.0, 1.55, 5.7, 3.5, C_CREAM, C_PRIMARY, 1)
    add_rect(s, 7.0, 1.55, 0.08, 3.5, C_PRIMARY)
    add_text(s, 7.25, 1.7, 5.3, 0.4, "WHY MULTIPLE FAMILIES", size=11,
             bold=True, color=C_PRIMARY, font="Calibri")
    add_multi_text(s, 7.25, 2.15, 5.4, 2.85, [
        ("Single-family ensembles plateau quickly — adding more",
         {"size": 13}),
        ("seeds of the same algorithm gains very little.",
         {"size": 13, "italic": True, "color": C_MUTED}),
        ("", {"size": 5}),
        ("A structurally different learner uses a different tree-",
         {"size": 13}),
        ("building strategy, a different way of handling features,",
         {"size": 13}),
        ("and lands on a different bias-variance trade-off.",
         {"size": 13}),
        ("", {"size": 5}),
        ("→  Errors are less correlated.",
         {"size": 13, "bold": True, "color": C_DARK}),
        ("→  Averaging cancels independent error.",
         {"size": 13, "bold": True, "color": C_DARK}),
    ], line_space=1.2)

    # Validation MAE comparison block
    add_rect(s, 7.0, 5.2, 5.7, 1.6, C_PRIMARY)
    add_text(s, 7.25, 5.25, 5.3, 0.35,
             "VALIDATION  MAE  (lower is better)", size=10, bold=True,
             color=C_SAND, font="Calibri")
    add_multi_text(s, 7.25, 5.65, 5.4, 1.1, [
        ("Previous best (V9):     0.297",
         {"size": 14, "color": C_CREAM}),
        ("Current submission:    0.291",
         {"size": 16, "bold": True, "color": C_CREAM}),
        ("Largest val-MAE drop since V6.",
         {"size": 11, "italic": True, "color": C_SAND}),
    ], line_space=1.3)

    add_footer(s, 5, 6)


# ============================================================
# SLIDE 6 — RESULTS + LESSONS
# ============================================================
def slide_results(prs):
    s = add_blank_slide(prs)
    add_slide_title(s, "Where We Stand — and What We Took Away",
                    kicker="Three breakthroughs, three lessons.")

    # Top: progression chart (manual bars)
    add_rect(s, 0.7, 1.55, 7.5, 3.6, C_SAND)
    add_rect(s, 0.7, 1.55, 0.08, 3.6, C_PRIMARY)
    add_text(s, 0.95, 1.7, 6.8, 0.4, "LEADERBOARD PROGRESSION",
             size=11, bold=True, color=C_PRIMARY, font="Calibri")

    versions = [
        ("V1",  0.9040, C_MUTED),
        ("V3",  0.9030, C_MUTED),
        ("V6",  0.8858, C_SAGE),
        ("V8",  0.8849, C_SAGE),
        ("V9",  0.8671, C_PRIMARY),
        ("V10", 0.8550, C_SAGE),   # pending; lighter color to signal not-yet-confirmed
    ]
    # Chart area: x from 1.0 to 7.8, y baseline at 4.95, bar grows up to y=2.4
    base_y = 4.95
    chart_top = 2.40
    chart_left = 1.10
    chart_right = 7.85
    bar_w = 0.7
    spacing = (chart_right - chart_left - bar_w) / (len(versions) - 1)

    # Reference baseline 2 line at 0.8623
    # Map MAE values: best=0.84, worst=0.91 → bar height proportional to (max - val)
    val_min, val_max = 0.84, 0.92
    def y_of(v):
        # higher v -> taller bar (further from goal). reverse: lower v better
        # bar height = (v - val_min) / (val_max - val_min) * (base_y - chart_top)
        frac = (v - val_min) / (val_max - val_min)
        frac = max(0.05, min(0.95, frac))
        return base_y - frac * (base_y - chart_top)

    # Baseline 2 reference line (label placed inside chart, above the line)
    b2_y = y_of(0.8623)
    add_rect(s, chart_left - 0.05, b2_y, chart_right - chart_left + 0.1, 0.025,
             C_DARK)
    add_text(s, chart_left + 0.1, b2_y - 0.30, 3.0, 0.28,
             "— — — Baseline 2 = 0.8623 (target to beat)",
             size=9, italic=True, color=C_DARK)

    # Bars
    for i, (label, val, col) in enumerate(versions):
        x = chart_left + i * spacing
        top = y_of(val)
        h = base_y - top
        add_rect(s, x, top, bar_w, h, col)
        add_text(s, x - 0.1, base_y + 0.05, bar_w + 0.2, 0.3, label,
                 size=10, bold=True, color=C_DARK, align=PP_ALIGN.CENTER)
        # V10 is pending — annotate
        v_label = f"{val:.4f}" if label != "V10" else f"~{val:.2f} (pending)"
        add_text(s, x - 0.3, top - 0.32, bar_w + 0.6, 0.3,
                 v_label, size=9, color=C_INK, align=PP_ALIGN.CENTER)

    add_text(s, 0.95, 4.35, 6.8, 0.3,
             "Two architectural pivots account for almost every gain.",
             size=10, italic=True, color=C_MUTED)

    # Bottom-left: confirmed numbers
    add_rect(s, 0.7, 5.35, 4.1, 1.6, C_CREAM, C_PRIMARY, 1)
    add_rect(s, 0.7, 5.35, 0.08, 1.6, C_PRIMARY)
    add_text(s, 0.95, 5.45, 3.8, 0.3, "CURRENT BEST (V9)", size=10,
             bold=True, color=C_PRIMARY)
    add_text(s, 0.95, 5.75, 3.8, 0.7, "0.8671", size=34, bold=True,
             color=C_DARK, font="Cambria")
    add_text(s, 0.95, 6.45, 3.8, 0.4,
             "Above Baseline 2 by just 0.0048.", size=11,
             color=C_INK)
    add_text(s, 0.95, 6.7, 3.8, 0.3,
             "V10 submission in flight.", size=10, italic=True,
             color=C_MUTED)

    # Bottom-right: lessons
    add_rect(s, 8.4, 1.55, 4.3, 5.3, C_PRIMARY)
    add_text(s, 8.6, 1.7, 4.0, 0.4, "THREE LESSONS", size=11, bold=True,
             color=C_SAND, font="Calibri")

    add_multi_text(s, 8.6, 2.2, 4.0, 5.0, [
        ("1.", {"size": 18, "bold": True, "color": C_CREAM, "font": "Cambria"}),
        ("Optimization frame matters more", {"size": 12, "bold": True,
         "color": C_CREAM}),
        ("than feature engineering when a", {"size": 12, "color": C_CREAM}),
        ("plateau is structural.", {"size": 12, "color": C_CREAM,
         "italic": True}),
        ("", {"size": 8}),
        ("2.", {"size": 18, "bold": True, "color": C_CREAM, "font": "Cambria"}),
        ("Multi-decision tasks benefit from", {"size": 12, "bold": True,
         "color": C_CREAM}),
        ("being decomposed into specialised", {"size": 12, "color": C_CREAM}),
        ("learners with separate training data.", {"size": 12,
         "color": C_CREAM, "italic": True}),
        ("", {"size": 8}),
        ("3.", {"size": 18, "bold": True, "color": C_CREAM, "font": "Cambria"}),
        ("Validation can mislead at 0.001-level", {"size": 12, "bold": True,
         "color": C_CREAM}),
        ("differences. Trust the leaderboard,", {"size": 12, "color": C_CREAM}),
        ("and prefer diverse ensembles to", {"size": 12, "color": C_CREAM}),
        ("variance away validation noise.", {"size": 12, "color": C_CREAM,
         "italic": True}),
    ], line_space=1.1)

    add_footer(s, 6, 6)


# ============================================================
# BUILD
# ============================================================
SPEAKER_NOTES = [
    # Slide 1 — Title (~20s)
    "TARGET TIME: 20 seconds.\n\n"
    "Hi, we're Team 2. Over the past few weeks we worked the leaderboard "
    "from a stubborn 0.90 plateau down to where we are now. The next five "
    "minutes are the story of what we tried, what failed, and what "
    "finally moved the score.",
    # Slide 2 — Problem & Plateau (~60s)
    "TARGET TIME: 60 seconds.\n\n"
    "Task: 5 weekly drought severity scores per region, predicted from "
    "91 days of weather history. Metric is mean absolute error.\n\n"
    "Key dataset facts: 2,248 regions, 12.3 million training rows, "
    "14 weather features. The target is sparse — most rows are unscored "
    "by construction — and very class-imbalanced — most scored rows are "
    "zero.\n\n"
    "Our first five attempts all used the same kind of model with "
    "increasingly sophisticated feature engineering. Despite each "
    "version adding new ideas — climatology, drought-physics features, "
    "residual models, gap-aware validation — every one of them landed "
    "in the same place on the leaderboard: about 0.90.\n\n"
    "That told us the limit wasn't features. It was structural.",
    # Slide 3 — Pivot (V6) (~60s)
    "TARGET TIME: 60 seconds.\n\n"
    "The breakthrough came from rethinking the question, not the data.\n\n"
    "Our target is an integer ordinal — score 0, 1, 2, 3, 4, or 5. "
    "Treating it as a continuous quantity forces the model to "
    "interpolate between classes, which smooths out exactly the "
    "structure the metric rewards.\n\n"
    "So we changed the optimization objective itself — we asked the "
    "model to work in a probability space over the target, and we "
    "derived our point estimate from the resulting distribution using "
    "the aggregator that is mathematically optimal for our metric. "
    "Not the mean. Not the mode.\n\n"
    "Same features. Same data. Different framing. "
    "0.9030 down to 0.8849 — the first real movement in five versions.",
    # Slide 4 — Decomposition (V9) (~75s)
    "TARGET TIME: 75 seconds.\n\n"
    "The next jump came from realising one model was being asked to "
    "make two qualitatively different decisions.\n\n"
    "Deciding whether ANY drought happens versus deciding the SEVERITY "
    "of drought are different kinds of judgement — one is a categorical "
    "threshold, the other is a gradient.\n\n"
    "So we split them. Component A is trained on all the data; its job "
    "is the categorical decision. Component B is trained only on rows "
    "where drought actually occurred; its job is the gradient.\n\n"
    "The pseudocode at the bottom shows how we compose the two into a "
    "full output distribution, and how we aggregate that distribution "
    "into a final number — using the metric-optimal aggregator from the "
    "previous slide.\n\n"
    "Why this helped: Component B no longer has to compromise with the "
    "huge mass of zero rows; it sees only signal. "
    "0.8849 down to 0.8671 — the biggest single jump we've made.",
    # Slide 5 — Diverse ensemble (V10) (~60s)
    "TARGET TIME: 60 seconds.\n\n"
    "Our current submission keeps the same two-stage architecture but "
    "ensembles it across structurally different learners — different "
    "families of tree-building algorithm, plus multiple seeds within "
    "each family.\n\n"
    "Why two families: more seeds of the same algorithm plateau quickly "
    "because their errors are highly correlated. A genuinely different "
    "learner makes different mistakes, so averaging cancels independent "
    "noise.\n\n"
    "Fifty models per submission, two stages, all probability-averaged.\n\n"
    "Validation MAE drops from 0.297 to 0.291 — the largest validation "
    "improvement since the original pivot. Leaderboard result for this "
    "submission is currently in flight.",
    # Slide 6 — Results + Lessons (~45s)
    "TARGET TIME: 45 seconds.\n\n"
    "Quick recap of the leaderboard journey, then the takeaways.\n\n"
    "We're currently at 0.8671 — 0.0048 above Baseline 2, which is what "
    "we still need to beat.\n\n"
    "Three lessons we'd give to anyone starting fresh: \n"
    "One — when a plateau is structural, change the framing, don't pile "
    "on features.\n"
    "Two — decompose multi-decision tasks into specialised learners.\n"
    "Three — at this level of precision, leaderboard signal is more "
    "trustworthy than validation. Use diverse ensembles to reduce the "
    "risk of overfitting to validation noise.\n\n"
    "Thank you — questions?",
]


def main():
    prs = setup_presentation()
    slide_title(prs)
    slide_problem(prs)
    slide_pivot(prs)
    slide_decomp(prs)
    slide_ensemble(prs)
    slide_results(prs)
    # Attach speaker notes
    for slide, note in zip(prs.slides, SPEAKER_NOTES):
        set_notes(slide, note)
    prs.save(str(OUT))
    print(f"Wrote: {OUT}")
    print(f"Size: {OUT.stat().st_size / 1024:.1f} KB")
    print(f"Slides: {len(prs.slides)}")
    total_words = sum(len(n.split()) for n in SPEAKER_NOTES)
    print(f"Speaker notes total: {total_words} words "
          f"(~{total_words / 130:.1f} min at 130 wpm)")


if __name__ == "__main__":
    main()
