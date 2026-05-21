"""
Build the presenter script for Team2_Progress_Check.pptx.

Includes full architecture details: feature engineering, training setup,
model parameters, per-horizon results, and the ensemble composition.

Per slide:
  • What's on the slide
  • Architecture / technical details
  • What to say  (speaking script)
  • Questions to expect

Plus timing guide, secrets reminder, key terms, and presenter tips.

Output: Team2_Progress_Check_SCRIPT.docx
"""
from pathlib import Path
from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = Path(__file__).resolve().parent
OUT  = HERE / "Team2_Progress_Check_SCRIPT.docx"

C_PRIMARY = RGBColor(0xB8, 0x50, 0x42)
C_DARK    = RGBColor(0x3D, 0x28, 0x17)
C_INK     = RGBColor(0x1F, 0x1A, 0x12)
C_MUTED   = RGBColor(0x6B, 0x5D, 0x4F)
C_BLUE    = RGBColor(0x1F, 0x4E, 0x79)
C_GREEN   = RGBColor(0x3C, 0x6E, 0x4C)
C_BOX     = RGBColor(0x2C, 0x5F, 0x2D)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def style_doc(doc):
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.font.color.rgb = C_INK

    for lvl, sz, col in [(1, 22, C_DARK), (2, 13, C_PRIMARY), (3, 11, C_BLUE)]:
        h = doc.styles[f"Heading {lvl}"]
        h.font.name  = "Cambria"
        h.font.size  = Pt(sz)
        h.font.color.rgb = col
        h.font.bold  = True


def add_h(doc, text, level=1):
    return doc.add_heading(text, level=level)


def add_p(doc, text, *, bold=False, italic=False, color=None, size=11, align=None):
    p = doc.add_paragraph()
    if align:
        p.alignment = align
    run = p.add_run(text)
    run.font.name  = "Calibri"
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = color
    return p


def add_bullet(doc, text, *, bold=False, italic=False, size=11):
    p   = doc.add_paragraph(style="List Bullet")
    run = p.add_run(text)
    run.font.name   = "Calibri"
    run.font.size   = Pt(size)
    run.font.bold   = bold
    run.font.italic = italic
    return p


def set_cell_shading(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd   = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"),  "clear")
    tc_pr.append(shd)


def add_callout(doc, label, lines, fill_hex="F2EDE2"):
    table = doc.add_table(rows=1, cols=1)
    table.autofit = True
    cell  = table.rows[0].cells[0]
    set_cell_shading(cell, fill_hex)
    p_lbl = cell.paragraphs[0]
    r = p_lbl.add_run(label.upper())
    r.font.bold = True; r.font.size = Pt(10)
    r.font.color.rgb = C_PRIMARY; r.font.name = "Calibri"
    for line in lines:
        p   = cell.add_paragraph()
        run = p.add_run(line)
        run.font.size = Pt(11); run.font.name = "Calibri"
    doc.add_paragraph()


def add_code_box(doc, lines):
    """Monospace box for formulas / pseudocode."""
    table = doc.add_table(rows=1, cols=1)
    table.autofit = True
    cell  = table.rows[0].cells[0]
    set_cell_shading(cell, "F0F0F0")
    first = True
    for line in lines:
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        run = p.add_run(line)
        run.font.name = "Courier New"
        run.font.size = Pt(10)
        run.font.color.rgb = C_DARK
    doc.add_paragraph()


def add_hr(doc):
    p    = doc.add_paragraph()
    pPr  = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bot  = OxmlElement("w:bottom")
    bot.set(qn("w:val"),   "single")
    bot.set(qn("w:sz"),    "6")
    bot.set(qn("w:color"), "B85042")
    pBdr.append(bot)
    pPr.append(pBdr)


def slide_block(doc, num, title, on_slide, arch_paras, arch_bullets,
                script_lines, qa_pairs):
    add_hr(doc)
    add_h(doc, f"Slide {num}  ·  {title}", level=1)

    add_h(doc, "What's on the slide", level=2)
    add_p(doc, on_slide, italic=True, color=C_MUTED)

    add_h(doc, "Architecture & technical details", level=2)
    for para in arch_paras:
        add_p(doc, para)
    if arch_bullets:
        for b in arch_bullets:
            add_bullet(doc, b)

    add_h(doc, "What to say (speaking script)", level=2)
    for line in script_lines:
        add_p(doc, line)

    add_h(doc, "Questions to expect", level=2)
    for q, a in qa_pairs:
        p  = doc.add_paragraph()
        r1 = p.add_run("Q: ")
        r1.font.bold = True; r1.font.color.rgb = C_BLUE
        r1.font.size = Pt(11); r1.font.name = "Calibri"
        r2 = p.add_run(q)
        r2.font.size = Pt(11); r2.font.name = "Calibri"
        p2 = doc.add_paragraph()
        r3 = p2.add_run("A: ")
        r3.font.bold = True; r3.font.color.rgb = C_GREEN
        r3.font.size = Pt(11); r3.font.name = "Calibri"
        r4 = p2.add_run(a)
        r4.font.size = Pt(11); r4.font.name = "Calibri"
    doc.add_paragraph()


# ---------------------------------------------------------------------------
# Slide content
# ---------------------------------------------------------------------------

SLIDES = [

    # -----------------------------------------------------------------------
    (1, "Title",

     "Team name, presentation title, and one-line framing of the talk's arc.",

     # arch paras
     [
         "This is purely a framing slide. The title sets up the talk as a journey — "
         "from a stubborn 0.90 leaderboard wall to breaking Baseline 2. "
         "Process-focused framing works better than result-focused because it shows "
         "reasoning, not just a number.",
     ],
     [],  # no bullets

     # script
     [
         "Good [morning/afternoon]. We're Team 2, and this is our progress update on "
         "the Drought Severity Prediction project.",
         "In the next 5 minutes we'll walk you through what we tried, what hit a wall, "
         "and the two architectural changes that finally moved our score.",
     ],

     # Q&A
     [
         ("What is the goal of the project?",
          "We predict drought severity — an integer from 0 (no drought) to 5 (extreme) — "
          "for 2,248 US regions at five future weekly time horizons (1 to 5 weeks ahead). "
          "The scoring metric is Mean Absolute Error (MAE): the average of |predicted − actual| "
          "across all region-week pairs. Lower is better."),
     ]
    ),

    # -----------------------------------------------------------------------
    (2, "The Problem — and the Wall We Hit First",

     "Dataset overview (2,248 regions, 12.3 M rows, 0–5 severity scale, ~60% zeros) "
     "and results of our first five versions — all stuck near LB 0.90.",

     # arch paras
     [
         "DATASET STRUCTURE",
         "The training file has 12,319,040 rows: 2,248 regions × daily observations "
         "spanning roughly 15 years. The drought score is recorded once per week "
         "(every 7th day per region); the other six days are blank. About 60% of scored "
         "rows are zero (no drought). The test set has 2,248 rows — one per region.",

         "HOW SAMPLES ARE BUILT",
         "For each training sample we take a 91-day window of daily weather data and "
         "extract 347 features from it. The target is the drought score at a specific "
         "horizon ahead (7, 14, 21, 28, or 35 days). Windows are sampled every 14 days "
         "per region (stride). This gives ~860,984 training samples total.",

         "THE 347 FEATURES — what they cover:",
         "  • Rolling stats (14 channels): means 7/14/30/60/91d, std 14/30/91d, "
         "max/min 30/91d, last value, 30-day slope, anomaly vs 91-day mean, trend.",
         "  • Climatology z-scores: per-(region, month) normalisation over 30d and 91d windows.",
         "  • Precipitation indicators: sums/fractions over 7–91 days, dry streak, wet streak.",
         "  • Physics features: VPD (temp − dew point), PET (~0.16 × temp), water balance, SPI-7/30.",
         "  • Region priors: historical mean, median, std, max, Q50/Q75/Q90, zero-fraction.",
         "  • Long-term drought memory (3-year): mean, max, high-severity fraction, streak, last score.",
         "  • Per-(region, month) Q75 anchor: seasonal severity baseline.",
         "  • Time features: month, day-of-year, horizon (weeks ahead).",

         "GAP-AWARE VALIDATION",
         "To prevent the model from seeing 'nearby future' data during training, "
         "we hold out the last 5 scored windows per region as validation, "
         "with a mandatory 30-day gap between the last training window and the "
         "first validation window. This gives 11,240 validation rows and 845,248 "
         "training rows.",

         "THE 0.90 WALL",
         "All five early versions used LightGBM with L1 (absolute error) loss. "
         "L1 loss is mathematically equivalent to predicting the conditional median "
         "of the target. Given our features, that median converges close to zero because "
         "60% of scores are zero. Five versions of increasingly sophisticated features "
         "all hit the same LB floor: 0.9040, 0.9187, 0.9030, and 0.9288. "
         "The diagnosis: the bottleneck was the loss function, not the features.",
     ],
     [],

     # script
     [
         "Our dataset has over 12 million rows across 2,248 regions. Each region has "
         "daily weather readings, and once a week we have a drought score from 0 to 5.",
         "About 60% of those scores are zero. That sounds manageable, but it means a "
         "model that plays it safe and leans toward zero will look fine internally — "
         "and still fail on the real test.",
         "For our first five versions we engineered 347 features from each 91-day "
         "weather window: rolling statistics, seasonal benchmarks, physics-based "
         "drought indicators, and long-term regional drought history. "
         "Every version used the same underlying model type with L1 loss, "
         "and every version stuck around 0.90 on the leaderboard.",
         "The diagnosis: the wall wasn't a feature problem. It was structural — "
         "L1 loss trains a model to predict the median, and with 60% zeros "
         "the median is almost always zero or near-zero. No feature can change that.",
     ],

     # Q&A
     [
         ("Why did you use a 91-day window?",
          "Drought develops over weeks to months, not days. A 91-day window (about "
          "3 months) captures both short-term weather shocks and slower-building "
          "moisture deficits. We tried shorter and longer windows; 91 days gave "
          "the best validation results."),
         ("Why is the leaderboard score so different from your own validation score?",
          "The test set has more drought events than the training data — a distribution "
          "shift we can't control. Our validation is held out from training data, so it "
          "mirrors the training distribution and looks more optimistic. The absolute gap "
          "is about 0.58 — it affects every team, not just us."),
         ("Why didn't adding better features help?",
          "We were using L1 loss, which trains the model to output the conditional "
          "median of the target. Given our features, that median is nearly always "
          "close to zero. No feature can push the median away from zero when 60% "
          "of the training labels are zero. The loss function has to change, not "
          "the features."),
     ]
    ),

    # -----------------------------------------------------------------------
    (3, "The Pivot — A Different Way to Ask the Model",

     "The insight: treat drought scores as discrete categories, not a continuous "
     "number. Use classification, then derive the median of the output probability "
     "distribution. LB: 0.90 → 0.8849.",

     # arch paras
     [
         "THE CHANGE IN V6",
         "We switched the LightGBM objective from regression_l1 to multiclass "
         "with 6 classes (one per score level 0–5). The model now outputs a "
         "probability vector [P(score=0), P(score=1), …, P(score=5)] for each "
         "(region, horizon). Same 347 features, same gap-aware validation, "
         "same hyperparameters — only the objective changed.",

         "WHY THE MEDIAN, NOT THE MEAN OR MODE",
         "From the probability distribution, we need one point estimate. "
         "The mean gives a fractional value like 1.7, which can never be exactly "
         "right — same 'never exactly correct' problem as before. "
         "The mode (highest-probability class) ignores useful mass in neighbouring "
         "classes. "
         "The median — the smallest integer k where cumulative P(score ≤ k) ≥ 0.5 — "
         "is the provably MAE-optimal estimator from any discrete distribution "
         "(standard result in statistics). It is always an integer and it minimises "
         "expected absolute error. That is the aggregator we use.",

         "HOW THE MEDIAN IS COMPUTED",
         "Sort the six classes 0 to 5. Accumulate probabilities. "
         "The median is the first class where the running sum reaches or exceeds 0.5. "
         "Example: P(0)=0.40, P(1)=0.30 → cumulative at 1 = 0.70 ≥ 0.5, so ŷ = 1.",

         "V6 → V8",
         "V6 (single model, single seed): LB 0.8858. "
         "V8 added 3-seed LightGBM averaging (seeds 7, 42, 123): probability "
         "vectors averaged across the three models before taking the median. "
         "LB 0.8849 — a gain of 0.0009. Confirms LightGBM is very stable "
         "seed-to-seed on this dataset; single-family ensembling plateaus quickly.",
     ],
     [],

     # script
     [
         "The drought score is always an integer — 0, 1, 2, 3, 4, or 5. "
         "Our previous models predicted a continuous number like 1.7, which can "
         "never be exactly right.",
         "The change in V6: instead of predicting one number, the model now "
         "outputs a probability for each of the six possible score values. "
         "That gives us a full picture of the model's uncertainty.",
         "We then derive one number from that distribution — not the average and "
         "not the most common value. We use the value where the cumulative probability "
         "crosses 50%. This is always a whole number, and it is mathematically "
         "proven to minimise average absolute error.",
         "That gave us our first real jump: from 0.90 down to 0.8849.",
     ],

     # Q&A
     [
         ("Why is the median better than the mean or mode for this metric?",
          "For MAE, the optimal point estimate from any probability distribution is the "
          "median — standard result in statistics (the mean is optimal for RMSE). "
          "The mode ignores the probability mass in nearby classes, which matters when "
          "the distribution is spread across two or three classes. The median always "
          "gives a whole number and minimises expected absolute error."),
         ("Could you just round the old regression output to the nearest integer?",
          "We tried — barely helped. L1 regression is trained to minimise continuous "
          "absolute deviation, so the model has already committed to a smooth output "
          "during training. Rounding at the end doesn't fix the smoothing that "
          "happened inside the model. It needs to be trained differently from the start."),
         ("What changed between V6 and V8?",
          "V8 trained three models with seeds 7, 42, and 123. Their six-class probability "
          "vectors were averaged before taking the median. Gained 0.0009 LB — a small "
          "but free improvement. Proved that same-family multi-seed averaging has a "
          "quick ceiling on this dataset."),
     ]
    ),

    # -----------------------------------------------------------------------
    (4, "The Decomposition — One Problem, Two Specialised Parts",

     "V9 architecture: Component A (binary, all data) decides drought vs. no drought; "
     "Component B (multiclass, drought-only rows) decides severity. "
     "Combined via probability composition. LB: 0.8849 → 0.8671.",

     # arch paras
     [
         "THE V9 TWO-STAGE GATE",

         "Component A — binary classifier",
         "Objective: LightGBM binary classification (binary_logloss). "
         "Target: 1 if score ≥ 1, else 0 ('is there any drought?'). "
         "Training data: all scored rows (~1.76 M rows). "
         "Output: a single probability p_A = P(drought ≥ 1) for each (region, horizon). "
         "Hyperparameters: learning_rate=0.05, num_leaves=127, min_data_in_leaf=200, "
         "feature_fraction=0.8, bagging_fraction=0.85, L1=0.3, L2=0.5.",

         "Component B — severity classifier",
         "Objective: LightGBM multiclass, 5 classes (num_class=5). "
         "Target: score − 1 for rows where score ≥ 1 (remaps 1→0, 2→1, 3→2, 4→3, 5→4). "
         "Training data: ONLY rows where the actual score is ≥ 1 (~344,000–345,000 rows, "
         "roughly 40% of all scored rows). "
         "Output: a 5-vector p_B = [P(sev=1), P(sev=2), P(sev=3), P(sev=4), P(sev=5)] "
         "given that drought is present. "
         "Hyperparameters: same as A but min_data_in_leaf=80 (smaller because the "
         "drought-only subset is smaller).",

         "PROBABILITY COMPOSITION",
         "The two outputs are combined to produce a full 6-class distribution:",
         "  P(score = 0)         =  1 − p_A",
         "  P(score = k, k ≥ 1) =  p_A  ×  p_B(k)",
         "  Final prediction ŷ  =  median of [P(0), P(1), P(2), P(3), P(4), P(5)]",

         "WHY THIS BEATS THE SINGLE-STAGE V8",
         "A single 6-class model in V8 had to learn two qualitatively different tasks at "
         "the same time: (a) where the 0 vs. ≥1 boundary is, and (b) how to rank "
         "severity levels 1 through 5. The 60% zero mass pulls the softmax toward class 0, "
         "which degrades the model's ability to distinguish mild from severe drought. "
         "Separating them lets Component A see all the zero/non-zero signal clearly, "
         "and lets Component B focus entirely on drought rows without any zero-mass "
         "contamination.",

         "RESULT",
         "V9 LB 0.8671 vs V8 LB 0.8849 — a drop of 0.018, our biggest single jump. "
         "The predicted distribution remained well-calibrated: predicted mean ≈ 1.22, "
         "fraction-zero ≈ 0.29 — almost identical to V8, confirming the gain came from "
         "sharper discrimination, not from inflating drought predictions.",
     ],
     [],

     # script
     [
         "Think of predicting tomorrow's weather. 'Will it rain at all?' and "
         "'If it rains, how heavy?' are two completely different questions. "
         "Forcing one model to answer both at once makes it compromise on each.",
         "V9 separates them. Component A looks at all the data and learns when "
         "drought starts. Component B only ever sees rows where drought is already "
         "happening — about 344,000 rows — so it can focus purely on the difference "
         "between mild and severe drought without the 60% zero-mass pulling it away.",
         "Their outputs are multiplied together to produce a full probability "
         "distribution over all six score levels. We apply the same median rule "
         "as before.",
         "Result: our biggest single jump — LB from 0.8849 to 0.8671.",
     ],

     # Q&A
     [
         ("Why doesn't Component B see the zero rows?",
          "The zero rows carry no information about how severe drought is — they only "
          "tell you drought is absent. Including them would drag Component B's "
          "probabilities toward zero and blur the 1-vs-2-vs-3 gradient. "
          "Keeping it to drought-only rows gives a cleaner training signal."),
         ("Are the two components trained together or separately?",
          "Separately and independently. Each has its own training set, loss function, "
          "and early stopping. They share the same 347 input features but have "
          "completely separate model parameters. They are only combined at prediction time."),
         ("What if Component A is wrong — says no drought when there is?",
          "Then p_A is low, P(score=0) gets most of the probability mass, and the "
          "prediction will be 0 when the truth is ≥ 1. Component A's accuracy is the "
          "most critical factor in the whole pipeline, which is why V10 ensembles "
          "five versions of it across two model families."),
         ("How do you validate the two stages independently?",
          "We log Component A's binary accuracy on the validation set each horizon. "
          "In V10's run it ranged from 0.879 to 0.890 across weeks 1–5. "
          "The severity component is implicitly validated via the overall MAE."),
     ]
    ),

    # -----------------------------------------------------------------------
    (5, "The Diversification — Many Models, Less Error",

     "V10: each component is an ensemble of two model families "
     "(family α × 3 seeds + family β × 2 seeds). Probability vectors averaged. "
     "50 models total. Val MAE: 0.297 → 0.291.",

     # arch paras
     [
         "V10 ENSEMBLE STRUCTURE",
         "V10 keeps the exact V9 two-stage architecture. The only change is that "
         "each component (binary and severity) is now trained with five models instead of one:",

         "Family α (LightGBM)  — seeds 7, 42, 123  (3 models)",
         "Leaf-wise tree growth, histogram-based splits. "
         "Same hyperparameters as V9: lr=0.05, 127 leaves, feature_fraction=0.8, "
         "bagging=0.85, early stopping at 150 rounds, up to 2,000 iterations.",

         "Family β (CatBoost)  — seeds 42, 1337  (2 models)",
         "Symmetric (oblivious) trees, ordered target statistics. "
         "Hyperparameters: lr=0.05, depth=7 (~128 leaves), l2_leaf_reg=3.0, "
         "Bernoulli bootstrap, subsample=0.85, rsm=0.8, early stopping 150 rounds.",

         "PER-HORIZON MODEL COUNT",
         "Per horizon: 5 binary models + 5 severity models = 10 models. "
         "Across 5 horizons: 50 models total.",

         "INFERENCE",
         "Binary probability: mean of the 5 binary models' p_A outputs. "
         "Severity vector: mean of the 5 severity models' p_B vectors (5-class). "
         "These averaged probabilities are composed via the V9 formula and the "
         "median of the resulting 6-class distribution is the final prediction.",

         "WHY TWO FAMILIES RATHER THAN MORE SEEDS OF ONE FAMILY",
         "V6→V8 showed that going from 1 to 3 LightGBM seeds gained only 0.0009 LB. "
         "Same-family models make correlated errors — their trees find similar splits "
         "on the same data. CatBoost uses a fundamentally different tree-building "
         "strategy (symmetric trees, ordered TS instead of leaf-wise growth), "
         "producing models with a measurably different bias-variance signature. "
         "When errors are less correlated, averaging cancels more of them.",

         "V10 VALIDATION RESULTS (from training log)",
         "RUNTIME: About 213 minutes (~3.5 hours) end-to-end on a 16 GB Windows laptop. "
         "V9 took 37 minutes; V10 is roughly 5–6× longer. "
         "Most of the extra time is CatBoost — 2–3× slower per model than LightGBM.",
     ],
     [
         "Week 1: binary accuracy 88.6%,  val MAE (median) = 0.3090",
         "Week 2: binary accuracy 88.8%,  val MAE (median) = 0.2934",
         "Week 3: binary accuracy 89.0%,  val MAE (median) = 0.2834",
         "Week 4: binary accuracy 88.8%,  val MAE (median) = 0.2827",
         "Week 5: binary accuracy 87.9%,  val MAE (median) = 0.2867",
         "Macro average (across all 5 horizons): val MAE = 0.291",
         "Previous best (V9): val MAE = 0.297  →  improvement of 0.006",
     ],

     # script
     [
         "Even the best single model makes random mistakes. Averaging several models "
         "together cancels out those mistakes — but only if the models make different "
         "kinds of mistakes.",
         "We use two model families that share the same general principle — gradient "
         "boosting — but build their trees in fundamentally different ways. "
         "Three runs of family α, two of family β, for each component. "
         "50 models total across all five weekly horizons.",
         "We average their probability vectors first, then apply the composition "
         "formula and the median. Averaging probabilities is more informative than "
         "averaging final predictions.",
         "Validation error dropped from 0.297 to 0.291 — our best yet. "
         "The leaderboard result is still pending.",
     ],

     # Q&A
     [
         ("Why not just train 50 models of the same type?",
          "Because same-type models make highly correlated errors. Our V6→V8 experiment "
          "showed 3 LightGBM seeds gained only 0.0009 LB — the marginal value of more "
          "same-family seeds is nearly zero after the first 2–3. Real diversity comes "
          "from a structurally different model family."),
         ("Why average probabilities instead of predictions?",
          "Averaging predictions can lose information. If model A predicts score 1 and "
          "model B predicts score 3, the average prediction is 2 — but averaging their "
          "probability distributions might show two probability peaks and let the median "
          "land on the correct answer. Probabilities preserve more of each model's "
          "uncertainty."),
         ("How long did this take to train?",
          "About 3.5 hours on our laptop — 213 minutes total. Most of that is CatBoost, "
          "which is 2–3× slower than LightGBM per model. We only train once to produce "
          "the submission."),
         ("Is V10 calibrated correctly?",
          "Yes. The predicted mean on the test set is 1.332 and fraction-zero is 0.264 "
          "— consistent with V8 (mean ~1.26, frac-zero ~0.29) and V9 (mean ~1.22, "
          "frac-zero ~0.29). The ensemble didn't drift the distribution."),
     ]
    ),

    # -----------------------------------------------------------------------
    (6, "Where We Stand — and What We Learned",

     "Full leaderboard bar chart (V1 0.904 → V9 0.8671), V10 pending bar, "
     "Baseline 2 reference at 0.8623, and three key lessons.",

     # arch paras
     [
         "THE FULL VERSION HISTORY",
         "V1 (base + region stats): LB 0.9040. "
         "V3 (climatology + physics features): LB 0.9030. "
         "V5 (gap-aware validation + multi-objective ensemble): LB 0.9288 — "
         "worse, confirming the L1 ceiling.",
         "V6 (classification + median aggregator): LB 0.8858 — first breakthrough.",
         "V8 (3-seed LGB average): LB 0.8849 — small additional gain.",
         "V9 (two-stage gate): LB 0.8671 — biggest jump, current best.",
         "V10 (two-family ensemble): val MAE 0.291, LB pending.",

         "THE FAILED WEEKMIX EXPERIMENT",
         "After V9, we tried blending V8 (weeks 1–3) and V9 (weeks 4–5) into one "
         "submission, reasoning that each version might be stronger on certain horizons. "
         "Our validation MAE for this blend was 0.293 — between V8 and V9 on val. "
         "On the leaderboard it scored 0.8731, which is WORSE than V9 alone (0.8671). "
         "Lesson: per-horizon validation differences at the 0.004 level are pure noise — "
         "not a reliable signal for submission decisions.",

         "THREE LESSONS",
         "1. Optimization frame > feature engineering when you are on a structural floor. "
         "Five versions of feature engineering moved nothing; changing the loss function "
         "broke the 0.90 wall immediately.",
         "2. Decompose multi-decision problems into specialised sub-models. "
         "A single model compromising between 'is there drought?' and 'how severe?' "
         "is worse than two focused specialists.",
         "3. Validation noise at the 0.001 level is real. Don't chase marginal val "
         "improvements; use diverse ensembles so random model variance averages out.",
     ],
     [],

     # script
     [
         "Here is the full picture. We went from 0.90 down to 0.8671 — currently "
         "0.0048 above Baseline 2, with V10 still to be confirmed.",
         "Two decisions did almost all the work: changing how we frame the prediction "
         "in V6, and splitting it into two specialists in V9. "
         "More features and more seeds helped a little at best.",
         "We also tried a blended submission — mixing V8 and V9 across horizons — "
         "and it scored worse than V9 alone. That taught us that small validation "
         "differences are noise, not signal.",
         "Three lessons: when you're stuck, change the question, not just the data. "
         "Split complex decisions into focused sub-problems. "
         "And trust real test results over your own validation scores at fine margins.",
     ],

     # Q&A
     [
         ("What is your next step after V10?",
          "First, confirm V10's leaderboard result. Then we're looking at a "
          "sequence-based architecture — an LSTM or Transformer over the raw 91-day "
          "daily weather window. Our hand-engineered rolling features summarise the "
          "sequence but may lose useful temporal patterns. The top teams are at ~0.80, "
          "which suggests significant signal we haven't captured yet."),
         ("Why is there such a gap between val MAE (~0.29) and leaderboard (~0.87)?",
          "Validation is sampled from the same training distribution. The leaderboard "
          "test set has a different, harder drought distribution. The ~0.58 gap is a "
          "property of the dataset and affects every team. It does not mean our model "
          "is overfitting — it means train and test come from different drought regimes."),
         ("The weekmix performed worse — why?",
          "Per-horizon validation differences at the 0.002–0.004 level are within "
          "the noise of our validation setup. The leaderboard reveals the truth: "
          "V9 is uniformly better than V8 at every horizon, and mixing them only "
          "dilutes V9's gains. The countermeasure is to use diverse ensembles "
          "(V10's approach) so that random model variance averages out rather than "
          "trying to pick winners per-horizon from noisy val signals."),
         ("If V10 doesn't beat Baseline 2, what then?",
          "We'd move to a sequence model architecture — LSTM or Transformer over "
          "the raw daily weather sequence. Alternatively, per-cluster sub-models: "
          "segment the 2,248 regions by drought climate signature and train a "
          "specialised V9-style model per cluster."),
     ]
    ),
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    doc = Document()

    for section in doc.sections:
        section.left_margin   = Cm(2.5)
        section.right_margin  = Cm(2.5)
        section.top_margin    = Cm(2.5)
        section.bottom_margin = Cm(2.0)

    style_doc(doc)

    # Cover
    cover = doc.add_paragraph()
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cover.add_run("Team 2  —  Presenter Script")
    r.font.name = "Cambria"; r.font.size = Pt(26)
    r.font.bold = True; r.font.color.rgb = C_DARK

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = sub.add_run("Data Mining 2026  ·  Progress Check  ·  5-minute presentation")
    r2.font.name = "Calibri"; r2.font.size = Pt(13)
    r2.font.italic = True; r2.font.color.rgb = C_PRIMARY

    doc.add_paragraph()

    # How to use
    add_callout(doc, "How to use this document",
        [
            "1.  The 'Architecture & technical details' section for each slide is your "
            "main source of understanding — it explains what we actually did and why.",
            "2.  'What to say' is the speaking script for the room — use it as-is or "
            "paraphrase in your own words.",
            "3.  Review 'Questions to expect' before the presentation. Prepare answers "
            "for at least the first two questions per slide.",
            "4.  Keep to time: 5 minutes is strict. Trim Slide 2 or 5 first if running long.",
        ])

    # Secrets callout
    add_callout(doc, "Keep these details indirect  —  so other teams cannot copy our approach",
        [
            "DO NOT say: 'we switched to multiclass classification with 6 classes'.",
            "SAY instead: 'we changed the optimization objective and worked in probability "
            "space over the target'.",
            "",
            "DO NOT say: 'we take the median of the cumulative distribution'.",
            "SAY instead: 'the point estimate that is optimal for our metric — not the "
            "mean, not the mode'.",
            "",
            "DO NOT name LightGBM or CatBoost.",
            "SAY instead: 'two structurally different boosting families'.",
            "",
            "DO NOT say: 'Stage 1 is a binary classifier, Stage 2 is a multiclass model "
            "trained only on drought rows'.",
            "SAY instead: 'Component A handles the threshold decision, Component B handles "
            "the severity gradient'.",
        ],
        fill_hex="EAF1EA")

    # Timing
    add_callout(doc, "Timing guide",
        [
            "Slide 1  Title                                ~20 s",
            "Slide 2  Problem & the 0.90 wall              ~60 s",
            "Slide 3  The pivot (classification + median)  ~60 s",
            "Slide 4  The decomposition (V9)               ~75 s",
            "Slide 5  The diversification (V10)            ~60 s",
            "Slide 6  Results & lessons                    ~45 s",
            "",
            "Total ~5 min 20 s at a relaxed pace.  "
            "Short on time? Cut Slide 5 to 30 s: 'two model families, 50 models, "
            "val MAE improved from 0.297 to 0.291'. Move on.",
        ])

    # Slide sections
    for entry in SLIDES:
        num, title, on_slide, arch_paras, arch_bullets, script_lines, qa_pairs = entry
        slide_block(doc, num, title, on_slide, arch_paras, arch_bullets,
                    script_lines, qa_pairs)

    # Composition formula callout
    add_hr(doc)
    add_h(doc, "V9 / V10 composition formula (reference)", level=1)
    add_p(doc, "This is the exact formula used to combine the two components "
               "into a full 6-class probability distribution:")
    add_code_box(doc, [
        "  p_A        =  P(drought >= 1)              [output of Component A]",
        "  p_B(k)     =  P(severity = k | drought)    [output of Component B, k = 1..5]",
        "",
        "  P(score = 0)     =  1 - p_A",
        "  P(score = k>=1)  =  p_A  x  p_B(k)",
        "",
        "  Prediction  =  median of [P(0), P(1), P(2), P(3), P(4), P(5)]",
        "               =  smallest integer k where sum P(0..k) >= 0.5",
        "",
        "  In V10: p_A and p_B are each the MEAN of 5 model outputs",
        "          (3 x family-alpha  +  2 x family-beta)",
    ])

    # Key terms
    add_hr(doc)
    add_h(doc, "Key terms (quick reference)", level=1)
    terms = [
        ("MAE",
         "Mean Absolute Error — average of |predicted − actual| over all predictions. "
         "Our scoring metric. Lower is better."),
        ("L1 regression",
         "Model trained to minimise absolute error. Mathematically predicts the "
         "conditional median of the target — which hits a hard floor of ~0.90 on "
         "this dataset."),
        ("Multi-class classification",
         "Model that outputs a probability for each class label (0, 1, 2, 3, 4, 5). "
         "The six probabilities sum to 1. Used from V6 onward."),
        ("Median of a discrete distribution",
         "The smallest class where the cumulative probability reaches 0.5. "
         "Provably the MAE-optimal point estimate. Always an integer."),
        ("Two-stage gate (V9 / V10)",
         "Component A: binary, P(score >= 1). "
         "Component B: 5-class severity model trained on drought-only rows. "
         "Combined: P(0) = 1 − p_A;  P(k>=1) = p_A × p_B(k)."),
        ("Gap-aware validation",
         "30-day mandatory gap between last training window and first validation "
         "window — prevents temporal leakage. Last 5 windows per region = 11,240 val rows."),
        ("Gradient boosting",
         "Ensemble of decision trees where each tree corrects the errors of the "
         "previous one. Both model families (LightGBM and CatBoost) are "
         "gradient boosting methods but differ in how they grow trees."),
        ("Probability averaging",
         "Average the full probability vectors across models, THEN take the median. "
         "Better than averaging the final predictions because it preserves each "
         "model's uncertainty information."),
        ("Baseline 2",
         "Strongest reference benchmark: LB = 0.8623. Our current best (V9) is 0.8671, "
         "which is 0.0048 above it. V10 aims to close or cross that gap."),
        ("VPD / PET / SPI",
         "Physics-based drought indicators. VPD = vapour pressure deficit (temp minus "
         "dew point). PET = potential evapotranspiration. SPI = standardised precipitation "
         "index (how anomalous recent rainfall is vs. long-run average)."),
    ]
    for term, defn in terms:
        p    = doc.add_paragraph()
        run1 = p.add_run(term + "  —  ")
        run1.font.bold = True; run1.font.color.rgb = C_PRIMARY
        run1.font.size = Pt(11); run1.font.name = "Calibri"
        run2 = p.add_run(defn)
        run2.font.size = Pt(11); run2.font.name = "Calibri"

    # Presenter tips
    add_hr(doc)
    add_h(doc, "Presenter tips", level=1)
    tips = [
        "Rehearse with a timer. 5 minutes feels long until you're in front of people — "
        "it will feel short. Trim first, rehearse second.",
        "Slide 2: don't read every number. Pick three: '2,248 regions, 12 million rows, "
        "60% zero scores — and we hit a wall at 0.90 for five versions.'",
        "Slide 3: pause slightly after 'not the mean, not the mode'. "
        "That line is the indirection punchline. Let it land before moving on.",
        "Slide 4: walk left-to-right through the three boxes out loud. Then point to the "
        "formula once: 'the two outputs are multiplied together'. Don't read the formula.",
        "Slide 5: the key sentence is 'same-family models make correlated errors — "
        "different families don't'. Say it, show the val numbers, move on.",
        "Slide 6: hold eye contact when saying the three lessons. Don't read off the slide.",
        "If short on time: compress Slide 5 to one sentence + the val MAE numbers. "
        "Everything else should stay.",
        "If interrupted with a question mid-talk: 'Great question — I'll come back to that "
        "right after the next slide.' Then actually do it.",
        "If you don't know an answer: 'We haven't measured that directly — our hypothesis "
        "is X but I'd want to verify first.' More credible than guessing.",
    ]
    for tip in tips:
        add_bullet(doc, tip)

    doc.add_paragraph()
    add_p(doc, "Good luck! You have everything you need.",
          italic=True, color=C_PRIMARY, size=12,
          align=WD_ALIGN_PARAGRAPH.CENTER)

    doc.save(str(OUT))
    print(f"Wrote: {OUT}")
    print(f"Size:  {OUT.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
