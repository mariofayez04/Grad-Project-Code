"""Builds the TM471 Part B presentation from the project's figures and data/evaluation/results.md.

usage (needs python-pptx, not in requirements.txt): python report/make_deck.py . "report/Presentation Mario Fayez Sobhy 23510186.pptx" 317
"""
import re
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

ROOT = Path(sys.argv[1])
OUT = sys.argv[2]
TESTS = sys.argv[3]
FIG = ROOT / "report" / "figures"

RES = (ROOT / "data" / "evaluation" / "results.md").read_text(encoding="utf-8")

GREEN = RGBColor(0x1E, 0x5B, 0x48)
GREEN_DARK = RGBColor(0x14, 0x3F, 0x32)
MINT = RGBColor(0xDD, 0xEB, 0xE3)
SAGE = RGBColor(0xF4, 0xF6, 0xF2)
INK = RGBColor(0x15, 0x20, 0x1C)
MUTED = RGBColor(0x5C, 0x68, 0x63)
LINE = RGBColor(0xDF, 0xE5, 0xDE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ORANGE = RGBColor(0xD9, 0x82, 0x2B)
BLUE = RGBColor(0x2F, 0x6E, 0x9B)
GREY = RGBColor(0xB5, 0xBE, 0xB9)
FONT = "Calibri"


# ---------- numbers from results.md ----------
def row(label, section=None):
    text = RES if section is None else RES[RES.index(section):]
    m = re.search(r"^\| " + re.escape(label) + r" \|(.+)$", text, re.M)
    return [c.strip() for c in m.group(1).strip().strip("|").split("|")]


def pct(s):
    return float(s.replace("%", "").replace(",", ""))


cal = row("Calories")
prot = row("Protein")
items_served = re.search(r"Food items served: ([\d,]+)", RES).group(1)
allergen_items = re.search(r"Items containing a stated allergen: \*\*(\d+)\*\*", RES).group(1)
speed = re.search(r"mean \*\*([\d.]+) s\*\*", RES).group(1)
fb = {}
for line in RES[RES.index("## 6."):RES.index("Disliked foods served")].splitlines():
    m = re.match(r"\| (dislikes [^|]+) \| (no feedback|with feedback) \|(.+)\|$", line)
    if m:
        fb.setdefault(m.group(2), []).append([pct(c) for c in m.group(3).split("|")])
fb = {k: [round(sum(w) / len(v), 1) for w in zip(*v)] for k, v in fb.items()}
nut_names = ["Calcium", "Fiber", "Iron", "Potassium", "Saturated fat", "Sodium"]
nut = {n: [pct(c) for c in row(n, "## 8.")] for n in nut_names}
print("numbers:", cal, prot, items_served, allergen_items, speed, fb, nut)

# ---------- helpers ----------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=None, name=None):
    """runs: a string, or a list of paragraphs; each paragraph a string or a list of (text, {opts})."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        parts = [(para, {})] if isinstance(para, str) else para
        for t, o in parts:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return box


def card(slide, x, y, w, h, fill=WHITE, line=LINE, radius=0.06):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(0.75)
    s.shadow.inherit = False
    return s


def picture(slide, path, x, y, w, h, align="center"):
    """Fit an image inside the box, keeping its shape."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2 if align == "center" else x
    py = y + (h - ph) / 2
    return slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))


def framed(slide, path, x, y, w, h, pad=0.14):
    """A picture on a white rounded card, the card sized to the picture."""
    iw, ih = Image.open(path).size
    scale = min((w - 2 * pad) / iw, (h - 2 * pad) / ih)
    pw, ph = iw * scale, ih * scale
    cx, cy = x + (w - pw - 2 * pad) / 2, y + (h - ph - 2 * pad) / 2
    card(slide, cx, cy, pw + 2 * pad, ph + 2 * pad, radius=0.03)
    return slide.shapes.add_picture(str(path), Inches(cx + pad), Inches(cy + pad), Inches(pw), Inches(ph))


page_no = [0]


def new_slide(eyebrow, title, dark=False):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = GREEN if dark else SAGE
    page_no[0] += 1
    if eyebrow:
        text(s, 0.7, 0.45, 9, 0.3, eyebrow.upper(), size=12, bold=True, color=MINT if dark else GREEN, name="Eyebrow")
    if title:
        text(s, 0.7, 0.75, 11.9, 0.8, title, size=30, bold=True, color=WHITE if dark else INK, name="Title")
    if not dark and page_no[0] > 1:
        text(s, 0.7, 7.05, 8, 0.25, "AI Personalized Nutrition Recommendation System  ·  Mario Fayez Sobhy", size=10,
             color=MUTED, name="Footer")
        text(s, 11.6, 7.05, 1.05, 0.25, str(page_no[0]), size=10, color=MUTED, align=PP_ALIGN.RIGHT, name="Page number")
    return s


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def bullets(slide, x, y, w, h, items, size=16, color=INK, gap=8):
    paras = []
    for it in items:
        if isinstance(it, tuple):
            paras.append([(it[0] + "  ", {"bold": True}), (it[1], {"color": MUTED})])
        else:
            paras.append(it)
    return text(slide, x, y, w, h, paras, size=size, color=color, spacing=gap)


def dot(slide, x, y, d, fill, label=None, label_color=WHITE, size=14):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if label:
        tf = s.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size, r.font.bold, r.font.name = Pt(size), True, FONT
        r.font.color.rgb = label_color
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return s


def stat(slide, x, y, w, h, value, label, sub=None, color=GREEN):
    card(slide, x, y, w, h)
    text(slide, x + 0.3, y + 0.25, w - 0.6, 0.9, value, size=44, bold=True, color=color)
    text(slide, x + 0.3, y + 1.2, w - 0.6, 0.4, label, size=15, bold=True)
    if sub:
        text(slide, x + 0.3, y + 1.6, w - 0.6, h - 1.7, sub, size=12.5, color=MUTED)


def style_chart(chart, colors, legend=True, maxv=100):
    chart.font.name = FONT
    chart.font.size = Pt(12)
    chart.font.color.rgb = MUTED
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12)
    va = chart.value_axis
    va.maximum_scale = maxv
    va.minimum_scale = 0
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    ca = chart.category_axis
    ca.format.line.color.rgb = LINE
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = INK
    for s, c in zip(chart.plots[0].series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
        s.format.line.color.rgb = c


# ---------- 1. title ----------
s = new_slide(None, None, dark=True)
text(s, 0.8, 0.8, 6.6, 0.3, "TM471 GRADUATION PROJECT  ·  PART B", size=13, bold=True, color=MINT)
text(s, 0.8, 1.3, 6.6, 2.2, "AI Personalized Nutrition Recommendation System", size=40, bold=True, color=WHITE)
text(s, 0.8, 3.45, 6.4, 0.9, "NutriPlan AI: weekly meal plans built from food data, "
     "fitted to your targets, and learning from what you actually eat.", size=17, color=MINT)
info = [[("Student  ", {"color": MINT}), ("Mario Fayez Sobhy  ·  ID 23510186", {"bold": True})],
        [("Tutor  ", {"color": MINT}), ("Dr. Dina Amer", {"bold": True})],
        [("Supervisor  ", {"color": MINT}), ("Dr. Eid Emary", {"bold": True})],
        [("Faculty of Artificial Intelligence, Arab Open University, Egypt Branch", {"color": MINT})],
        [("Fall 2026/2027", {"color": MINT})]]
text(s, 0.8, 4.6, 6.6, 2.3, info, size=16, color=WHITE, spacing=6)
picture(s, FIG / "fig_4_7_plan.png", 7.75, 0.75, 4.9, 6.0)
notes(s, "Good morning. My name is Mario Fayez Sobhy and this is my TM471 graduation project, the AI Personalized "
         "Nutrition Recommendation System, which I called NutriPlan AI. My tutor is Dr. Dina Amer and my supervisor is "
         "Dr. Eid Emary. In the next minutes I will explain the problem, the design, how I built it, how I tested it, "
         "and the results, and then I will show it working.")

# ---------- 2. problem ----------
s = new_slide("Introduction", "Why another meal planner?")
probs = [("1", "Plans ignore the person", "Most free plans are fixed menus. They do not read \"I hate mushrooms\" "
                                          "or \"I'm allergic to shrimp\"."),
         ("2", "Numbers are hard by hand", "Hitting a calorie target and a protein, carb and fat split every day "
                                           "needs gram-level arithmetic."),
         ("3", "Local food is missing", "Koshari, ful and molokhia are rarely in food apps, so Egyptian users "
                                         "cannot follow the plans."),
         ("4", "Plans never learn", "If you skip a meal every week, the next plan serves it again.")]
for i, (n, head, body) in enumerate(probs):
    x = 0.7 + i * 3.03
    card(s, x, 1.85, 2.83, 3.0)
    dot(s, x + 0.3, 2.15, 0.55, MINT, n, GREEN, 16)
    text(s, x + 0.3, 2.95, 2.3, 0.7, head, size=17, bold=True)
    text(s, x + 0.3, 3.65, 2.3, 1.5, body, size=13.5, color=MUTED)
card(s, 0.7, 5.2, 11.93, 1.3, fill=MINT, line=None, radius=0.12)
text(s, 1.0, 5.4, 11.4, 0.9, [[("Aim  ", {"bold": True, "color": GREEN}),
                                ("A web app that turns a short profile and one free-text sentence into a 7-day plan "
                                 "that meets the user's targets, never serves a stated allergen, and adapts to the "
                                 "meals the user eats or skips.", {})]], size=16, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "The problem has four parts. Free plans are fixed and do not read what the person likes or is allergic to. "
         "Meeting calorie and macro targets by hand is tedious. Egyptian dishes are missing from most apps. And plans "
         "do not learn. So the aim was one web app that solves all four together.")

# ---------- 3. objectives ----------
s = new_slide("Introduction", "Objectives and what was delivered")
objs = [("Calculate daily targets", "Mifflin-St Jeor BMR, activity, goal, safety floor, macro split",
         "Done"),
        ("Understand free-text preferences", "BERT food NER plus an allergen dictionary that always double-checks",
         "Done"),
        ("Build a 7-day plan that hits the targets", "3 to 5 meals a day from 3,204 foods, grams solved by optimisation",
         "Done"),
        ("Learn from eaten and skipped meals", "Taste vector and food penalties carried to next week", "Done"),
        ("Deliver a usable, hosted web app", "Accounts, nutrients, shopping list, PDF, weight tracking, live on Vercel",
         "Done"),
        ("Evaluate it honestly", f"{TESTS} automated tests, 12-part evaluation, simulated testers", "Done")]
for i, (o, how, st) in enumerate(objs):
    y = 1.75 + i * 0.84
    card(s, 0.7, y, 11.93, 0.72, radius=0.18)
    dot(s, 0.92, y + 0.16, 0.4, GREEN, str(i + 1), WHITE, 13)
    text(s, 1.55, y + 0.08, 4.6, 0.56, o, size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 6.2, y + 0.08, 5.2, 0.56, how, size=13.5, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 11.45, y + 0.08, 1.0, 0.56, st, size=14, bold=True, color=GREEN, anchor=MSO_ANCHOR.MIDDLE,
         align=PP_ALIGN.RIGHT)
notes(s, "These were the six objectives from Part A. All six were delivered. The last one matters: every number in "
         "this talk comes from a script in the project that anyone can run again.")

# ---------- 4. requirements ----------
s = new_slide("Analysis", "Requirements and use cases")
framed(s, FIG / "fig_3_1_use_case.png", 0.55, 1.6, 6.9, 5.35)
card(s, 7.75, 1.75, 4.88, 5.05)
text(s, 8.05, 1.98, 4.3, 0.4, "Non-functional requirements", size=17, bold=True)
bullets(s, 8.05, 2.5, 4.35, 4.2, [
    ("Safety", "a stated allergen is never served"),
    ("Speed", "a full week in under 10 seconds"),
    ("Privacy", "email and password sign-in; each person sees only their own data"),
    ("Usability", "plain words, works on a phone, light and dark mode"),
    ("Honesty", "for education only, not medical advice"),
], size=14.5, gap=9)
notes(s, "The use case diagram shows what one user can do: sign up, enter a profile, get a plan, mark meals eaten or "
         "skipped, swap a food, ask for a new meal or day, download a PDF, log weight and finish the week. On the "
         "right are the non-functional requirements; safety came first.")

# ---------- 5. architecture ----------
s = new_slide("Design", "Architecture: small modules, one job each")
framed(s, FIG / "fig_4_1_architecture.png", 0.55, 1.55, 7.6, 5.4)
card(s, 8.45, 1.75, 4.18, 5.05)
bullets(s, 8.75, 2.0, 3.65, 4.7, [
    ("calculator", "targets from the profile"),
    ("parser", "free text to block, avoid, prefer"),
    ("embeddings", "food meaning as 384 numbers"),
    ("planner", "the week, meal by meal"),
    ("feedback", "what next week should change"),
    ("db, auth", "SQLite on a PC; Supabase Postgres and Supabase Auth online"),
    ("app", "the Streamlit pages"),
], size=16, gap=13)
notes(s, "The system is split into Python modules with one job each. The Streamlit app only calls them. The same "
         "database code runs on SQLite on my PC and on Supabase Postgres online, chosen by one setting, so the tests "
         "run on both.")

# ---------- 6. data ----------
s = new_slide("Design", "Data: USDA foods plus 20 Egyptian dishes")
stat(s, 0.7, 1.75, 2.85, 2.25, "3,184", "USDA SR Legacy foods", "cleaned from 7,793, public domain")
stat(s, 3.75, 1.75, 2.85, 2.25, "20", "Egyptian dishes", "home recipes built from USDA ingredients", color=ORANGE)
stat(s, 0.7, 4.2, 2.85, 2.6, "9", "allergen groups", "milk, egg, peanut, tree nut, shellfish, fish, soy, wheat, "
     "sesame; tagged from food names")
stat(s, 3.75, 4.2, 2.85, 2.6, "384", "numbers per food", "sentence embedding (all-MiniLM-L6-v2) used for similar "
     "foods and taste", color=BLUE)
framed(s, FIG / "fig_3_3_erd.png", 6.85, 1.55, 5.95, 5.4)
notes(s, "The food data is USDA SR Legacy, cleaned down to 3,184 foods that people actually eat, plus 20 Egyptian "
         "dishes I wrote as recipes of USDA ingredients, so their nutrients and allergens come from real data. Every "
         "food has allergen and diet tags and an embedding. On the right is the database design: users, plans, "
         "plan items, swaps, choices, weights and feedback.")

# ---------- 7. parser ----------
s = new_slide("Implementation  ·  AI part 1", "Understanding what the user writes")
framed(s, FIG / "fig_4_2_parser.png", 0.55, 1.55, 12.25, 3.4)
ex = [("I'm allergic to peanuts", "Never included", RGBColor(0xF6, 0xE3, 0xDD), RGBColor(0x8A, 0x3B, 0x24)),
      ("I don't like mushroms", "Less often  (spelling fixed)", RGBColor(0xEC, 0xEE, 0xEA), INK),
      ("I love chicken and rice", "More often", MINT, GREEN),
      ("Cod is not safe for me", "Asks the user to check", RGBColor(0xFB, 0xF4, 0xD9),
       RGBColor(0x7A, 0x5B, 0x0B))]
for i, (said, read, fill, ink) in enumerate(ex):
    x = 0.7 + i * 3.03
    card(s, x, 5.2, 2.83, 1.6)
    text(s, x + 0.25, 5.38, 2.4, 0.6, f"“{said}”", size=14, bold=True)
    card(s, x + 0.25, 6.08, 2.33, 0.5, fill=fill, line=None, radius=0.5)
    text(s, x + 0.25, 6.08, 2.33, 0.5, read, size=12.5, bold=True, color=ink, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
notes(s, "The first AI part reads the free text. A BERT model trained to find food names, FoodBaseBERT-NER, finds the "
         "foods; rules read the cue words like allergic, hate and love. For safety, allergies never depend on the "
         "model alone: a fixed allergen dictionary always checks too. Spelling mistakes are fixed and shown to the "
         "user, and a sentence the system cannot understand is shown back as a question instead of being guessed.")

# ---------- 8. planner ----------
s = new_slide("Implementation  ·  AI part 2", "Building the week")
framed(s, FIG / "fig_4_3_planner.png", 0.55, 1.55, 12.25, 3.0)
steps = [("Filter", "remove allergens, diet-mode foods and anything blocked"),
         ("Score", "taste similarity, liked and disliked foods, variety, nutrients"),
         ("Combine", "2 to 4 foods into a sensible meal (protein, carb, vegetable)"),
         ("Solve grams", "bounded least squares so each meal fits its share of the targets")]
for i, (h, b) in enumerate(steps):
    x = 0.7 + i * 3.03
    card(s, x, 4.85, 2.83, 1.95)
    dot(s, x + 0.25, 5.08, 0.45, GREEN, str(i + 1), WHITE, 13)
    text(s, x + 0.85, 5.1, 1.9, 0.42, h, size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.25, 5.7, 2.4, 1.0, b, size=13, color=MUTED)
notes(s, "The planner builds each meal in four steps. It filters out anything unsafe, scores the remaining foods, "
         "combines two to four foods into a meal that makes sense, and then solves the grams with bounded least "
         f"squares so the day lands on the targets. A full week takes about {speed} seconds.")

# ---------- 9. feedback ----------
s = new_slide("Implementation  ·  AI part 3", "Learning from eaten and skipped meals")
framed(s, FIG / "fig_4_4_feedback.png", 0.55, 1.55, 6.6, 3.0)
framed(s, FIG / "fig_4_8_meals.png", 7.35, 1.55, 5.45, 5.35)
bullets(s, 0.75, 4.85, 6.3, 2.0, [
    ("Eaten", "moves the user's taste vector toward that food"),
    ("Skipped", "moves it away and adds a penalty for that food and its family"),
    ("Not marked", "left out, or counted as skipped if the user chooses"),
], size=14.5, gap=8)
notes(s, "The third AI part is the feedback loop. Every meal card has Eaten and Skipped. When the user finishes the "
         "week, eaten foods pull a taste vector toward them and skipped foods push it away, using the same "
         "embeddings, so similar foods are affected too. There is no model training: it is vector arithmetic on "
         "pre-trained embeddings, which works from the first week.")

# ---------- 10. implementation ----------
s = new_slide("Implementation", "Technology, hosting and security")
cols = [("Built with", ["Python 3.13, Streamlit", "pandas, NumPy, SciPy", "Hugging Face transformers",
                        "sentence-transformers", "fpdf2 for the PDF"]),
        ("Runs on", ["Docker image on Vercel (Frankfurt)", "Supabase Postgres database", "Supabase Auth for passwords",
                     "SQLite on a PC, no internet needed", "GitHub keep-alive job twice a week"]),
        ("Kept safe by", ["Row level security on every table", "Sign-in links that expire in 30 days",
                          "Sign out ends every saved link", "Lock after repeated wrong passwords",
                          "Secrets only in Vercel settings"])]
for i, (h, items) in enumerate(cols):
    x = 0.7 + i * 4.03
    card(s, x, 1.75, 3.83, 3.75)
    text(s, x + 0.3, 1.98, 3.3, 0.4, h, size=18, bold=True, color=GREEN)
    bullets(s, x + 0.3, 2.55, 3.3, 2.9, items, size=15, gap=10)
card(s, 0.7, 5.75, 11.93, 1.05, fill=MINT, line=None, radius=0.15)
text(s, 1.0, 5.75, 11.4, 1.05, [[("One code base  ", {"bold": True, "color": GREEN}),
                                 ("The same app runs on a PC with SQLite and online with Supabase; a single setting, "
                                  "SUPABASE_DB_URL, picks the database.", {})]], size=15.5, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Everything is free and open: Python and Streamlit, two Hugging Face models, and the USDA data. The live "
         "site is a Docker container on Vercel, with the database and sign-in on Supabase. Security was a "
         "requirement: row level security blocks Supabase's public API, sign-in links expire and are ended by sign "
         "out, and repeated wrong passwords lock the account for a while.")

# ---------- 11. the app ----------
s = new_slide("Implementation", "The finished app")
framed(s, FIG / "fig_4_7_plan.png", 0.55, 1.5, 5.75, 5.45)
framed(s, FIG / "fig_4_11_nutrients.png", 6.35, 1.5, 6.45, 5.45)
notes(s, "This is the finished app. The Plan page shows the targets and what the app understood. The Nutrients page "
         "compares fiber, sodium, calcium and others with daily references. The Shopping, Progress and Profile "
         "pages are in the demo. I will show all of this live in the demo.")

# ---------- 12. testing ----------
s = new_slide("Testing", "How it was tested")
stat(s, 0.7, 1.75, 2.85, 2.3, TESTS, "automated tests", "pytest, run on SQLite and on Postgres")
stat(s, 3.75, 1.75, 2.85, 2.3, "12", "evaluation parts", "one script measures accuracy, safety, learning, speed",
     color=BLUE)
stat(s, 0.7, 4.25, 2.85, 2.55, "24", "simulated testers", "4 weeks each, clicking every feature", color=ORANGE)
stat(s, 3.75, 4.25, 2.85, 2.55, "32", "hand-labelled sentences", "plus 141 new wordings in 3 sets")
card(s, 6.85, 1.75, 5.78, 5.05)
text(s, 7.15, 1.98, 5.2, 0.4, "What the tests cover", size=17, bold=True)
bullets(s, 7.15, 2.5, 5.2, 4.2, [
    ("Unit", "calculator, parser, planner, feedback, shopping, nutrients, PDF"),
    ("App", "every page through Streamlit's AppTest: sign up, plan, swap, eaten and skipped, finish week"),
    ("Database", "the same tests on a throwaway Postgres in Docker"),
    ("Security", "expired and tampered sign-in links, sign out, lockout"),
    ("Manual", "every page at laptop and phone widths, light and dark"),
], size=15, gap=12)
notes(s, f"Testing was at three levels. {TESTS} automated tests cover every module and every page, and they run twice: "
         "on SQLite and on a real Postgres database. A twelve-part evaluation script measures the results you will "
         "see next. Simulated testers click through four weeks each. Real users are not part of these numbers; the "
         "pilot with real people is prepared but not finished.")

# ---------- 13. results: accuracy and safety ----------
s = new_slide("Results", "Accurate targets, zero allergens served")
stat(s, 0.7, 1.75, 2.85, 2.4, cal[0], "mean calorie error", f"{cal[3]} of days within ±10%")
stat(s, 3.75, 1.75, 2.85, 2.4, prot[0], "mean protein error", f"{prot[3]} of days within ±10%", color=BLUE)
stat(s, 6.8, 1.75, 2.85, 2.4, allergen_items, "allergens served", f"in {items_served} food items for 20 users with "
     "1 to 3 allergies", color=ORANGE)
stat(s, 9.85, 1.75, 2.78, 2.4, f"{speed} s", "per weekly plan", "after the models are loaded")
cd = CategoryChartData()
cd.categories = ["Calories", "Protein", "Carbs", "Fat"]
cd.add_series("Days within ±10% of target", [pct(row(m)[3]) for m in ["Calories", "Protein", "Carbs", "Fat"]])
card(s, 0.7, 4.4, 11.93, 2.4)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.95), Inches(4.5), Inches(11.4), Inches(2.2), cd)
ch = gf.chart
style_chart(ch, [GREEN], legend=False)
ch.plots[0].gap_width = 60
ch.plots[0].has_data_labels = True
dl = ch.plots[0].data_labels
dl.number_format, dl.number_format_is_linked = '0.0"%"', False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.bold = Pt(12), True
ch.category_axis.reverse_order = True
ch.has_title = True
ch.chart_title.text_frame.text = "Days within ±10% of target (30 users × 7 days)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ch.chart_title.text_frame.paragraphs[0].runs[0].font.name = FONT
notes(s, f"Across 30 random users and 210 days, the mean calorie error is {cal[0]} and {cal[3]} of days are within ten "
         f"percent. For 20 users with allergies, {items_served} food items were served and {allergen_items} contained "
         f"a stated allergen. A week takes about {speed} seconds.")

# ---------- 14. results: learning ----------
s = new_slide("Results", "The plan learns: more meals eaten from week 2")
cd = CategoryChartData()
cd.categories = ["Week 1", "Week 2", "Week 3", "Week 4"]
cd.add_series("No feedback", fb["no feedback"])
cd.add_series("With feedback (NutriPlan)", fb["with feedback"])
card(s, 0.7, 1.75, 8.1, 5.05)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.95), Inches(1.95), Inches(7.6), Inches(4.7), cd)
ch = gf.chart
style_chart(ch, [GREY, GREEN])
ch.plots[0].gap_width = 70
ch.plots[0].overlap = -10
ch.plots[0].has_data_labels = True
dl = ch.plots[0].data_labels
dl.number_format, dl.number_format_is_linked = '0"%"', False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(12)
ch.value_axis.maximum_scale = 110
ch.value_axis.has_major_gridlines = False
ch.value_axis.visible = False
gain = round(sum(fb["with feedback"][1:]) / 3 - sum(fb["no feedback"][1:]) / 3)
stat(s, 9.0, 1.75, 3.63, 2.45, f"+{gain}", "points of meals eaten", "weeks 2 to 4, with feedback vs without")
card(s, 9.0, 4.4, 3.63, 2.4)
text(s, 9.3, 4.6, 3.1, 2.1, [[("Simulated users ", {"bold": True}), ("with a hidden dislike (beef and lamb, eggs, "
                              "or fish). Mean of 3 dislikes × 3 runs. Real people may behave differently.",
                              {"color": MUTED})]], size=13)
notes(s, "To test learning I used simulated users who secretly dislike one food family and skip it. Without feedback "
         f"they keep eating about {round(sum(fb['no feedback']) / 4)} percent of meals. With feedback the share jumps "
         f"in week 2 and stays near {round(sum(fb['with feedback'][1:]) / 3)} percent. These are simulated users, so "
         "this shows the loop works as designed, not how real people will respond.")

# ---------- 15. results: nutrients ----------
s = new_slide("Results", "Beyond macros: nutrients on target")
cd = CategoryChartData()
cd.categories = nut_names
cd.add_series("Macros only", [nut[n][0] for n in nut_names])
cd.add_series("Nutrient-aware (final)", [nut[n][1] for n in nut_names])
card(s, 0.7, 1.75, 8.1, 5.05)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.95), Inches(1.95), Inches(7.6), Inches(4.7), cd)
ch = gf.chart
style_chart(ch, [GREY, GREEN])
ch.plots[0].gap_width = 60
ch.plots[0].overlap = -10
ch.plots[0].has_data_labels = True
dl = ch.plots[0].data_labels
dl.number_format, dl.number_format_is_linked = '0"%"', False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(11)
ch.value_axis.maximum_scale = 112
ch.value_axis.has_major_gridlines = False
ch.value_axis.visible = False
stat(s, 9.0, 1.75, 3.63, 2.45, f"{nut['Calcium'][1]:.0f}%", "of days meet calcium",
     f"up from {nut['Calcium'][0]:.0f}% with macros only")
card(s, 9.0, 4.4, 3.63, 2.4)
text(s, 9.3, 4.6, 3.1, 2.1, [[("84 planned days, ", {"bold": True}), ("same users and seeds for both versions. "
                              "Sodium and saturated fat count as on target when under their limits.",
                              {"color": MUTED})]], size=13)
notes(s, "Hitting calories is not enough, so the planner also scores fiber, calcium, iron, potassium, sodium and "
         "saturated fat. Compared with a macros-only planner on the same users, every nutrient improves. Calcium was "
         f"the weakest; after tuning it is met on {nut['Calcium'][1]:.0f} percent of days, without raising the macro "
         "error much.")

# ---------- 16. limitations ----------
s = new_slide("Conclusion", "Limitations and further work")
card(s, 0.7, 1.75, 5.87, 5.05)
text(s, 1.0, 1.98, 5.3, 0.4, "Limitations", size=18, bold=True, color=ORANGE)
bullets(s, 1.0, 2.55, 5.3, 4.1, [
    "Learning results come from simulated users, not real people",
    "On 40 unseen sentences, 69% of allergy items were caught directly; the app asks about 7 of the other 10",
    "Parser test sentences were written while building it; real people's sentences are not collected yet",
    "Allergens are found from food names, so unnamed ingredients are missed",
    "Egyptian dishes are estimated from USDA ingredients, not lab-measured",
    "Free hosting: the first visit after a quiet spell takes about 30 to 45 seconds",
], size=14.5, gap=10)
card(s, 6.77, 1.75, 5.86, 5.05)
text(s, 7.07, 1.98, 5.3, 0.4, "Further work", size=18, bold=True, color=GREEN)
bullets(s, 7.07, 2.55, 5.3, 4.1, [
    "Run the one-week pilot with 5 to 10 real people (message and scripts ready)",
    "Collect held-out sentences from people who did not build the app",
    "Password reset by email once a mail service is added",
    "More Egyptian and Arab dishes, checked with a dietitian",
    "A dietitian review of plans before any real health use",
], size=14.5, gap=10)
notes(s, "I want to be honest about the limits. The learning numbers use simulated users. The parser test sentences "
         "were written while I built it. Allergens are found from names. And free hosting is slow on the first visit. "
         "The next steps are a real pilot, held-out sentences from other people, password reset, more local dishes, "
         "and a review by a dietitian.")

# ---------- 17. conclusion ----------
s = new_slide("Conclusion", "What NutriPlan AI shows", dark=True)
take = [(allergen_items, "Safe by design", f"allergens served in {items_served} items; allergies never rely on "
                                            "the model alone"),
        (cal[0], "Accurate", f"mean calorie error; {cal[3]} of days within ±10% of target"),
        (f"+{gain}", "Learns", "points of meals eaten after one week of feedback (simulated users)")]
for i, (v, h, b) in enumerate(take):
    x = 0.7 + i * 4.03
    card(s, x, 1.85, 3.83, 2.75, fill=GREEN_DARK, line=None)
    text(s, x + 0.3, 2.05, 3.3, 0.8, v, size=40, bold=True, color=WHITE)
    text(s, x + 0.3, 2.9, 3.3, 0.45, h, size=19, bold=True, color=WHITE)
    text(s, x + 0.3, 3.4, 3.3, 1.1, b, size=14.5, color=MINT)
text(s, 0.7, 4.85, 11.9, 0.6, "Live demo next: sign up, profile, the week, Eaten and Skipped, swap a food, "
     "nutrients, shopping list, PDF, finish the week.", size=17, color=WHITE)
text(s, 0.7, 5.75, 11.9, 0.9, [[("Thank you.  ", {"bold": True, "size": 28}),
                                ("grad-project-code.vercel.app  ·  github.com/mariofayez04/Grad-Project-Code",
                                 {"color": MINT, "size": 15})]], size=15, color=WHITE)
notes(s, "To conclude: the system is safe by design, accurate on targets, and it learns from behaviour. Thank you. "
         "Now I will show the live demo, and I am happy to take questions.")

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
