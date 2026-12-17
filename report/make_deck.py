"""Builds the TM471 Part B presentation from the project's figures and data/evaluation/results.md.

usage (needs python-pptx, not in requirements.txt): python report/make_deck.py . "report/Presentation Mario Fayez Sobhy 23510186.pptx" 344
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
    """A picture centred on a white rounded card that fills the box, so card edges line up with the grid."""
    iw, ih = Image.open(path).size
    scale = min((w - 2 * pad) / iw, (h - 2 * pad) / ih)
    pw, ph = iw * scale, ih * scale
    card(slide, x, y, w, h)
    return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw),
                                    Inches(ph))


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
        text(slide, x + 0.3, y + 1.6, w - 0.6, h - 1.7, sub, size=13.5, color=MUTED)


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

# ---------- agenda ----------
s = new_slide("Agenda", "What this talk covers")
agenda = [("Introduction", "what NutriPlan AI is"), ("Problem", "why meal plans fail people"),
          ("Solution", "one app for all four problems"), ("Control zone", "how the parts work together"),
          ("Data used", "USDA foods and Egyptian dishes"), ("Models used", "the AI behind the plan"),
          ("Results", "accuracy, safety and learning"), ("Screens", "the finished app"),
          ("Challenges", "what was hard and how it was solved"), ("Conclusion", "limits, next steps, demo")]
for i, (h, b) in enumerate(agenda):
    col, r = divmod(i, 5)
    x, y = 0.7 + col * 6.07, 1.75 + r * 1.02
    card(s, x, y, 5.86, 0.86, radius=0.18)
    dot(s, x + 0.22, y + 0.17, 0.52, GREEN, f"{i + 1:02d}", WHITE, 14)
    text(s, x + 0.95, y + 0.1, 2.25, 0.66, h, size=18, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 3.2, y + 0.1, 2.5, 0.66, b, size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "This is the plan for the talk. I start with what the project is and the problem it solves, then the "
         "solution and how its parts work together, the data and the AI models, the results, the screens, the "
         "challenges I met, and the conclusion, followed by a live demo.")

# ---------- introduction ----------
s = new_slide("Introduction", "NutriPlan AI: a meal plan that fits the person")
card(s, 0.7, 1.75, 5.6, 5.05, fill=GREEN, line=None)
text(s, 1.05, 2.05, 4.9, 2.1, "A web app that turns a short profile and one free-text sentence into a "
     "7-day meal plan.", size=24, bold=True, color=WHITE)
text(s, 1.05, 3.55, 4.9, 1.4, "It meets the person's calorie and nutrient targets, never serves a stated "
     "allergen, and learns from the meals they eat or skip.", size=16, color=MINT)
text(s, 1.05, 5.9, 4.9, 0.6, [[("Live at  ", {}), ("grad-project-code.vercel.app", {"bold": True})]], size=14,
     color=MINT)
goals = ["Calculate daily targets", "Understand free-text preferences", "Build a 7-day plan that hits the targets",
         "Learn from eaten and skipped meals", "Deliver a usable, hosted web app", "Evaluate it honestly"]
text(s, 6.6, 1.75, 6.0, 0.4, "Objectives", size=17, bold=True)
for i, g in enumerate(goals):
    y = 2.3 + i * 0.75
    card(s, 6.6, y, 6.03, 0.62, radius=0.2)
    dot(s, 6.78, y + 0.12, 0.38, GREEN, str(i + 1), WHITE, 12)
    text(s, 7.35, y + 0.06, 4.1, 0.5, g, size=15, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 11.45, y + 0.06, 1.0, 0.5, "Done", size=14, bold=True, color=GREEN, anchor=MSO_ANCHOR.MIDDLE,
         align=PP_ALIGN.RIGHT)
notes(s, "NutriPlan AI is a web app. You give it a short profile and one sentence in your own words, and it builds "
         "a seven-day meal plan that meets your targets, never serves a food you are allergic to, and learns from "
         "what you actually eat. These were the six objectives from Part A, and all six were delivered.")

# ---------- 2. problem ----------
s = new_slide("Problem", "Why another meal planner?")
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
    text(s, x + 0.3, 3.65, 2.3, 1.5, body, size=14, color=MUTED)
card(s, 0.7, 5.2, 11.93, 1.3, fill=MINT, line=None, radius=0.12)
text(s, 1.0, 5.4, 11.4, 0.9, [[("Goal  ", {"bold": True, "color": GREEN}),
                                ("solve all four problems together, in one free web app that also works on a "
                                 "phone.", {})]], size=16, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "The problem has four parts. Free plans are fixed and do not read what the person likes or is allergic to. "
         "Meeting calorie and macro targets by hand is tedious. Egyptian dishes are missing from most apps. And plans "
         "do not learn. So the goal was one free web app that solves all four together.")

# ---------- solution ----------
s = new_slide("Solution", "One app that answers all four problems")
ans = [("1", "Reads the person", "free text: allergies, dislikes and likes; allergies are always double-checked"),
       ("2", "Does the arithmetic", "grams are solved so each day hits calories, protein, carbs and fat"),
       ("3", "Knows local food", "20 Egyptian dishes such as koshari, ful and molokhia"),
       ("4", "Learns each week", "eaten and skipped meals change next week's plan")]
for i, (n, h, b) in enumerate(ans):
    col, r = i % 2, i // 2
    x, y = 0.7 + col * 3.0, 1.75 + r * 2.6
    card(s, x, y, 2.8, 2.45)
    dot(s, x + 0.25, y + 0.25, 0.5, MINT, n, GREEN, 15)
    text(s, x + 0.25, y + 0.95, 2.35, 0.4, h, size=16, bold=True)
    text(s, x + 0.25, y + 1.4, 2.35, 1.0, b, size=14, color=MUTED)
framed(s, FIG / "fig_3_1_use_case.png", 6.7, 1.75, 5.93, 5.05)
notes(s, "The solution answers the four problems one by one, with the same numbers as the last slide. It reads what "
         "the person writes, it does the arithmetic so the targets are met, it includes Egyptian dishes, and it "
         "learns every week. The use case diagram shows what one user can do: sign up, enter a profile, get a plan, "
         "mark meals eaten or skipped, swap a food, ask for a new meal or day, download a PDF, log weight and "
         "finish the week.")

# ---------- 5. architecture ----------
s = new_slide("Control zone", "How the parts work together")
framed(s, FIG / "fig_4_1_architecture.png", 0.7, 1.75, 7.55, 5.05)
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

# ---------- 10. implementation ----------
s = new_slide("Control zone", "Technology, hosting and security")
cols = [("Built with", ["Python 3.13, Streamlit", "pandas, NumPy, SciPy", "Hugging Face transformers",
                        "sentence-transformers", "fpdf2 for the PDF"]),
        ("Runs on", ["Docker image on Vercel (Frankfurt)", "Supabase Postgres database", "Supabase Auth for passwords",
                     "SQLite on a PC, no internet needed", "GitHub keep-alive job twice a week"]),
        ("Kept safe by", ["Row level security on every table", "Sign-in cookie that expires in 7 days",
                          "Sign out ends every saved sign-in", "Longer locks after wrong passwords",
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
         "requirement: row level security blocks Supabase's public API, the sign-in cookie expires after 7 days and "
         "sign out ends it, and each lock after wrong passwords lasts longer than the last.")

# ---------- 6. data ----------
s = new_slide("Data used", "Data: USDA foods plus 20 Egyptian dishes")
stat(s, 0.7, 1.75, 2.85, 2.25, "3,184", "USDA SR Legacy foods", "cleaned from 7,793, public domain")
stat(s, 3.75, 1.75, 2.85, 2.25, "20", "Egyptian dishes", "home recipes built from USDA ingredients", color=ORANGE)
stat(s, 0.7, 4.2, 2.85, 2.6, "9", "allergen groups", "milk, egg, peanut, tree nut, shellfish, fish, soy, wheat, "
     "sesame; tagged from food names")
stat(s, 3.75, 4.2, 2.85, 2.6, "384", "numbers per food", "sentence embedding (all-MiniLM-L6-v2) used for similar "
     "foods and taste", color=BLUE)
framed(s, FIG / "fig_3_3_erd.png", 6.8, 1.75, 5.83, 5.05)
notes(s, "The food data is USDA SR Legacy, cleaned down to 3,184 foods that people actually eat, plus 20 Egyptian "
         "dishes I wrote as recipes of USDA ingredients, so their nutrients and allergens come from real data. Every "
         "food has allergen and diet tags and an embedding. On the right is the database design: users, plans, "
         "plan items, swaps, choices, weights and feedback.")

# ---------- models overview ----------
s = new_slide("Models used", "The AI behind the plan")
models = [("1", "FoodBaseBERT-NER", "Hugging Face  ·  BERT", "Finds food names in what the user writes, such as "
           "\"mushrooms\" or \"shrimp\".", GREEN),
          ("2", "all-MiniLM-L6-v2", "sentence-transformers", "Turns every food into 384 numbers, so similar foods "
           "sit close together.", BLUE),
          ("3", "Bounded least squares", "SciPy optimisation", "Chooses the grams of each food so the meal fits its "
           "share of the day's targets.", ORANGE),
          ("4", "Feedback update", "vector arithmetic", "Moves a taste vector toward eaten foods and away from "
           "skipped ones.", GREEN_DARK)]
for i, (n, name, kind, what, colr) in enumerate(models):
    x = 0.7 + i * 3.03
    card(s, x, 1.75, 2.83, 3.4)
    dot(s, x + 0.3, 2.05, 0.55, colr, n, WHITE, 16)
    text(s, x + 0.3, 2.85, 2.3, 0.75, name, size=17, bold=True)
    text(s, x + 0.3, 3.55, 2.3, 0.35, kind, size=13, bold=True, color=colr)
    text(s, x + 0.3, 3.95, 2.3, 1.15, what, size=14, color=MUTED)
card(s, 0.7, 5.4, 11.93, 1.4, fill=MINT, line=None, radius=0.12)
text(s, 1.0, 5.5, 11.4, 1.2, [[("Plus rules that always run  ", {"bold": True, "color": GREEN}),
                               ("an allergen dictionary and cue words (allergic, hate, love) sit beside the BERT "
                                "model. No model is trained on user data, so the system works from week one.", {})]],
     size=15.5, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Four pieces make up the AI. A BERT model trained to find food names reads the free text. A sentence "
         "embedding model turns every food into 384 numbers, so similar foods are close together. A bounded least "
         "squares solver picks the grams. And the feedback step moves a taste vector toward eaten foods. Beside the "
         "BERT model, fixed rules always check for allergens. Nothing is trained on user data. The next three slides "
         "show each part.")

# ---------- 7. parser ----------
s = new_slide("Model used  ·  1 of 3", "Understanding what the user writes")
framed(s, FIG / "fig_4_2_parser.png", 0.7, 1.75, 11.93, 3.2)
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
    text(s, x + 0.25, 6.08, 2.33, 0.5, read, size=13, bold=True, color=ink, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
notes(s, "The first AI part reads the free text. A BERT model trained to find food names, FoodBaseBERT-NER, finds the "
         "foods; rules read the cue words like allergic, hate and love. For safety, allergies never depend on the "
         "model alone: a fixed allergen dictionary always checks too. Spelling mistakes are fixed and shown to the "
         "user, and a sentence the system cannot understand is shown back as a question instead of being guessed.")

# ---------- 8. planner ----------
s = new_slide("Model used  ·  2 of 3", "Building the week")
framed(s, FIG / "fig_4_3_planner.png", 0.7, 1.75, 11.93, 2.85)
steps = [("Filter", "remove allergens, diet-mode foods and anything blocked"),
         ("Score", "taste similarity, liked and disliked foods, variety, nutrients"),
         ("Combine", "2 to 4 foods into a sensible meal (protein, carb, vegetable)"),
         ("Solve grams", "bounded least squares so each meal fits its share of the targets")]
for i, (h, b) in enumerate(steps):
    x = 0.7 + i * 3.03
    card(s, x, 4.85, 2.83, 1.95)
    dot(s, x + 0.25, 5.08, 0.45, GREEN, str(i + 1), WHITE, 13)
    text(s, x + 0.85, 5.1, 1.9, 0.42, h, size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.25, 5.7, 2.4, 1.0, b, size=14, color=MUTED)
notes(s, "The planner builds each meal in four steps. It filters out anything unsafe, scores the remaining foods, "
         "combines two to four foods into a meal that makes sense, and then solves the grams with bounded least "
         f"squares so the day lands on the targets. A full week takes about {speed} seconds.")

# ---------- 9. feedback ----------
s = new_slide("Model used  ·  3 of 3", "Learning from eaten and skipped meals")
framed(s, FIG / "fig_4_4_feedback.png", 0.7, 1.75, 6.4, 2.9)
framed(s, FIG / "fig_4_8_meals.png", 7.3, 1.75, 5.33, 5.05)
card(s, 0.7, 4.85, 6.4, 1.95)
bullets(s, 1.0, 5.07, 5.85, 1.6, [
    ("Eaten", "moves the user's taste vector toward that food"),
    ("Skipped", "moves it away and adds a penalty for that food and its family"),
    ("Not marked", "left out, or counted as skipped if the user chooses"),
], size=14.5, gap=8)
notes(s, "The third AI part is the feedback loop. Every meal card has Eaten and Skipped. When the user finishes the "
         "week, eaten foods pull a taste vector toward them and skipped foods push it away, using the same "
         "embeddings, so similar foods are affected too. There is no model training: it is vector arithmetic on "
         "pre-trained embeddings, which works from the first week.")

# ---------- 12. testing ----------
s = new_slide("Results", "How it was tested")
stat(s, 0.7, 1.75, 2.85, 2.3, TESTS, "automated tests", "pytest, run on SQLite and on Postgres")
stat(s, 3.75, 1.75, 2.85, 2.3, "12", "evaluation parts", "one script: accuracy, safety, learning, speed",
     color=BLUE)
stat(s, 0.7, 4.25, 2.85, 2.55, "24", "simulated testers", "4 weeks each, clicking every feature", color=ORANGE)
stat(s, 3.75, 4.25, 2.85, 2.55, "32", "hand-labelled sentences", "plus 141 new wordings in 3 sets")
card(s, 6.85, 1.75, 5.78, 5.05)
text(s, 7.15, 1.98, 5.2, 0.4, "What the tests cover", size=17, bold=True)
bullets(s, 7.15, 2.5, 5.2, 4.2, [
    ("Unit", "calculator, parser, planner, feedback, shopping, nutrients, PDF"),
    ("App", "every page through Streamlit's AppTest: sign up, plan, swap, eaten and skipped, finish week"),
    ("Database", "the same tests on a throwaway Postgres in Docker"),
    ("Security", "expired and tampered sign-ins, sign out, longer locks"),
    ("Manual", "every page at laptop and phone widths, light and dark"),
], size=15, gap=12)
notes(s, f"Testing was at three levels. {TESTS} automated tests cover every module and every page, and they run twice: "
         "on SQLite and on a real Postgres database. A twelve-part evaluation script measures the results you will "
         "see next. Simulated testers click through four weeks each. Real users are not part of these numbers; the "
         "pilot with real people is prepared but not finished.")

# ---------- 13. results: accuracy and safety ----------
s = new_slide("Results", "Accurate targets, zero allergens served")
stat(s, 0.7, 1.75, 2.84, 2.4, cal[0], "off the calorie target", f"average per day; {cal[3]} of days within ±10%")
stat(s, 3.73, 1.75, 2.84, 2.4, prot[0], "off the protein target", f"average per day; {prot[3]} of days within ±10%",
     color=BLUE)
stat(s, 6.76, 1.75, 2.84, 2.4, allergen_items, "allergens served", f"in {items_served} food items for 20 users with "
     "1 to 3 allergies", color=ORANGE)
stat(s, 9.79, 1.75, 2.84, 2.4, f"{speed} s", "per weekly plan", "after the models are loaded")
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
notes(s, f"Across 30 random users and 210 days, a day is on average only {cal[0]} away from its calorie target, and {cal[3]} of days are within ten "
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
                              {"color": MUTED})]], size=14)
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
                              {"color": MUTED})]], size=14)
notes(s, "Hitting calories is not enough, so the planner also scores fiber, calcium, iron, potassium, sodium and "
         "saturated fat. Compared with a macros-only planner on the same users, every nutrient improves. Calcium was "
         f"the weakest; after tuning it is met on {nut['Calcium'][1]:.0f} percent of days, without raising the macro "
         "error much.")

# ---------- 11. the app ----------
s = new_slide("Screens", "The plan and the nutrients")
framed(s, FIG / "fig_4_7_plan.png", 0.7, 1.75, 5.865, 5.05)
framed(s, FIG / "fig_4_11_nutrients.png", 6.765, 1.75, 5.865, 5.05)
notes(s, "This is the finished app. The Plan page shows the targets and what the app understood. The Nutrients page "
         "compares fiber, sodium, calcium and others with daily references. The next slide shows the Shopping and "
         "Progress pages, and I will show all of them live in the demo.")

# ---------- screens 2 ----------
s = new_slide("Screens", "Shopping list and progress")
framed(s, FIG / "fig_4_12_shopping.png", 0.7, 1.75, 5.865, 5.05)
framed(s, FIG / "fig_4_13_progress.png", 6.765, 1.75, 5.865, 5.05)
notes(s, "The Shopping page adds up the week's foods into one list with amounts, which the user can tick off; the ticks are saved with the week. The "
         "Progress page logs weight, shows the trend, and is where the user finishes the week so the next plan "
         "learns from it.")

# ---------- challenges ----------
s = new_slide("Challenges", "What was hard, and how it was solved")
chal = [("Allergies must never slip through", "The BERT model can miss a food, so a fixed allergen dictionary "
         "always checks too, and unclear sentences are asked back."),
        ("Real foods, exact targets", "Bounded least squares, with portion limits for each food, fits every meal "
         "to its share of the day."),
        ("Calcium was often too low", f"Nutrient-aware scoring raised the days that meet calcium from "
         f"{nut['Calcium'][0]:.0f}% to {nut['Calcium'][1]:.0f}%."),
        ("Egyptian dishes are not in USDA", "20 home recipes written from USDA ingredients, so nutrients and "
         "allergens come from real data."),
        ("Spelling mistakes and odd wording", "A spelling fixer that shows its correction; a sentence it cannot "
         "read is shown back as a question."),
        ("Free hosting goes to sleep", "A GitHub job keeps Supabase awake twice a week; the first visit after a "
         "quiet spell still takes 30 to 45 seconds.")]
for i, (h, b) in enumerate(chal):
    col, r = i % 3, i // 3
    x, y = 0.7 + col * 4.03, 1.75 + r * 2.6
    card(s, x, y, 3.83, 2.4)
    text(s, x + 0.3, y + 0.22, 3.2, 0.3, "CHALLENGE", size=11, bold=True, color=ORANGE)
    text(s, x + 0.3, y + 0.5, 3.25, 0.7, h, size=16, bold=True)
    text(s, x + 0.3, y + 1.0, 3.25, 1.3, [[("Solved  ", {"bold": True, "color": GREEN}), (b, {})]], size=14.5,
         color=MUTED)
notes(s, "These were the main challenges. Safety came first: the model alone could miss an allergen, so a fixed "
         "dictionary always checks too. Hitting exact targets with real foods needed an optimiser. Calcium was the "
         "weakest nutrient until the planner scored nutrients too. Egyptian dishes had to be written as recipes. "
         "Spelling mistakes are fixed and shown. And free hosting sleeps, so a keep-alive job runs twice a week.")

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
        (f"{cal[0]} off", "Accurate", f"average daily gap from the calorie target; {cal[3]} of days within ±10%"),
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
