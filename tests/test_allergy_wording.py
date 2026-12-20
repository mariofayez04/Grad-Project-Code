"""Allergies written in ways the parser used to misread (final review, 20 December 2026)."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import db
from src.calculator import UserProfile, calculate_targets
from src.config import EMBEDDINGS, FOODS_CLEAN
from src.embeddings import FoodEmbeddings
from src.parser import apply_to_foods, parse_preferences
from src.planner import MealPlanner


@pytest.mark.parametrize("text, group", [
    ("I love shrimp, which I'm allergic to", "shellfish"), ("I love cheese (which I'm allergic to)", "milk"),
    ("I love shrimp which I can't eat", "shellfish"), ("I love fish but I'm allergic", "fish"),
    ("I love milk but I can't drink it", "milk"), ("I love milk but I can not drink", "milk"), ("I can't drink milk", "milk"),
    ("I'm not allergic to anything except eggs", "egg"), ("I have no allergies except milk", "milk"),
    ("I don't have allergies to anything apart from eggs", "egg"),
])
def test_allergy_is_blocked(text, group):
    prefs = parse_preferences(text)
    assert group in prefs.block_groups and not prefs.prefer_terms


@pytest.mark.parametrize("text", ["I love shrimp, which I'm not allergic to", "I love fish. I'm not allergic",
                                  "I love fish. I don't know what I'm allergic to", "I'm not allergic to anything"])
def test_no_allergy_blocks_nothing(text):
    prefs = parse_preferences(text)
    assert not prefs.block_terms and not prefs.block_groups


def test_only_the_food_that_is_meant_is_blocked():
    prefs = parse_preferences("Vegetarian here, love lentils, and no peanuts because I'm allergic.")
    assert prefs.block_groups == {"peanut"} and prefs.prefer_terms == {"lentil"}


def test_everything_except_names_what_the_person_eats():
    prefs = parse_preferences("I'm allergic to everything except rice and chicken")
    assert prefs.prefer_terms == {"rice", "chicken"} and not prefs.avoid_terms and prefs.unclear  # the app still asks
    assert parse_preferences("I eat everything except fish").avoid_terms == {"fish"}


@pytest.mark.parametrize("text", ["I'm allergic to mangoes", "I’m allergic to mangoes"])
def test_im_is_not_a_food(text):
    assert parse_preferences(text).block_terms == {"mango"}


def test_arabic_is_never_ignored_silently():
    prefs = parse_preferences("I love rice. عندي حساسية من البيض")
    assert prefs.unclear == ["عندي حساسية من البيض"] and prefs.prefer_terms == {"rice"}
    assert not parse_preferences("I love rice").unclear


@pytest.mark.skipif(not EMBEDDINGS.exists(), reason="run `python -m src.embeddings` first")
def test_plan_page_says_arabic_was_not_used(tmp_path, monkeypatch):
    monkeypatch.setenv("NUTRI_DB_PATH", str(tmp_path / "test.db"))
    db.init_db()
    profile = UserProfile("Sara", 28, "female", 60, 165, 2, "maintain", "عندي حساسية من البيض", 4, "", "never", "")
    foods = pd.read_csv(FOODS_CLEAN)
    targets, prefs = calculate_targets(profile), parse_preferences(profile.preferences_text)
    plan = MealPlanner(apply_to_foods(foods, prefs)[0], FoodEmbeddings(foods), None, None, 1, nutrition=targets).plan_week(targets)
    uid = db.create_user(profile, "sara@example.com", "green-plate-7")
    db.save_plan(uid, plan, targets, prefs, seed=1)
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=90)
    at.session_state.user_id, at.session_state.nav = uid, "Plan"
    at.run()
    assert not at.exception and any("only read English" in w.value and "البيض" in w.value for w in at.warning)
