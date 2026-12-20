"""Bugs found in the review of 20 December 2026, each reproduced the way it was found."""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import db
from src.auth import AuthError
from src.calculator import UserProfile, calculate_targets
from src.config import EMBEDDINGS, FOODS_CLEAN
from src.embeddings import FoodEmbeddings
from src.parser import apply_to_foods, parse_preferences
from src.planner import MealPlanner

pytestmark = pytest.mark.skipif(not EMBEDDINGS.exists(), reason="run `python -m src.embeddings` first")
APP = str(Path(__file__).resolve().parent.parent / "app.py")
PASSWORD = "green-plate-7"


@pytest.fixture(scope="module")
def foods():
    return pd.read_csv(FOODS_CLEAN)


@pytest.fixture(scope="module")
def emb(foods):
    return FoodEmbeddings(foods)


def person(**changes):
    values = dict(name="Sara", age=28, sex="female", weight_kg=60, height_cm=165, activity_level=2, goal="maintain",
                  preferences_text="", meals_per_day=4, health_modes="", egyptian_dishes="never", allergies="")
    return UserProfile(**(values | changes))


def make_plan(profile, foods, emb, seed=1, kept=None):
    targets, prefs = calculate_targets(profile), parse_preferences(profile.preferences_text, allergies=profile.allergies)
    allowed, _ = apply_to_foods(foods, prefs)
    return MealPlanner(allowed, emb, None, None, seed, nutrition=targets).plan_week(targets, kept), targets, prefs


@pytest.fixture()
def account(tmp_path, monkeypatch, foods, emb):
    """(user id, plan id, profile) of a person with a first week."""
    monkeypatch.setenv("NUTRI_DB_PATH", str(tmp_path / "test.db"))
    db.init_db()
    profile = person()
    uid = db.create_user(profile, "sara@example.com", PASSWORD)
    return uid, db.save_plan(uid, *make_plan(profile, foods, emb), seed=1), profile


def open_tab(uid, page="Plan"):
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state.user_id, at.session_state.nav = uid, page
    at.run()
    assert not at.exception
    return at


def press(at, label):
    next(b for b in at.button if b.label.startswith(label)).click().run()
    assert not at.exception


# --- 3: a comparison or swap left open in another tab -------------------------------------------------------------
def test_old_tab_cannot_bring_back_a_new_allergy(account, foods):
    uid, pid, _ = account
    blocked = set(apply_to_foods(foods, parse_preferences("", allergies="milk|egg|wheat|gluten"))[1]["fdc_id"])
    old = open_tab(uid)
    old.button(key=f"newmeal_{pid}_0_breakfast").click().run()  # breakfast is milk, egg or bread
    assert {i.fdc_id for i in old.session_state.proposal["new"]["breakfast"]} & blocked

    profile_tab = open_tab(uid, "Profile")
    for group in ("milk", "egg", "wheat", "gluten"):
        profile_tab.checkbox(key=f"pfallergy_{group}").check()
    profile_tab.checkbox(key="pfallergy_none").uncheck()
    press(profile_tab, "Generate")
    before = db.plan_items(pid)
    press(old, "Use the new one")
    assert db.plan_items(pid).equals(before) and not set(before["fdc_id"]) & blocked
    assert db.user_choices(uid, finished_only=False).empty


def test_plan_unchanged(account, foods, emb):
    uid, pid, profile = account
    assert db.plan_unchanged(pid, 1) and not db.plan_unchanged(pid, 2) and not db.plan_unchanged(999, 1)
    db.mark_plan_finished(pid)
    assert not db.plan_unchanged(pid, 1)


# --- 4: "I'm allergic to it" ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, group", [
    ("I love fish but I'm allergic to it", "fish"), ("I love fish and I'm allergic to it", "fish"),
    ("I like eggs. I can't eat them", "egg"), ("Shrimp is tasty but I am intolerant to it", "shellfish"),
])
def test_it_means_the_food_before(text, group):
    prefs = parse_preferences(text)
    assert group in prefs.block_groups and not prefs.prefer_terms and "it" not in prefs.block_terms


@pytest.mark.parametrize("text", ["I love fish and I'm not allergic to it", "I love fish, I eat it every day",
                                  "I hate onions but I can eat them"])
def test_it_without_a_ban_blocks_nothing(text):
    assert not parse_preferences(text).block_terms


def test_a_ban_on_one_food_leaves_the_others():
    prefs = parse_preferences("I love fish. I like eggs but I'm allergic to them")
    assert "egg" in prefs.block_groups and "fish" not in prefs.block_groups and prefs.prefer_terms == {"fish"}


# --- 5: no empty meals ---------------------------------------------------------------------------------------------
def test_no_meal_is_left_empty(foods, emb):
    """Low salt without Egyptian dishes: the best proteins were all tofu and the best sides all beans, every pair was
    turned down, and the day came out at 347 kcal. (Seeds 2 to 4 each had such a day or sit next to one.)"""
    for profile in (person(age=30, activity_level=1, goal="lose", meals_per_day=3, health_modes="diabetes|low_sodium"),
                    person(age=60, sex="male", weight_kg=120, height_cm=180, activity_level=3, goal="gain", meals_per_day=3,
                           health_modes="low_sodium")):
        for seed in (2, 3, 4):
            plan = make_plan(profile, foods, emb, seed)[0]
            assert all(meal.items for day in plan.days for meal in day.meals), seed


# --- 6: a very high target with 3 meals ------------------------------------------------------------------------------
def test_big_eater_is_offered_more_meals(account, foods, emb):
    uid, pid, _ = account
    assert not [b for b in open_tab(uid).button if b.label.startswith("Switch to 5")]  # not for everybody
    big = person(age=30, sex="male", weight_kg=90, height_cm=180, activity_level=3, goal="gain", meals_per_day=3)
    db.update_user(uid, big)
    plan, targets, prefs = make_plan(big, foods, emb)
    db.replace_plan(pid, plan, targets, prefs, seed=2)
    at = open_tab(uid)
    press(at, "Switch to 5")
    items, saved = db.plan_items(pid), db.latest_plan(uid)
    assert db.get_user(uid)["meals_per_day"] == 5 and saved["targets"]["meals_per_day"] == 5
    assert (items.groupby("day_index")["slot"].nunique() == 5).all()
    share = items.groupby("day_index")["calories"].sum() / targets.calories  # a random week: one day may be a bit lower
    assert share.mean() > 0.94 and share.min() > 0.85  # with 3 meals: 0.91 and 0.80
    assert not [b for b in at.button if b.label.startswith("Switch to 5")]


# --- 7: a weight typed after midnight, with the server still on yesterday ----------------------------------------------
def test_new_profile_weight_counts_after_midnight(account):
    uid, _, _ = account
    db.log_weight(uid, 61, date.today() + timedelta(days=1))  # the visitor's date is ahead of the server's
    at = open_tab(uid, "Profile")
    next(n for n in at.number_input if n.label.startswith("Weight")).set_value(55.0)
    press(at, "Generate")
    assert db.get_user(uid)["weight_kg"] == 55 and db.weight_history(uid)["weight_kg"].iloc[-1] == 55


# --- improvements --------------------------------------------------------------------------------------------------------
def test_fewer_meals_fit_around_eaten_snacks(account):
    """From 4 to 3 meals with every snack eaten: the snack stays and the other meals make room for it."""
    uid, pid, _ = account
    for d in range(7):
        db.set_meal_eaten(pid, d, "snack", True)
    at = open_tab(uid, "Profile")
    at.radio(key="pf_meals").set_value(3)
    press(at, "Generate")
    items, target = db.plan_items(pid), db.latest_plan(uid)["targets"]["calories"]
    assert (items[items["slot"] == "snack"]["eaten"] == 1).all() and items["slot"].nunique() == 4
    assert (abs(items.groupby("day_index")["calories"].sum() - target) < 0.06 * target).all()


def test_change_password(account):
    uid, _, _ = account
    token = db.session_token(uid)
    assert db.change_password(uid, "not-my-password", "new-plate-88") == "wrong"
    assert db.verify_login("sara@example.com", PASSWORD) == ("ok", uid)
    for bad in ("short", PASSWORD):
        with pytest.raises(AuthError):
            db.change_password(uid, PASSWORD, bad)
    at = open_tab(uid, "Profile")
    for key, value in (("cp_current", PASSWORD), ("cp_new", "new-plate-88"), ("cp_again", "new-plate-88")):
        at.text_input(key=key).input(value)
    press(at, "Change password")
    assert any("password is changed" in s.value for s in at.success)
    assert db.verify_login("sara@example.com", PASSWORD)[0] == "wrong"
    assert db.verify_login("sara@example.com", "new-plate-88") == ("ok", uid)
    assert not db.check_token(uid, token) and at.session_state.user_id == uid  # other devices out, this one stays


def test_wrong_current_passwords_lock_the_account(account):
    uid, _, _ = account
    for _ in range(db.MAX_FAILED_LOGINS - 1):
        assert db.change_password(uid, "wrong-password", "new-plate-88") == "wrong"
    assert db.change_password(uid, "wrong-password", "new-plate-88") == "locked"
    assert db.change_password(uid, PASSWORD, "new-plate-88") == "locked"
