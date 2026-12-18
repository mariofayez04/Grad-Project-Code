"""Phase 6 tests: SQLite storage and a headless run of the Streamlit app.

Run:  python -m pytest tests -q
"""
import numpy as np
import pandas as pd
import pytest

from src import db
from src.calculator import UserProfile
from src.config import EMBEDDINGS, FOODS_CLEAN

pytestmark = pytest.mark.skipif(not EMBEDDINGS.exists(), reason="run `python -m src.embeddings` first")


@pytest.fixture()
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("NUTRI_DB_PATH", str(tmp_path / "test.db"))
    db.init_db()
    return tmp_path / "test.db"


PASSWORD = "green-plate-7"


def sign_up(at, name, password=PASSWORD):
    """Fill the 'New user' form of the app (name, email, password, repeat) without submitting it."""
    at.radio[0].set_value("New user").run()
    at.checkbox(key="pf_consent").check()
    at.checkbox(key="pfallergy_none").check()
    at.text_input[0].input(name)
    at.text_input[1].input(f"{name.lower()}@example.com")
    at.text_input[2].input(password)
    at.text_input[3].input(password)


def new_user(profile, email=None, password=PASSWORD):
    return db.create_user(profile, email or f"{profile.name.lower()}@example.com", password)


def legacy_user(profile, pin="4821"):
    """A profile from before email sign-in: name + PIN only."""
    uid = db.save_user(profile)
    salt = "ab" * 16
    with db.connect() as con:
        con.execute("UPDATE users SET pin_hash = ?, pin_salt = ?, consented_at = 'x', allergies = '' WHERE id = ?",
                    (db._hash_secret(pin, salt), salt, uid))
    return uid


@pytest.fixture(scope="module")
def week():
    from src.embeddings import FoodEmbeddings
    from src.planner import generate_week_plan
    foods = pd.read_csv(FOODS_CLEAN)
    user = UserProfile("Sara", 28, "female", 60, 165, 2, "lose", "I hate fish")
    plan, targets, prefs = generate_week_plan(user, foods=foods, embeddings=FoodEmbeddings(foods), seed=1)
    return user, plan, targets, prefs


def test_save_and_update_user(temp_db, week):
    user = week[0]
    uid = db.save_user(user)
    assert db.get_user(uid)["weight_kg"] == 60
    user.weight_kg = 58
    assert db.save_user(user) == uid  # same name -> update, not a new row
    assert db.get_user(uid)["weight_kg"] == 58
    assert [u["name"] for u in db.list_users()] == ["Sara"]


def test_plan_roundtrip(temp_db, week):
    user, plan, targets, prefs = week
    uid = db.save_user(user)
    taste = np.random.default_rng(0).random(384).astype(np.float32)
    pid = db.save_plan(uid, plan, targets, prefs, seed=1, taste_vector=taste)
    saved = db.latest_plan(uid)
    assert saved["id"] == pid and saved["week_number"] == 1
    assert saved["targets"]["calories"] == targets.calories
    assert saved["prefs"]["avoid"] == ["fish"]
    assert np.allclose(saved["taste_vector"], taste)
    items = db.plan_items(pid)
    assert len(items) == len(plan.to_dataframe())
    assert items["eaten"].isna().all()
    # second plan gets week 2
    db.save_plan(uid, plan, targets, prefs)
    assert db.latest_plan(uid)["week_number"] == 2


def test_replace_plan_keeps_the_week(temp_db, week):
    """Rebuilding this week: same plan and week number, new foods with no answers, swaps and choices kept."""
    from src.planner import MealItem
    user, plan, targets, prefs = week
    uid = db.save_user(user)
    pid = db.save_plan(uid, plan, targets, prefs, seed=1)
    db.set_meal_eaten(pid, 0, "lunch", True)
    old = db.plan_items(pid).iloc[0]
    db.replace_item(int(old["id"]), MealItem(123, "Something else", 100, 100, 10, 10, 2))
    db.record_choice(pid, 1, "dinner", "new", [(1, "a")], [(2, "b")])
    targets.calories += 100
    db.replace_plan(pid, plan, targets, prefs, seed=2)
    saved = db.latest_plan(uid)
    assert saved["id"] == pid and saved["week_number"] == 1 and len(db.list_plans(uid)) == 1
    assert saved["seed"] == 2 and saved["targets"]["calories"] == targets.calories
    items = db.plan_items(pid)
    lunch = items[(items["day_index"] == 0) & (items["slot"] == "lunch")]
    assert (lunch["eaten"] == 1).all()                     # the answered meal stays
    assert items.drop(lunch.index)["eaten"].isna().all()   # every other meal is new, with no answer
    assert len(db.user_swaps(uid, finished_only=False)) == 1 and len(db.user_choices(uid, finished_only=False)) == 1


def test_rebuild_keeps_eaten_and_skipped_meals(temp_db, week):
    """A rebuild in the middle of the week keeps what the person already answered (Progress counts it) and puts new
    foods only in the meals with no answer."""
    from src.embeddings import FoodEmbeddings
    from src.planner import generate_week_plan
    user, plan, targets, prefs = week
    uid = db.save_user(user)
    pid = db.save_plan(uid, plan, targets, prefs, seed=1)
    db.set_meal_eaten(pid, 0, "breakfast", True)
    db.set_meal_eaten(pid, 1, "dinner", False)
    before = db.plan_items(pid)
    kept = before[((before["day_index"] == 0) & (before["slot"] == "breakfast"))
                  | ((before["day_index"] == 1) & (before["slot"] == "dinner"))]
    foods = pd.read_csv(FOODS_CLEAN)
    plan2 = generate_week_plan(user, foods=foods, embeddings=FoodEmbeddings(foods), seed=99)[0]
    db.replace_plan(pid, plan2, targets, prefs, seed=99)
    after = db.plan_items(pid)
    answered = after[after["eaten"].notna()]
    assert sorted(answered["fdc_id"]) == sorted(kept["fdc_id"])
    assert len(answered) == len(kept)
    assert answered.groupby(["day_index", "slot"])["eaten"].first().to_dict() == {(0, "breakfast"): 1, (1, "dinner"): 0}
    new = plan2.to_dataframe()
    new = new[~(((new["day_index"] == 0) & (new["slot"] == "breakfast")) | ((new["day_index"] == 1) & (new["slot"] == "dinner")))]
    assert len(after) == len(kept) + len(new)


def test_rebuild_replaces_an_answered_meal_with_a_blocked_food(temp_db, week):
    """After a new allergy, an answered meal that holds the blocked food is rebuilt anyway."""
    user, plan, targets, prefs = week
    uid = db.save_user(user)
    pid = db.save_plan(uid, plan, targets, prefs, seed=1)
    db.set_meal_eaten(pid, 0, "breakfast", True)
    db.set_meal_eaten(pid, 0, "lunch", True)
    items = db.plan_items(pid)
    bad = int(items[(items["day_index"] == 0) & (items["slot"] == "breakfast")]["fdc_id"].iloc[0])
    db.replace_plan(pid, plan, targets, prefs, blocked_ids=[bad])
    after = db.plan_items(pid)
    breakfast = after[(after["day_index"] == 0) & (after["slot"] == "breakfast")]
    assert breakfast["eaten"].isna().all()                 # rebuilt: no answer
    assert (after[(after["day_index"] == 0) & (after["slot"] == "lunch")]["eaten"] == 1).all()


def test_swap_of_a_food_that_is_gone_changes_nothing(temp_db, week):
    """A page from before a rebuild (another tab) may swap a food that is no longer in the plan: no crash, no change."""
    from src.planner import MealItem
    user, plan, targets, prefs = week
    uid = db.save_user(user)
    pid = db.save_plan(uid, plan, targets, prefs)
    before = db.plan_items(pid)
    assert db.replace_item(10**9, MealItem(123, "Test food", 150.0, 200.0, 20.0, 10.0, 5.0)) is False
    assert db.plan_items(pid).equals(before) and db.user_swaps(uid, finished_only=False).empty


def test_app_profile_rebuilds_this_week_until_it_is_finished(temp_db, week):
    """Generate on the Profile page rebuilds the unfinished week (same number, answered meals kept); after Finish
    week it plans week 2."""
    from streamlit.testing.v1 import AppTest
    user, plan, targets, prefs = week
    uid = new_user(user)
    pid = db.save_plan(uid, plan, targets, prefs)
    at = AppTest.from_file("../app.py", default_timeout=180)
    at.query_params.update(user=str(uid), t=db.session_token(uid))
    at.run()
    at.checkbox(key=f"eat_{pid}_0_breakfast").check().run()
    at.session_state["goto"] = "Profile"
    at.run()
    button(at, "Generate my weekly plan").click().run()
    assert not at.exception
    assert [p["week_number"] for p in db.list_plans(uid)] == [1] and db.latest_plan(uid)["id"] == pid
    assert at.checkbox(key=f"eat_{pid}_0_breakfast").value         # the eaten meal stays eaten
    assert not at.checkbox(key=f"eat_{pid}_0_lunch").value         # the other meals are new, with no answers yet
    db.mark_plan_finished(pid)
    at.session_state["goto"] = "Profile"
    at.run()
    button(at, "Generate my weekly plan").click().run()
    assert [p["week_number"] for p in db.list_plans(uid)] == [1, 2]


def test_meal_checkbox(temp_db, week):
    user, plan, targets, prefs = week
    pid = db.save_plan(db.save_user(user), plan, targets, prefs)
    db.set_meal_eaten(pid, 0, "lunch", True)
    db.set_meal_eaten(pid, 1, "dinner", False)
    items = db.plan_items(pid)
    lunch = items[(items.day_index == 0) & (items.slot == "lunch")]
    dinner = items[(items.day_index == 1) & (items.slot == "dinner")]
    assert (lunch["eaten"] == 1).all() and (dinner["eaten"] == 0).all()
    assert items.loc[~items.index.isin(lunch.index.union(dinner.index)), "eaten"].isna().all()


def test_app_generates_plan(temp_db):
    """Run the real app headless: fill the form, submit, and check the plan appears."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not at.exception
    sign_up(at, "Omar")
    at.text_area[0].input("I'm allergic to peanuts and I love lentils")
    at.button[0].click().run()
    assert not at.exception
    assert any("Week 1 meal plan" in s.value for s in at.subheader)
    assert sum(c.label == "Eaten" for c in at.checkbox) == 28
    assert any("PDF" in e.proto.label for e in at.get("download_button"))
    at.session_state["goto"] = "Shopping"                            # open another page from the top menu
    at.run()
    assert not at.exception
    assert any("Shopping list" in m.value for m in at.markdown)
    plan = db.latest_plan(db.list_users()[0]["id"])
    assert "peanut" in plan["prefs"]["block_allergen_groups"]


def test_replace_item_keeps_eaten(temp_db, week):
    from src.planner import MealItem
    user, plan, targets, prefs = week
    pid = db.save_plan(db.save_user(user), plan, targets, prefs)
    db.set_meal_eaten(pid, 0, "lunch", True)
    item_id = int(db.plan_items(pid).query("day_index == 0 and slot == 'lunch'")["id"].iloc[0])
    db.replace_item(item_id, MealItem(123, "Test food", 150.0, 200.0, 20.0, 10.0, 5.0))
    row = db.plan_items(pid).set_index("id").loc[item_id]
    assert (row["fdc_id"], row["name"], row["grams"], row["eaten"]) == (123, "Test food", 150.0, 1)


def test_replace_item_records_swap(temp_db, week):
    from src.planner import MealItem
    user, plan, targets, prefs = week
    uid = db.save_user(user)
    pid = db.save_plan(uid, plan, targets, prefs)
    old = db.plan_items(pid).iloc[0]
    db.replace_item(int(old["id"]), MealItem(123, "Test food", 150.0, 200.0, 20.0, 10.0, 5.0))
    assert db.user_swaps(uid).empty                       # week not finished yet
    swaps = db.user_swaps(uid, finished_only=False)
    assert swaps[["old_fdc_id", "old_name", "new_fdc_id", "week_number"]].values.tolist() == [[old["fdc_id"], old["name"], 123, 1]]
    db.mark_plan_finished(pid)
    assert len(db.user_swaps(uid)) == 1


# --- private accounts (email + password) ------------------------------------------------------------------
def test_create_user_and_sign_in(temp_db, week):
    user = week[0]
    uid = new_user(user, "Sara@Example.com")
    assert db.get_user(uid)["email"] == "sara@example.com"          # stored in lower case
    assert db.verify_login("sara@example.com", PASSWORD) == ("ok", uid)
    assert db.verify_login(" SARA@example.COM ", PASSWORD) == ("ok", uid)  # emails are not case-sensitive
    assert db.verify_login("sara@example.com", "wrong-password") == ("wrong", None)
    assert db.verify_login("nobody@example.com", PASSWORD) == ("wrong", None)  # unknown email looks like a wrong password
    assert db.verify_login("Sara", PASSWORD) == ("wrong", None)     # the name alone opens nothing
    with pytest.raises(ValueError, match="already exists"):
        new_user(user, "sara@example.com")                         # can't take someone else's account
    for email, password in (("not-an-email", PASSWORD), ("a@b.co", "short")):
        with pytest.raises(ValueError):
            db.create_user(user, email, password)
    hidden = db.get_user(uid)
    assert not {"password_hash", "password_salt", "pin_hash", "auth_id"} & set(hidden)


def test_two_people_may_share_a_name(temp_db):
    a = new_user(UserProfile("Sara", 30, "female", 60, 165, 2, "maintain", ""), "sara1@example.com")
    b = new_user(UserProfile("sara", 31, "female", 61, 166, 2, "maintain", ""), "sara2@example.com")
    assert a != b and db.verify_login("sara2@example.com", PASSWORD) == ("ok", b)


def test_lockout_after_wrong_passwords(temp_db, week):
    user = week[0]
    new_user(user)
    statuses = [db.verify_login("sara@example.com", "wrong-password")[0] for _ in range(db.MAX_FAILED_LOGINS)]
    assert statuses == ["wrong"] * (db.MAX_FAILED_LOGINS - 1) + ["locked"]
    assert db.verify_login("sara@example.com", PASSWORD) == ("locked", None)  # even the right password waits
    assert db.minutes_locked("sara@example.com") == db.LOCK_MINUTES


def test_each_lock_is_longer_than_the_last(temp_db, week):
    """The wrong-password count is kept when the account locks: after the lock ends, 5 more wrong tries lock it
    for twice as long, instead of starting again at 5 minutes (which allowed 1,440 guesses a day)."""
    new_user(week[0])
    email = "sara@example.com"

    def unlock():  # the lock runs out
        with db.connect() as con:
            con.execute("UPDATE users SET locked_until = '2000-01-01T00:00:00' WHERE email = ?", (email,))

    for minutes in (db.LOCK_MINUTES, 2 * db.LOCK_MINUTES, 4 * db.LOCK_MINUTES):
        statuses = [db.verify_login(email, "wrong-password")[0] for _ in range(db.MAX_FAILED_LOGINS)]
        assert statuses == ["wrong"] * (db.MAX_FAILED_LOGINS - 1) + ["locked"]
        assert minutes - 1 <= db.minutes_locked(email) <= minutes
        unlock()
    assert db.verify_login(email, PASSWORD)[0] == "ok"              # the right password starts the count again
    assert [db.verify_login(email, "wrong-password")[0] for _ in range(db.MAX_FAILED_LOGINS)][-1] == "locked"
    assert db.minutes_locked(email) == db.LOCK_MINUTES
    assert db.lock_minutes(40 * db.MAX_FAILED_LOGINS) == db.MAX_LOCK_MINUTES  # never more than a day
    assert db.minutes_locked("nobody@example.com") == 0


def test_old_profile_signs_in_with_name_and_pin_then_adds_an_email(temp_db, week):
    uid = legacy_user(week[0], "4821")
    assert db.verify_login(week[0].name, "0000") == ("wrong", None)
    assert db.verify_login(week[0].name.upper(), "4821") == ("needs_email", uid)
    token = db.session_token(uid)
    assert token and db.check_token(uid, token)
    db.set_credentials(uid, "sara@example.com", PASSWORD)
    assert db.verify_login("sara@example.com", PASSWORD) == ("ok", uid)
    assert db.verify_login(week[0].name, "4821") == ("wrong", None)  # the PIN is gone
    assert not db.check_token(uid, token)                           # new sign-in details end old links


def test_profile_from_before_pins(temp_db, week):
    uid = db.save_user(week[0])                                     # made before PINs existed
    assert db.session_token(uid) is None and not db.check_token(uid, "x")
    # No PIN and no email: the name alone opens nothing, whatever is typed as the password (no takeover by name)
    for guess in ("", "anything", "1234"):
        assert db.verify_login(week[0].name, guess) == ("wrong", None)


def test_session_token(temp_db, week):
    uid = new_user(week[0])
    token = db.session_token(uid)
    assert db.check_token(uid, token) and not db.check_token(uid, "0" * 32) and not db.check_token(uid, "")
    expires, _, signature = token.partition(".")
    assert not db.check_token(uid, f"{int(expires) + 999}.{signature}")  # a later expiry can't be written in
    assert not db.check_token(uid, token, now=int(expires) + 1)    # links expire after SESSION_DAYS
    with db.connect() as con:                                       # a new password ends old sign-in links
        con.execute("UPDATE users SET password_hash = 'other' WHERE id = ?", (uid,))
    assert not db.check_token(uid, token)


def test_signing_out_ends_old_links(temp_db, week):
    uid = new_user(week[0])
    token = db.session_token(uid)
    db.end_sessions(uid)
    assert not db.check_token(uid, token)                           # the old address opens nothing any more
    assert db.check_token(uid, db.session_token(uid))               # signing in again works


def test_app_sign_out_ends_the_link(temp_db):
    from streamlit.testing.v1 import AppTest
    uid = new_user(UserProfile("Nour", 30, "female", 60, 165, 2, "maintain"))
    token = db.session_token(uid)
    at = AppTest.from_file("../app.py", default_timeout=120)
    at.query_params.update(user=str(uid), t=token)
    at.run()
    assert any("Signed in as **Nour**" in m.value for m in at.markdown)
    button(at, "Sign out").click().run()
    assert not at.exception
    again = AppTest.from_file("../app.py", default_timeout=120)
    again.query_params.update(user=str(uid), t=token)
    again.run()
    assert not any("Signed in as" in m.value for m in again.markdown)


def test_app_sign_in_is_kept_in_a_cookie_not_the_address(temp_db):
    """After signing in the address carries no token (a copied or shared link signs nobody in); the browser is
    asked to keep it in a cookie for SESSION_DAYS. A link from before the cookie still works once and is moved."""
    from streamlit.testing.v1 import AppTest
    uid = new_user(UserProfile("Nour", 30, "female", 60, 165, 2, "maintain"))
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.text_input[0].input("nour@example.com")
    at.text_input[1].input(PASSWORD)
    button(at, "Sign in").click().run()
    assert any("Signed in as **Nour**" in m.value for m in at.markdown)
    assert "t" not in at.query_params and "user" not in at.query_params
    scripts = " ".join(str(e.proto) for e in at.get("html"))
    assert f"nutriplan_session={uid}." in scripts and f"max-age={db.SESSION_DAYS * 86400}" in scripts

    old = AppTest.from_file("../app.py", default_timeout=120)
    old.query_params.update(user=str(uid), t=db.session_token(uid))
    old.run()
    assert any("Signed in as **Nour**" in m.value for m in old.markdown)
    assert "t" not in old.query_params                              # taken out of the address
    assert f"nutriplan_session={uid}." in " ".join(str(e.proto) for e in old.get("html"))
    assert db.SESSION_DAYS <= 7


def test_migration_adds_pin_columns(tmp_path, monkeypatch):
    """A database from before PINs and emails gets the new columns and keeps its users."""
    import sqlite3
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE COLLATE NOCASE, "
                "age INTEGER NOT NULL, sex TEXT NOT NULL, weight_kg REAL NOT NULL, height_cm REAL NOT NULL, "
                "activity_level INTEGER NOT NULL, goal TEXT NOT NULL, preferences_text TEXT DEFAULT '', "
                "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
    con.execute("INSERT INTO users VALUES (1, 'Old', 30, 'male', 70, 175, 2, 'maintain', '', 'x', 'x')")
    con.commit()
    con.close()
    monkeypatch.delenv("DATABASE_URL", raising=False)              # only SQLite files can be this old
    monkeypatch.setenv("NUTRI_DB_PATH", str(path))
    db.init_db()
    assert db.verify_login("Old", "") == ("wrong", None)            # no PIN: the name alone doesn't sign in
    assert db.get_user(1)["meals_per_day"] == 4                   # profiles from before the setting keep 4 meals
    assert db.get_user(1)["email"] is None
    db.set_credentials(1, "old@example.com", PASSWORD)
    with pytest.raises(ValueError, match="surname"):                # that database still keeps names unique
        new_user(UserProfile("old", 30, "male", 70, 175, 2, "maintain"), "other@example.com")


def test_hosted_sign_in_links_survive_a_new_server(tmp_path, monkeypatch):
    """A hosted server has no lasting disk: the secret must not depend on a file, or a restart signs everyone out."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://example/db")
    monkeypatch.setenv("NUTRI_DB_PATH", str(tmp_path / "first" / "t.db"))
    first = db._secret()
    monkeypatch.setenv("NUTRI_DB_PATH", str(tmp_path / "second" / "t.db"))
    assert db._secret() == first
    assert not (tmp_path / "first" / "secret.key").exists()


def test_postgres_schema_has_no_sqlite_words():
    schema = db._postgres_schema()
    for word in ("AUTOINCREMENT", "COLLATE NOCASE", " REAL", " BLOB", " INTEGER"):
        assert word not in schema


def test_postgres_tables_are_closed_to_the_supabase_web_api():
    """Every table gets row level security, so Supabase's public web API can't read it."""
    sql = " ".join(db.LOCK_TABLES_SQL)
    for table in db.TABLES:
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY" in sql
    assert "REVOKE ALL ON ALL TABLES IN SCHEMA public FROM anon, authenticated" in sql


def test_app_link_without_token_is_not_signed_in(temp_db):
    from streamlit.testing.v1 import AppTest
    uid = new_user(UserProfile("Nour", 30, "female", 60, 165, 2, "maintain"))
    at = AppTest.from_file("../app.py", default_timeout=120)
    at.query_params["user"] = str(uid)                              # guessing the id is not enough
    at.run()
    assert not at.exception
    assert not any("meal plan" in s.value for s in at.subheader)
    assert at.radio[0].value == "Sign in"


def test_app_sign_in(temp_db):
    from streamlit.testing.v1 import AppTest
    uid = new_user(UserProfile("Nour", 30, "female", 60, 165, 2, "maintain"))
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.text_input[0].input("NOUR@example.com")
    at.text_input[1].input("wrong-password")
    at.button[0].click().run()
    assert any("Wrong email or password" in e.value for e in at.error)
    at.text_input[1].input(PASSWORD)
    at.button[0].click().run()
    assert not at.exception
    assert any(f"Signed in as **Nour**" in m.value for m in at.markdown)
    assert at.session_state.user_id == uid


def test_app_old_profile_adds_an_email(temp_db, week):
    from streamlit.testing.v1 import AppTest
    uid = legacy_user(week[0], "4821")
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    assert any("name and PIN" in c.value for c in at.caption)       # the sign-in form says how
    sign_in(at, week[0].name, "4821")
    assert not any("Signed in as" in m.value for m in at.markdown)  # nothing else opens until they add an email
    at.text_input(key="add_email").input("sara@example.com")
    at.text_input(key="add_password").input(PASSWORD)
    at.text_input(key="add_again").input("something-else")
    button(at, "Save and continue").click().run()
    assert any("don't match" in e.value for e in at.error)
    at.text_input(key="add_again").input(PASSWORD)
    button(at, "Save and continue").click().run()
    assert not at.exception
    assert any("Signed in as **Sara**" in m.value for m in at.markdown)
    assert db.verify_login("sara@example.com", PASSWORD) == ("ok", uid)


# --- consent and deleting an account ----------------------------------------------------------------------------
def sign_in(at, email, password):
    at.text_input[0].input(email)
    at.text_input[1].input(password)
    at.button[0].click().run()
    assert not at.exception


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_new_user_must_agree_before_anything_is_saved(temp_db):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    sign_up(at, "Omar")
    at.checkbox(key="pf_consent").uncheck()
    button(at, "Create profile and weekly plan").click().run()
    assert any("tick the box" in e.value for e in at.error)
    assert db.list_users() == []
    at.checkbox(key="pf_consent").check()
    at.checkbox(key="pfallergy_none").check()
    button(at, "Create profile and weekly plan").click().run()
    assert not at.exception
    assert db.get_user(db.list_users()[0]["id"])["consented_at"]


def test_old_account_is_asked_for_consent_and_can_agree(temp_db):
    from streamlit.testing.v1 import AppTest
    uid = new_user(UserProfile("Nour", 30, "female", 60, 165, 2, "maintain"))
    with db.connect() as con:                                       # an account from before the consent box
        con.execute("UPDATE users SET consented_at = NULL WHERE id = ?", (uid,))
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    sign_in(at, "nour@example.com", PASSWORD)
    assert not any("Signed in as" in m.value for m in at.markdown)  # nothing else opens until they answer
    button(at, "I agree and continue").click().run()
    assert not at.exception
    assert db.get_user(uid)["consented_at"]
    assert any("Signed in as **Nour**" in m.value for m in at.markdown)


def test_delete_account_needs_the_password_and_removes_everything(temp_db, week):
    from streamlit.testing.v1 import AppTest
    user, plan, targets, prefs = week
    uid = new_user(user)
    other = new_user(UserProfile("Nour", 30, "female", 60, 165, 2, "maintain"), password="other-pass-9")
    pid = db.save_plan(uid, plan, targets, prefs)
    kept = db.save_plan(other, plan, targets, prefs)
    db.save_survey(pid, 4, 4, 4, "yes")
    item = db.plan_items(pid).iloc[0]
    db.record_choice(pid, 0, item["slot"], "current", [(item["fdc_id"], item["name"])], [(item["fdc_id"], item["name"])])
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    sign_in(at, "sara@example.com", PASSWORD)
    at.session_state["goto"] = "Profile"
    at.run()
    at.text_input(key="delete_password").input("other-pass-9")
    at.checkbox(key="delete_sure").check()
    button(at, "Delete my account").click().run()
    assert any("Nothing was deleted" in e.value for e in at.error)
    assert db.get_user(uid)
    at.text_input(key="delete_password").input(PASSWORD)
    at.checkbox(key="delete_sure").check()
    button(at, "Delete my account").click().run()
    assert not at.exception
    assert any("have been deleted" in x.value for x in at.success)
    assert db.get_user(uid) is None
    assert db.plan_items(pid).empty and db.weight_history(uid).empty
    assert db.get_survey(pid) is None
    with db.connect() as con:
        assert con.execute("SELECT COUNT(*) AS n FROM choices WHERE plan_id = ?", (pid,)).fetchone()["n"] == 0
    assert db.get_user(other) and not db.plan_items(kept).empty     # nobody else's data is touched


# --- allergy checklist ---------------------------------------------------------------------------------------------
def served_allergens(plan_id, foods):
    tags = dict(zip(foods["fdc_id"], foods["allergens"].fillna("").str.split("|").map(set)))
    return set().union(*(tags[int(f)] for f in db.plan_items(plan_id)["fdc_id"]))


def test_new_user_must_answer_the_allergy_checklist(temp_db):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    sign_up(at, "Omar")
    at.checkbox(key="pfallergy_none").uncheck()
    button(at, "Create profile and weekly plan").click().run()
    assert any("tick your allergies" in e.value for e in at.error)
    assert db.list_users() == []
    at.checkbox(key="pfallergy_peanut").check()
    at.checkbox(key="pfallergy_none").check()
    button(at, "Create profile and weekly plan").click().run()
    assert any("Please choose one" in e.value for e in at.error)
    assert db.list_users() == []


def test_ticked_allergy_stays_out_of_the_plan_and_of_new_meals(temp_db):
    from streamlit.testing.v1 import AppTest
    foods = pd.read_csv(FOODS_CLEAN)
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    sign_up(at, "Omar")
    at.checkbox(key="pfallergy_none").uncheck()
    at.checkbox(key="pfallergy_milk").check()
    at.checkbox(key="pfallergy_egg").check()
    button(at, "Create profile and weekly plan").click().run()
    assert not at.exception
    uid = db.list_users()[0]["id"]
    assert db.get_user(uid)["allergies"] == "egg|milk" or db.get_user(uid)["allergies"] == "milk|egg"
    plan = db.latest_plan(uid)
    assert not served_allergens(plan["id"], foods) & {"milk", "egg"}
    button(at, "New meal").click().run()                             # a new version must respect the ticks too
    assert not at.exception
    button(at, "Use the new one").click().run()
    assert not at.exception
    assert not served_allergens(plan["id"], foods) & {"milk", "egg"}


def test_old_account_answers_the_checklist_and_its_plan_is_rebuilt(temp_db, week):
    from streamlit.testing.v1 import AppTest
    foods = pd.read_csv(FOODS_CLEAN)
    user, plan, targets, prefs = week
    uid = new_user(user)
    db.save_plan(uid, plan, targets, prefs)
    with db.connect() as con:                                        # an account from before the checklist
        con.execute("UPDATE users SET allergies = NULL WHERE id = ?", (uid,))
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    sign_in(at, "sara@example.com", PASSWORD)
    assert not any("Signed in as" in m.value for m in at.markdown)   # nothing else opens until they answer
    button(at, "Save").click().run()
    assert any("tick your allergies" in e.value for e in at.error)
    at.checkbox(key="pfallergy_wheat").check()
    button(at, "Save").click().run()
    assert not at.exception
    assert db.get_user(uid)["allergies"] == "wheat"
    newest = db.latest_plan(uid)
    assert newest["week_number"] == 1 and len(db.list_plans(uid)) == 1  # this week is rebuilt, not a new week
    assert not served_allergens(newest["id"], foods) & {"wheat", "gluten"}
    assert any("Signed in as" in m.value for m in at.markdown)


def test_old_account_with_no_allergies_keeps_its_plan(temp_db, week):
    from streamlit.testing.v1 import AppTest
    user, plan, targets, prefs = week
    uid = new_user(user)
    db.save_plan(uid, plan, targets, prefs)
    with db.connect() as con:
        con.execute("UPDATE users SET allergies = NULL WHERE id = ?", (uid,))
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    sign_in(at, "sara@example.com", PASSWORD)
    at.checkbox(key="pfallergy_none").check()
    button(at, "Save").click().run()
    assert not at.exception
    assert db.get_user(uid)["allergies"] == ""
    assert db.latest_plan(uid)["week_number"] == 1


# --- eaten / skipped answers ----------------------------------------------------------------------------------------
def test_app_eaten_skipped_and_unanswered_meals(temp_db, week):
    from streamlit.testing.v1 import AppTest
    user, plan, targets, prefs = week
    uid = new_user(user)
    pid = db.save_plan(uid, plan, targets, prefs)
    at = AppTest.from_file("../app.py", default_timeout=180)
    at.query_params.update(user=str(uid), t=db.session_token(uid))
    at.run()
    eaten = next(c for c in at.checkbox if c.key == f"eat_{pid}_0_breakfast")
    skipped = next(c for c in at.checkbox if c.key == f"skip_{pid}_0_lunch")
    eaten.check().run()
    skipped.check().run()
    assert not at.exception
    meals = db.plan_items(pid).groupby(["day_index", "slot"])["eaten"].max()
    assert meals[(0, "breakfast")] == 1 and meals[(0, "lunch")] == 0 and meals.isna().sum() == len(meals) - 2
    next(c for c in at.checkbox if c.key == f"eat_{pid}_0_lunch").check().run()  # Eaten replaces Skipped
    assert db.plan_items(pid).query("day_index == 0 and slot == 'lunch'")["eaten"].eq(1).all()
    assert not next(c for c in at.checkbox if c.key == f"skip_{pid}_0_lunch").value
    at.session_state["goto"] = "Progress"
    at.run()
    at.radio(key=f"unanswered_{pid}").set_value(True).run()         # count the meals with no answer as skipped
    button(at, "Finish week and plan next week").click().run()
    assert not at.exception
    assert db.plan_items(pid)["eaten"].notna().all()
    assert db.latest_plan(uid)["week_number"] == 2


def test_day_warning_after_a_day_drifts():
    """Under the day's totals: a note when a day is more than 10% off its calories or over the sodium limit."""
    from src.nutrients import day_warning
    micros = {"sodium_mg": {"value": 2300, "kind": "max"}}
    assert day_warning({"calories": 2050}, {"calories": 2000}, pd.Series({"sodium_mg": 1800}), micros) is None
    assert "15% under your calorie target" in day_warning({"calories": 1700}, {"calories": 2000}, None, micros)
    note = day_warning({"calories": 2000}, {"calories": 2000}, pd.Series({"sodium_mg": 2900}), micros)
    assert "over the sodium limit (2,900 of 2,300 mg)" in note and "New version of this day" in note


def test_app_empty_sign_in_asks_for_both_fields(temp_db):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.button[0].click().run()
    assert [e.value for e in at.error] == ["Please enter your email and password."]


def test_app_profile_form_lists_every_problem_and_checks_numbers(temp_db):
    """Several mistakes are shown together, and a number outside its range is refused with a message
    (not quietly replaced by the last allowed value). Nothing is saved until all are fixed."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.radio[0].set_value("New user").run()
    next(n for n in at.number_input if n.label == "Age").set_value(150)
    at.text_input[2].input("password1")
    at.text_input[3].input("password2")
    button(at, "Create profile and weekly plan").click().run()
    assert not at.exception and db.list_users() == []
    text = " ".join(e.value for e in at.error)
    for part in ("enter your name", "Age must be from 18 to 100 years (you typed 150)", "tick your allergies",
                 "tick the box", "don't match"):
        assert part in text
    sign_up(at, "Omar")
    next(n for n in at.number_input if n.label == "Age").set_value(40)
    at.checkbox(key="pf_consent").check()
    at.checkbox(key="pfallergy_none").check()
    button(at, "Create profile and weekly plan").click().run()
    assert not at.exception and db.get_user(db.list_users()[0]["id"])["age"] == 40


def test_shopping_ticks_are_saved_with_the_plan(temp_db, week):
    user, plan, targets, prefs = week
    pid = db.save_plan(db.save_user(user), plan, targets, prefs)
    db.set_shopping_tick(pid, "Eggs|", True)
    db.set_shopping_tick(pid, "Cooking oil|", True)
    db.set_shopping_tick(pid, "Cooking oil|", False)
    assert db.shopping_ticks(pid) == {"Eggs|"}
    db.replace_plan(pid, plan, targets, prefs)          # a rebuilt week has a new list, so nothing is ticked
    assert db.shopping_ticks(pid) == set()


def test_app_shopping_ticks_come_back_after_the_page_is_closed(temp_db, week):
    from streamlit.testing.v1 import AppTest
    user, plan, targets, prefs = week
    uid = new_user(user)
    pid = db.save_plan(uid, plan, targets, prefs)
    at = AppTest.from_file("../app.py", default_timeout=180)
    at.query_params.update(user=str(uid), t=db.session_token(uid))
    at.run()
    at.session_state["goto"] = "Shopping"
    at.run()
    boxes = [c for c in at.checkbox if c.key and c.key.startswith(f"shopitem_{pid}_")]
    assert boxes and not any(c.value for c in boxes)
    key = boxes[0].key
    at.checkbox(key=key).check().run()
    assert len(db.shopping_ticks(pid)) == 1

    again = AppTest.from_file("../app.py", default_timeout=180)   # a new visit: nothing kept in the page
    again.query_params.update(user=str(uid), t=db.session_token(uid))
    again.run()
    again.session_state["goto"] = "Shopping"
    again.run()
    assert not again.exception
    assert again.checkbox(key=key).value
    assert "1 of" in " ".join(str(p.proto) for p in again.get("progress"))
