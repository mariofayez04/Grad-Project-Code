"""Phase 6: storage for users, weekly plans and the eaten / not-eaten checkboxes.

SQLite on your own computer (data/app.db). With the SUPABASE_DB_URL (or DATABASE_URL) setting: Postgres, for hosts whose disk isn't
kept, such as Vercel. The queries below are written for both.

Tables
  users       one row per person (profile + free-text preferences + sign-in email; the password lives in Supabase Auth
              on the live site, or as a salted hash here on your own PC - see src/auth.py)
  plans       one row per generated week (targets, parsed preferences, taste vector for Phase 7)
  plan_items  one row per food in a plan; `eaten` is set per meal (all items of a meal share it)
  swaps       every "Swap a food" the user made (the replaced food is a dislike signal for Phase 7)
  choices     every "New meal" / "New day" comparison: which version the user kept (a like / dislike signal)
  weights     the user's logged weights, one per day (Feature #6); the latest one is also the profile weight
  surveys     the optional "Rate this week" answers (Feature #2, real-user evaluation), one per plan
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np
import pandas as pd

from src import auth
from src.auth import AuthError
from src.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,          -- shown in the app; two people may share a name (unique in databases made before email)
    email TEXT,                  -- sign-in email, lower case; NULL = profile from before email sign-in (name + PIN)
    auth_id TEXT,                -- Supabase Auth user id (live site)
    password_hash TEXT,          -- without Supabase: salted PBKDF2-SHA256 hash of the password
    password_salt TEXT,
    age INTEGER NOT NULL,
    sex TEXT NOT NULL,
    weight_kg REAL NOT NULL,
    height_cm REAL NOT NULL,
    activity_level INTEGER NOT NULL,
    goal TEXT NOT NULL,
    preferences_text TEXT DEFAULT '',
    meals_per_day INTEGER NOT NULL DEFAULT 4,
    health_modes TEXT NOT NULL DEFAULT '',
    egyptian_dishes TEXT NOT NULL DEFAULT 'sometimes',
    pin_hash TEXT,               -- older profiles only: their PIN, until they add an email and a password
    pin_salt TEXT,
    failed_logins INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT,
    consented_at TEXT,           -- when the person agreed to their data being stored; NULL = must be asked
    allergies TEXT,              -- ticked allergen groups, "milk|peanut"; "" = none; NULL = must be asked
    session_version INTEGER NOT NULL DEFAULT 0,  -- raised at sign-out: every sign-in link made before stops working
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    week_number INTEGER NOT NULL,
    seed INTEGER,
    targets_json TEXT NOT NULL,
    prefs_json TEXT NOT NULL,
    taste_vector BLOB,
    created_at TEXT NOT NULL,
    finished INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS plan_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id INTEGER NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
    day_index INTEGER NOT NULL,
    day TEXT NOT NULL,
    slot TEXT NOT NULL,
    fdc_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    grams REAL NOT NULL,
    calories REAL NOT NULL,
    protein_g REAL NOT NULL,
    carbs_g REAL NOT NULL,
    fat_g REAL NOT NULL,
    eaten INTEGER            -- NULL = not answered yet, 1 = eaten, 0 = skipped
);
CREATE TABLE IF NOT EXISTS swaps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id INTEGER NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
    day_index INTEGER NOT NULL,
    slot TEXT NOT NULL,
    old_fdc_id INTEGER NOT NULL,
    old_name TEXT NOT NULL,
    new_fdc_id INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS choices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id INTEGER NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
    day_index INTEGER NOT NULL,
    slot TEXT,                   -- NULL = the whole day was compared
    kept TEXT NOT NULL,          -- 'new' or 'current'
    current_foods TEXT NOT NULL, -- JSON [{fdc_id, name}] of the version that was there
    new_foods TEXT NOT NULL,     -- JSON [{fdc_id, name}] of the version that was proposed
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS weights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    day TEXT NOT NULL,           -- YYYY-MM-DD
    weight_kg REAL NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (user_id, day)
);
CREATE TABLE IF NOT EXISTS surveys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id INTEGER NOT NULL UNIQUE REFERENCES plans(id) ON DELETE CASCADE,
    liked INTEGER NOT NULL,      -- 1-5: how much the user liked the week's meals
    portions INTEGER NOT NULL,   -- 1-5: portions realistic
    easy INTEGER NOT NULL,       -- 1-5: easy to follow
    would_use TEXT NOT NULL,     -- yes / maybe / no
    comment TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_items_plan ON plan_items(plan_id, day_index, slot);
"""

PROFILE_FIELDS = ["name", "age", "sex", "weight_kg", "height_cm", "activity_level", "goal", "preferences_text",
                  "meals_per_day", "health_modes", "egyptian_dishes", "allergies"]
# Columns added after the first release; init_db adds them to an existing database.
MIGRATIONS = {"users": {"meals_per_day": "INTEGER NOT NULL DEFAULT 4", "health_modes": "TEXT NOT NULL DEFAULT ''",
                        "egyptian_dishes": "TEXT NOT NULL DEFAULT 'sometimes'", "pin_hash": "TEXT", "pin_salt": "TEXT", "failed_logins": "INTEGER NOT NULL DEFAULT 0",
                        "locked_until": "TEXT", "consented_at": "TEXT",
                        "allergies": "TEXT", "email": "TEXT", "auth_id": "TEXT", "password_hash": "TEXT",
                        "password_salt": "TEXT", "session_version": "INTEGER NOT NULL DEFAULT 0"},
              "plans": {"shopping_ticked": "TEXT NOT NULL DEFAULT '[]'"}}
TABLES = ["users", "plans", "plan_items", "swaps", "choices", "weights", "surveys"]
# Made after the columns exist (an older database gets them from MIGRATIONS first). Emails are stored in lower case.
INDEXES = ["CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users (email)",
           "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_auth ON users (auth_id)",
           # foreign keys, for looking up a person's plans and for deleting an account quickly
           "CREATE INDEX IF NOT EXISTS idx_plans_user ON plans (user_id)",
           "CREATE INDEX IF NOT EXISTS idx_swaps_plan ON swaps (plan_id)",
           "CREATE INDEX IF NOT EXISTS idx_choices_plan ON choices (plan_id)"]

PIN_RE = re.compile(r"^\d{4,8}$")    # older profiles signed in with a 4 to 8 digit PIN
HASH_ITERATIONS = 200_000  # PBKDF2 rounds: slow to brute-force a stolen database
MAX_FAILED_LOGINS = 5      # wrong passwords in a row before the account is locked
LOCK_MINUTES = 5           # the first lock; every further lock is twice as long
MAX_LOCK_MINUTES = 24 * 60


def lock_minutes(failed):
    """How long to lock the account after `failed` wrong passwords in a row (0 = no lock). The count goes on across
    locks, so each lock is twice as long as the one before: 5 tries, 5 minutes; 5 more, 10 minutes; then 20, 40 ...
    up to a day. Only a right password starts the count again."""
    if failed < MAX_FAILED_LOGINS or failed % MAX_FAILED_LOGINS:
        return 0
    return min(LOCK_MINUTES * 2 ** (failed // MAX_FAILED_LOGINS - 1), MAX_LOCK_MINUTES)


def db_path():
    """NUTRI_DB_PATH lets tests use a temporary database."""
    return Path(os.environ.get("NUTRI_DB_PATH", DB_PATH))


def database_url():
    """The hosted Postgres database, if this server has one. SUPABASE_DB_URL comes first: on Vercel the old Neon
    integration keeps re-adding its own DATABASE_URL, which must not win over Supabase."""
    return _encode_password(os.environ.get("SUPABASE_DB_URL") or os.environ.get("DATABASE_URL", ""))


def _encode_password(url):
    """postgresql://user:password@host:port/db with the password percent-encoded. A password pasted as it is may
    hold characters such as / ? # @, which the standard parser reads as the end of the address: the connection
    then looks for a server named after the user. The last @ always starts the host.
    Supabase shows the address with the password as [YOUR-PASSWORD]; square brackets left around a pasted password
    are removed (generated Supabase passwords never contain them)."""
    url = url.strip().strip("\"'")
    scheme, sep, rest = url.partition("://")
    at = rest.rfind("@")
    user, colon, password = rest[:max(at, 0)].partition(":")
    if not sep or at < 0 or not colon:
        return url
    password = unquote(password)
    if len(password) > 2 and password[0] == "[" and password[-1] == "]":
        password = password[1:-1]
    return f"{scheme}://{user}:{quote(password, safe='')}@{rest[at + 1:]}"


def _postgres_schema():
    """SCHEMA in Postgres types."""
    return (SCHEMA.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY")
            .replace(" COLLATE NOCASE", "").replace(" INTEGER", " BIGINT")
            .replace(" REAL", " DOUBLE PRECISION").replace(" BLOB", " BYTEA"))


# Supabase also serves every table of the public schema through its web API (the Data API) to anyone holding the
# public key. Row level security with no rules closes that door; the app's own connection owns the tables, so it
# still reads and writes everything. The grants are taken away as well, for databases that have those roles.
LOCK_TABLES_SQL = [f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY" for t in TABLES] + [
    "DO $$ BEGIN IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') "
    "AND EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN "
    "REVOKE ALL ON ALL TABLES IN SCHEMA public FROM anon, authenticated; "
    "REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM anon, authenticated; END IF; END $$"]


def describe_url(url):
    """A summary of a connection string that is safe to log: everything but the password, of which only the length
    is shown, plus plain warnings about the usual pasting mistakes. Compare it with the same line for a string that
    is known to work:  python -c "from src.db import describe_url, _encode_password; print(describe_url(_encode_password(input())))" """
    from psycopg.conninfo import conninfo_to_dict
    try:
        parts = conninfo_to_dict(url)
    except Exception as e:  # the message could quote part of the value, so only its kind is shown
        return f"unreadable connection string ({type(e).__name__}): it should start with postgresql://"
    password = parts.get("password") or ""
    notes = []
    if not password:
        notes.append("no password")
    elif "YOUR-PASSWORD" in password.upper():
        notes.append("the password is still the [YOUR-PASSWORD] placeholder")
    elif "[" in password or "]" in password:
        notes.append("the password contains [ or ] (were the brackets kept?)")
    if any(c.isspace() for c in password):
        notes.append("the password contains spaces")
    return (f"user={parts.get('user')} host={parts.get('host')} port={parts.get('port')} dbname={parts.get('dbname')} "
            f"password: {len(password)} characters" + "".join(f"; {n}" for n in notes))


@lru_cache(maxsize=1)
def _postgres_pool(url):
    """Connections are kept open, because each page refresh runs many queries. The check replaces a connection
    the database closed while idle. prepare_threshold=None: needed by connection poolers such as Neon's."""
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool
    print("NutriPlan database:", describe_url(url), file=sys.stderr, flush=True)  # shows in the host's logs
    return ConnectionPool(url, min_size=1, max_size=5, open=True, check=ConnectionPool.check_connection,
                          kwargs={"row_factory": dict_row, "prepare_threshold": None})


class _PostgresConnection:
    """The two sqlite3 calls the queries below use, on a Postgres connection."""

    def __init__(self, con):
        self.con = con

    def execute(self, sql, params=()):
        return self.con.execute(sql.replace("?", "%s"), params or None)

    def executemany(self, sql, rows):
        with self.con.cursor() as cur:
            cur.executemany(sql.replace("?", "%s"), rows)


@contextmanager
def connect():
    if database_url():
        with _postgres_pool(database_url()).connection() as con:  # commits at the end, undoes everything on an error
            yield _PostgresConnection(con)
        return
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _read_sql(query, params=()):
    """Result of a query as a DataFrame."""
    with connect() as con:
        cur = con.execute(query, params)
        columns = [c[0] for c in cur.description]
        rows = [tuple(dict(r).values()) for r in cur.fetchall()]
    return pd.DataFrame.from_records(rows, columns=columns, coerce_float=True)


def init_db():
    with connect() as con:
        if database_url():
            con.execute("SELECT pg_advisory_xact_lock(727401)")  # several servers can start at the same time
            con.execute(_postgres_schema())
            for table, cols in MIGRATIONS.items():  # a hosted database made by an earlier version keeps its data
                for col, decl in cols.items():
                    con.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {col} {decl}")
            con.execute("DROP INDEX IF EXISTS idx_users_name")  # names were unique before email sign-in
            con.execute("ALTER TABLE users DROP CONSTRAINT IF EXISTS users_name_key")
            for sql in LOCK_TABLES_SQL:
                con.execute(sql)
        else:
            con.executescript(SCHEMA)
            for table, cols in MIGRATIONS.items():
                have = {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}
                for col, decl in cols.items():
                    if col not in have:
                        con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        for sql in INDEXES:
            con.execute(sql)
        # Profiles from before weight tracking: their profile weight becomes the first entry.
        con.execute("INSERT INTO weights (user_id, day, weight_kg, created_at) SELECT id, substr(created_at, 1, 10), "
                    "weight_kg, created_at FROM users WHERE id NOT IN (SELECT user_id FROM weights)")


def _now():
    return datetime.now().isoformat(timespec="seconds")


# --- users ---------------------------------------------------------------------------------------------
def _insert_user(con, profile, **account):
    data = {f: getattr(profile, f) for f in PROFILE_FIELDS} | account
    cur = con.execute(f"INSERT INTO users ({', '.join(data)}, created_at, updated_at) "
                      f"VALUES ({', '.join('?' * len(data))}, ?, ?) RETURNING id", (*data.values(), _now(), _now()))
    return cur.fetchone()["id"]


def save_user(profile):
    """Insert or update a user by name, with no way to sign in. Returns the user id.
    For scripts and tests only: the app uses create_user / update_user."""
    data = {f: getattr(profile, f) for f in PROFILE_FIELDS}
    with connect() as con:
        row = con.execute("SELECT id FROM users WHERE lower(name) = lower(?) ORDER BY id", (data["name"],)).fetchone()
        if row:
            sets = ", ".join(f"{f} = ?" for f in PROFILE_FIELDS)
            con.execute(f"UPDATE users SET {sets}, updated_at = ? WHERE id = ?", (*data.values(), _now(), row["id"]))
            return row["id"]
        return _insert_user(con, profile)


def _password_fields(password):
    """Columns that store a password: the Supabase user id is set elsewhere; on this PC a salted hash."""
    salt = secrets.token_hex(16)
    return {"password_hash": _hash_secret(password, salt), "password_salt": salt}


def _email_taken(email, except_id=None):
    with connect() as con:
        row = con.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
    return row is not None and row["id"] != except_id


def _unique_violation(error):
    text = str(error).lower()
    if "unique" not in text and "duplicate" not in text:
        return None
    if "email" in text or "auth" in text:
        return AuthError("An account with this email already exists. Sign in instead.")
    return AuthError("This name is already used by a profile on this computer. Please add your surname.")


def create_user(profile, email, password, day=None):
    """New user who signs in with this email and password (Supabase Auth on the live site, see src/auth.py).
    Raises AuthError (a ValueError) when the email or password won't do or the email is taken.
    The sign-up form only gets here once the person has ticked the consent box, so consent is recorded now.
    day: the visitor's own date, for the first weight entry."""
    email = auth.normalize_email(email)
    auth.validate_email(email)
    auth.validate_password(password)
    if _email_taken(email):
        raise AuthError("An account with this email already exists. Sign in instead.")
    account = {"email": email}
    if auth.uses_supabase():
        account["auth_id"] = auth.sign_up(email, password)  # if saving below fails, the same sign-up finds it again
    else:
        account |= _password_fields(password)
    try:
        with connect() as con:
            user_id = _insert_user(con, profile, **account)
    except Exception as e:  # two sign-ups at once, or a name kept unique by a database from before email sign-in
        problem = _unique_violation(e)
        if problem:
            raise problem from e
        raise
    log_weight(user_id, profile.weight_kg, day)
    record_consent(user_id)
    return user_id


def record_consent(user_id):
    """The person agreed to their data being stored, now."""
    with connect() as con:
        con.execute("UPDATE users SET consented_at = ? WHERE id = ?", (_now(), user_id))


def set_allergies(user_id, allergies):
    """The person's answer to the allergy checklist: allergen groups joined by |, or "" for none."""
    with connect() as con:
        con.execute("UPDATE users SET allergies = ?, updated_at = ? WHERE id = ?", (allergies, _now(), user_id))


def delete_user(user_id):
    """Remove a person and everything of theirs: plans, foods, swaps, choices, weights and ratings (ON DELETE CASCADE),
    and on the live site their Supabase Auth account too, in the same transaction."""
    with connect() as con:
        row = con.execute("SELECT auth_id FROM users WHERE id = ?", (user_id,)).fetchone()
        con.execute("DELETE FROM users WHERE id = ?", (user_id,))
        if row and row["auth_id"] and database_url():
            if con.execute("SELECT to_regclass('auth.users') IS NOT NULL AS found").fetchone()["found"]:
                con.execute("DELETE FROM auth.users WHERE id = ?::uuid", (row["auth_id"],))


def update_user(user_id, profile):
    """Update a signed-in user's profile (the name stays the same)."""
    fields = [f for f in PROFILE_FIELDS if f != "name"]
    with connect() as con:
        con.execute(f"UPDATE users SET {', '.join(f'{f} = ?' for f in fields)}, updated_at = ? WHERE id = ?",
                    (*[getattr(profile, f) for f in fields], _now(), user_id))


# --- signing in -------------------------------------------------------------------------------------------
def _hash_secret(secret, salt_hex):
    """PBKDF2-SHA256 of a password (or an older profile's PIN)."""
    return hashlib.pbkdf2_hmac("sha256", secret.encode(), bytes.fromhex(salt_hex), HASH_ITERATIONS).hex()


def _matches(secret, row, prefix):
    stored, salt = row[f"{prefix}_hash"], row[f"{prefix}_salt"]
    return bool(stored and salt and hmac.compare_digest(_hash_secret(secret or "", salt), stored))


def _login_row(ident):
    """The users row a sign-in names: by email, or (older profiles on this computer) by name and no email."""
    with connect() as con:
        if "@" in ident:
            return con.execute("SELECT * FROM users WHERE email = ?", (auth.normalize_email(ident),)).fetchone()
        return con.execute("SELECT * FROM users WHERE lower(name) = lower(?) AND email IS NULL ORDER BY id",
                           (ident,)).fetchone()


def minutes_locked(email):
    """Whole minutes until a locked account can sign in again (0 if it isn't locked)."""
    row = _login_row((email or "").strip())
    if row is None or not row["locked_until"]:
        return 0
    left = (datetime.fromisoformat(row["locked_until"]) - datetime.now()).total_seconds()
    return max(0, -(-int(left) // 60))


def verify_login(email, password):
    """Check a sign-in. Returns (status, user_id), status one of:
      "ok"           right email and password
      "wrong"        unknown email or wrong password (not told apart)
      "locked"       too many wrong passwords in a row; minutes_locked(email) says for how long
      "needs_email"  a profile from before email sign-in, found by its name and PIN: it must add an email and a password
                     (a profile with neither an email nor a PIN can't be signed in to: "wrong")
      "no_profile"   (live site) Supabase knows this email and password, but no profile was saved for it
    May raise AuthError when Supabase Auth can't be reached."""
    ident = (email or "").strip()
    row = _login_row(ident)
    if row is None:
        if "@" in ident and auth.uses_supabase() and auth.sign_in(ident, password):
            return "no_profile", None
        return "wrong", None
    if row["locked_until"] and datetime.fromisoformat(row["locked_until"]) > datetime.now():
        return "locked", None
    if row["email"] is None:
        # A profile from before PINs has no secret at all: its name alone must not open it (anyone could type the
        # name, add their own email and take the profile over). Only a PIN that matches lets it move to email sign-in.
        ok = bool(PIN_RE.match(password or "") and _matches(password, row, "pin"))
    elif row["auth_id"]:
        ok = auth.uses_supabase() and auth.sign_in(row["email"], password) == row["auth_id"]
    else:
        ok = _matches(password, row, "password")
    failed = 0 if ok else row["failed_logins"] + 1
    minutes = lock_minutes(failed)
    locked = (datetime.now() + timedelta(minutes=minutes)).isoformat(timespec="seconds") if minutes else None
    with connect() as con:  # the count is kept when the account locks, so the next lock is longer
        con.execute("UPDATE users SET failed_logins = ?, locked_until = ? WHERE id = ?", (failed, locked, row["id"]))
    if ok:
        return ("needs_email" if row["email"] is None else "ok"), row["id"]
    return ("locked" if locked else "wrong"), None


def set_credentials(user_id, email, password):
    """A profile from before email sign-in gets an email and a password; its PIN is removed."""
    email = auth.normalize_email(email)
    auth.validate_email(email)
    auth.validate_password(password)
    if _email_taken(email, except_id=user_id):
        raise AuthError("An account with this email already exists. Sign in instead.")
    fields = {"email": email, "auth_id": None, "password_hash": None, "password_salt": None}
    if auth.uses_supabase():
        fields["auth_id"] = auth.sign_up(email, password)
    else:
        fields |= _password_fields(password)
    sets = ", ".join(f"{f} = ?" for f in fields)
    try:
        with connect() as con:
            con.execute(f"UPDATE users SET {sets}, pin_hash = NULL, pin_salt = NULL, failed_logins = 0, locked_until = NULL, "
                        "updated_at = ? WHERE id = ?", (*fields.values(), _now(), user_id))
    except Exception as e:
        problem = _unique_violation(e)
        if problem:
            raise problem from e
        raise


def change_password(user_id, current, new):
    """A signed-in person picks a new password. The current one is checked first (with the same lock as signing in).
    Returns verify_login's status: "ok" when it was changed. Every other device is signed out. May raise AuthError."""
    auth.validate_password(new)
    with connect() as con:
        row = con.execute("SELECT email, auth_id FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None or not row["email"]:
        return "wrong"
    if new == current:
        raise AuthError("The new password is the same as the current one.")
    status, uid = verify_login(row["email"], current)
    if status != "ok" or uid != user_id:
        return "wrong" if status == "ok" else status
    if row["auth_id"]:
        auth.change_password(row["email"], current, new)
    else:
        fields = _password_fields(new)
        with connect() as con:
            con.execute("UPDATE users SET password_hash = ?, password_salt = ?, updated_at = ? WHERE id = ?",
                        (fields["password_hash"], fields["password_salt"], _now(), user_id))
    end_sessions(user_id)
    return "ok"


def has_legacy_profiles():
    """Are there profiles from before email sign-in (name + PIN)? The sign-in form then says how to use them."""
    with connect() as con:
        return con.execute("SELECT 1 FROM users WHERE email IS NULL LIMIT 1").fetchone() is not None


def _secret():
    """Server secret for sign-in links. With a hosted database it comes from the database URL, which every server
    of the app shares and which stays out of the database. Otherwise: created once next to the database (data/secret.key)."""
    if database_url():
        return hashlib.sha256(f"nutriplan sign-in links:{database_url()}".encode()).digest()
    path = db_path().parent / "secret.key"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32), encoding="utf-8")
    return bytes.fromhex(path.read_text(encoding="utf-8").strip())


SESSION_DAYS = 7  # a sign-in stops working after this many days (sign in again after a week)


def _session_row(user_id):
    with connect() as con:
        row = con.execute("SELECT email, auth_id, password_hash, pin_hash, session_version FROM users WHERE id = ?",
                          (user_id,)).fetchone()
    stamp = row and (row["password_hash"] or row["auth_id"] or row["pin_hash"])
    return (row, stamp) if stamp else (None, None)


def _sign(user_id, row, stamp, expires):
    message = f"{user_id}:{row['email']}:{stamp}:{row['session_version']}:{expires}"
    return hmac.new(_secret(), message.encode(), hashlib.sha256).hexdigest()[:32]


def session_token(user_id, now=None):
    """Signed value (expiry.signature) kept in the browser's sign-in cookie so a reload keeps you signed in, and so
    nobody can open a profile by just knowing its id. It depends on the account's sign-in details (new ones end old links), on its
    session version (signing out ends every link) and on an expiry date (SESSION_DAYS). None for a profile nobody can
    sign in to."""
    row, stamp = _session_row(user_id)
    if row is None:
        return None
    expires = int((now or time.time()) + SESSION_DAYS * 86400)
    return f"{expires}.{_sign(user_id, row, stamp, expires)}"


def check_token(user_id, token, now=None):
    expires, _, signature = str(token or "").partition(".")
    if not expires.isdigit() or int(expires) < (now or time.time()):
        return False
    row, stamp = _session_row(user_id)
    return bool(row is not None and signature and hmac.compare_digest(_sign(user_id, row, stamp, int(expires)), signature))


def end_sessions(user_id):
    """Sign out everywhere: every sign-in link made so far stops working."""
    with connect() as con:
        con.execute("UPDATE users SET session_version = session_version + 1 WHERE id = ?", (user_id,))


def list_users():
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT id, name FROM users ORDER BY name")]


def get_user(user_id):
    """Profile of a user (sign-in secrets left out)."""
    with connect() as con:
        row = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if not row:
        return None
    hidden = ("password_hash", "password_salt", "pin_hash", "pin_salt", "failed_logins", "locked_until", "auth_id",
              "session_version")
    return {k: row[k] for k in row.keys() if k not in hidden}


# --- plans ---------------------------------------------------------------------------------------------
def save_plan(user_id, plan, targets, prefs, seed=None, taste_vector=None):
    """Store a WeekPlan. Returns the plan id."""
    with connect() as con:
        week = con.execute("SELECT COALESCE(MAX(week_number), 0) + 1 AS week FROM plans WHERE user_id = ?", (user_id,)).fetchone()["week"]
        targets_json = json.dumps({k: v for k, v in asdict(targets).items()})
        prefs_json = json.dumps(prefs.summary())
        blob = None if taste_vector is None else np.asarray(taste_vector, dtype=np.float32).tobytes()
        cur = con.execute(
            "INSERT INTO plans (user_id, week_number, seed, targets_json, prefs_json, taste_vector, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING id", (user_id, week, seed, targets_json, prefs_json, blob, _now()))
        plan_id = cur.fetchone()["id"]
        rows = plan.to_dataframe()
        con.executemany(
            "INSERT INTO plan_items (plan_id, day_index, day, slot, fdc_id, name, grams, calories, protein_g, carbs_g, fat_g) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(plan_id, int(r.day_index), r.day, r.slot, int(r.fdc_id), r.name, float(r.grams), float(r.calories),
              float(r.protein_g), float(r.carbs_g), float(r.fat_g)) for r in rows.itertuples()])
        return plan_id


def answered_meals(items, blocked_ids=()):
    """{(day_index, slot)} of the meals marked Eaten or Skipped that a rebuilt week keeps: those without a food in
    blocked_ids. items: rows with day_index, slot, fdc_id, eaten."""
    blocked, meals = {int(i) for i in blocked_ids}, {}
    for r in items:
        meals.setdefault((int(r["day_index"]), r["slot"]), []).append(r)
    return {m for m, rows in meals.items()
            if all(pd.notna(r["eaten"]) for r in rows) and not any(int(r["fdc_id"]) in blocked for r in rows)}


def plan_unchanged(plan_id, seed):
    """Is this still the week a page was drawn from? Rebuilding a week gives it a new seed, and a finished week is
    closed. A page in another tab must not save foods chosen for the old version: they may hold a new allergy."""
    with connect() as con:
        row = con.execute("SELECT seed, finished FROM plans WHERE id = ?", (plan_id,)).fetchone()
    return row is not None and not row["finished"] and row["seed"] == seed


def replace_plan(plan_id, plan, targets, prefs, seed=None, taste_vector=None, blocked_ids=()):
    """Put a new WeekPlan into an existing (unfinished) plan: same id and week number, new targets, foods and
    answers. Used when the person rebuilds this week (new profile, new weight, new allergies). Only "Finish week"
    starts a new week. Swaps, choices and the rating of the week stay: they are still what the person told us.
    A meal already marked Eaten or Skipped is kept as it is: it already happened, and Progress counts it. Only the
    meals with no answer yet get the new foods. A meal with a food in blocked_ids (a new allergy, or a food the person
    now avoids) is replaced all the same, so it can't stay on the page or the shopping list."""
    with connect() as con:
        # a rebuilt week has a new shopping list, so the old ticks go too
        con.execute("UPDATE plans SET seed = ?, targets_json = ?, prefs_json = ?, taste_vector = ?, shopping_ticked = '[]' WHERE id = ?",
                    (seed, json.dumps(asdict(targets)), json.dumps(prefs.summary()),
                     None if taste_vector is None else np.asarray(taste_vector, dtype=np.float32).tobytes(), plan_id))
        rows = con.execute("SELECT day_index, slot, fdc_id, eaten FROM plan_items WHERE plan_id = ?", (plan_id,)).fetchall()
        answered = answered_meals(rows, blocked_ids)
        con.executemany("DELETE FROM plan_items WHERE plan_id = ? AND day_index = ? AND slot = ?",
                        [(plan_id, d, sl) for d, sl in {(int(r["day_index"]), r["slot"]) for r in rows} - answered])
        con.executemany(
            "INSERT INTO plan_items (plan_id, day_index, day, slot, fdc_id, name, grams, calories, protein_g, carbs_g, fat_g) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(plan_id, int(r.day_index), r.day, r.slot, int(r.fdc_id), r.name, float(r.grams), float(r.calories),
              float(r.protein_g), float(r.carbs_g), float(r.fat_g)) for r in plan.to_dataframe().itertuples()
             if (int(r.day_index), r.slot) not in answered])


def latest_plan(user_id):
    """The user's most recent plan as a dict (with targets, prefs, taste_vector decoded), or None."""
    with connect() as con:
        row = con.execute("SELECT * FROM plans WHERE user_id = ? ORDER BY week_number DESC LIMIT 1", (user_id,)).fetchone()
    if not row:
        return None
    plan = dict(row)
    plan["targets"] = json.loads(plan.pop("targets_json"))
    plan["prefs"] = json.loads(plan.pop("prefs_json"))
    blob = plan.pop("taste_vector")
    plan["taste_vector"] = None if blob is None else np.frombuffer(blob, dtype=np.float32).copy()
    return plan


def list_plans(user_id):
    with connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT id, week_number, created_at, finished FROM plans WHERE user_id = ? ORDER BY week_number", (user_id,))]


def plan_items(plan_id):
    return _read_sql("SELECT * FROM plan_items WHERE plan_id = ? ORDER BY day_index, id", (plan_id,))


def user_history(user_id, finished_only=True):
    """All plan items of a user's weeks, with the week number (input for the feedback loop)."""
    query = ("SELECT pi.*, p.week_number FROM plan_items pi JOIN plans p ON p.id = pi.plan_id WHERE p.user_id = ?"
             + (" AND p.finished = 1" if finished_only else "") + " ORDER BY p.week_number, pi.day_index, pi.id")
    return _read_sql(query, (user_id,))


def set_meal_eaten(plan_id, day_index, slot, eaten):
    """eaten: True / False / None (unanswered). Applies to every item of the meal."""
    value = None if eaten is None else int(bool(eaten))
    with connect() as con:
        con.execute("UPDATE plan_items SET eaten = ? WHERE plan_id = ? AND day_index = ? AND slot = ?",
                    (value, plan_id, day_index, slot))


def skip_unanswered(plan_id):
    """At Finish week, if the person chooses so: every meal with no answer counts as skipped."""
    with connect() as con:
        con.execute("UPDATE plan_items SET eaten = 0 WHERE plan_id = ? AND eaten IS NULL", (plan_id,))


def replace_item(item_id, item):
    """Swap one food of a plan for another (a planner.MealItem). The meal's eaten state is kept and the
    swap is recorded, so next week's plan learns that the replaced food was not wanted. Returns False (and changes
    nothing) if the food is no longer in the plan: the week was rebuilt, or the meal replaced, in another tab."""
    with connect() as con:
        old = con.execute("SELECT plan_id, day_index, slot, fdc_id, name FROM plan_items WHERE id = ?", (item_id,)).fetchone()
        if old is None:
            return False
        con.execute("INSERT INTO swaps (plan_id, day_index, slot, old_fdc_id, old_name, new_fdc_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)", (old["plan_id"], old["day_index"], old["slot"], old["fdc_id"], old["name"],
                                                     int(item.fdc_id), _now()))
        con.execute("UPDATE plan_items SET fdc_id = ?, name = ?, grams = ?, calories = ?, protein_g = ?, carbs_g = ?, "
                    "fat_g = ? WHERE id = ?", (int(item.fdc_id), item.name, float(item.grams), float(item.calories),
                                               float(item.protein_g), float(item.carbs_g), float(item.fat_g), item_id))
    return True


def user_swaps(user_id, finished_only=True):
    """Every swap of a user's weeks, with the week number (input for the feedback loop)."""
    query = ("SELECT s.*, p.week_number FROM swaps s JOIN plans p ON p.id = s.plan_id WHERE p.user_id = ?"
             + (" AND p.finished = 1" if finished_only else "") + " ORDER BY s.id")
    return _read_sql(query, (user_id,))


def replace_meal(plan_id, day_index, day, slot, items):
    """Put a new meal (list of planner.MealItem) in a saved plan. The new meal is not ticked yet."""
    with connect() as con:
        con.execute("DELETE FROM plan_items WHERE plan_id = ? AND day_index = ? AND slot = ?", (plan_id, day_index, slot))
        con.executemany(
            "INSERT INTO plan_items (plan_id, day_index, day, slot, fdc_id, name, grams, calories, protein_g, carbs_g, fat_g) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(plan_id, day_index, day, slot, int(i.fdc_id), i.name, float(i.grams), float(i.calories), float(i.protein_g),
              float(i.carbs_g), float(i.fat_g)) for i in items])


def record_choice(plan_id, day_index, slot, kept, current_foods, new_foods):
    """Remember which version the user kept after "New meal" / "New day". foods: [(fdc_id, name)]."""
    if kept not in ("new", "current"):
        raise ValueError(f"kept must be 'new' or 'current', got {kept!r}")
    as_json = lambda foods: json.dumps([{"fdc_id": int(f), "name": n} for f, n in foods])
    with connect() as con:
        con.execute("INSERT INTO choices (plan_id, day_index, slot, kept, current_foods, new_foods, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)", (plan_id, day_index, slot, kept, as_json(current_foods), as_json(new_foods), _now()))


def user_choices(user_id, finished_only=True):
    """Every kept / not-kept comparison of a user's weeks: week_number, slot, kept, chosen, rejected
    (chosen / rejected = [{fdc_id, name}] of the version kept / not kept)."""
    query = ("SELECT c.*, p.week_number FROM choices c JOIN plans p ON p.id = c.plan_id WHERE p.user_id = ?"
             + (" AND p.finished = 1" if finished_only else "") + " ORDER BY c.id")
    df = _read_sql(query, (user_id,))
    current, new = df["current_foods"].map(json.loads), df["new_foods"].map(json.loads)
    df["chosen"] = [n if k == "new" else c for k, c, n in zip(df["kept"], current, new)]
    df["rejected"] = [c if k == "new" else n for k, c, n in zip(df["kept"], current, new)]
    return df.drop(columns=["current_foods", "new_foods"])


# --- weight tracking (Feature #6) ------------------------------------------------------------------------------
WEIGHT_LIMITS = (30, 300)


def log_weight(user_id, weight_kg, day=None):
    """Save a weight for a day (today by default); a second entry on the same day replaces the first.
    The most recent entry also becomes the profile weight, so next week's targets follow it."""
    weight_kg = float(weight_kg)
    if not WEIGHT_LIMITS[0] <= weight_kg <= WEIGHT_LIMITS[1]:
        raise ValueError(f"Weight must be between {WEIGHT_LIMITS[0]} and {WEIGHT_LIMITS[1]} kg.")
    day = (day or datetime.now().date())
    day = day.isoformat() if hasattr(day, "isoformat") else str(day)
    if day > (datetime.now() + timedelta(days=1)).date().isoformat():  # +1 day: the visitor may be ahead of the server
        raise ValueError("The date can't be in the future.")
    with connect() as con:
        con.execute("INSERT INTO weights (user_id, day, weight_kg, created_at) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (user_id, day) DO UPDATE SET weight_kg = excluded.weight_kg, created_at = excluded.created_at",
                    (user_id, day, weight_kg, _now()))
        latest = con.execute("SELECT weight_kg FROM weights WHERE user_id = ? ORDER BY day DESC LIMIT 1", (user_id,)).fetchone()
        con.execute("UPDATE users SET weight_kg = ?, updated_at = ? WHERE id = ?", (latest["weight_kg"], _now(), user_id))


def weight_history(user_id):
    """All logged weights of a user, oldest first (columns day, weight_kg)."""
    return _read_sql("SELECT day, weight_kg FROM weights WHERE user_id = ? ORDER BY day", (user_id,))


def delete_weight(user_id, day):
    """Remove one entry (a typo); the profile weight goes back to the latest remaining entry."""
    with connect() as con:
        con.execute("DELETE FROM weights WHERE user_id = ? AND day = ?", (user_id, str(day)))
        latest = con.execute("SELECT weight_kg FROM weights WHERE user_id = ? ORDER BY day DESC LIMIT 1", (user_id,)).fetchone()
        if latest:
            con.execute("UPDATE users SET weight_kg = ? WHERE id = ?", (latest["weight_kg"], user_id))


# --- real-user evaluation (Feature #2) --------------------------------------------------------------------------
SURVEY_ANSWERS = ("yes", "maybe", "no")


def save_survey(plan_id, liked, portions, easy, would_use, comment=""):
    """Save (or update) the week's rating. Scores 1-5; would_use yes / maybe / no."""
    for v in (liked, portions, easy):
        if int(v) not in range(1, 6):
            raise ValueError("Ratings must be between 1 and 5.")
    if would_use not in SURVEY_ANSWERS:
        raise ValueError(f"would_use must be one of {SURVEY_ANSWERS}")
    with connect() as con:
        con.execute("INSERT INTO surveys (plan_id, liked, portions, easy, would_use, comment, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (plan_id) DO UPDATE SET liked = excluded.liked, "
                    "portions = excluded.portions, easy = excluded.easy, would_use = excluded.would_use, "
                    "comment = excluded.comment, created_at = excluded.created_at",
                    (plan_id, int(liked), int(portions), int(easy), would_use, (comment or "").strip(), _now()))


def get_survey(plan_id):
    with connect() as con:
        row = con.execute("SELECT * FROM surveys WHERE plan_id = ?", (plan_id,)).fetchone()
        return dict(row) if row else None


def pilot_data():
    """Everything the evaluation needs from real use, without names or profiles:
    (items of finished weeks with user / week, surveys, swaps per plan, choices per plan, weights per user)."""
    items = _read_sql("SELECT p.user_id, p.week_number, pi.day_index, pi.slot, pi.fdc_id, pi.eaten "
                      "FROM plan_items pi JOIN plans p ON p.id = pi.plan_id WHERE p.finished = 1")
    surveys = _read_sql("SELECT s.liked, s.portions, s.easy, s.would_use, s.comment, p.user_id, p.week_number "
                        "FROM surveys s JOIN plans p ON p.id = s.plan_id")
    swaps = _read_sql("SELECT plan_id, COUNT(*) AS n FROM swaps GROUP BY plan_id")
    choices = _read_sql("SELECT plan_id, kept FROM choices")
    weights = _read_sql("SELECT user_id, COUNT(*) AS n FROM weights GROUP BY user_id")
    with connect() as con:
        n_users = con.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"]
        n_plans = con.execute("SELECT COUNT(*) AS n FROM plans").fetchone()["n"]
    return {"users": n_users, "plans": n_plans, "items": items, "surveys": surveys, "swaps": swaps, "choices": choices,
            "weights": weights}


def shopping_ticks(plan_id):
    """Shopping-list items ticked as bought for this plan, kept in the database so they survive closing the page."""
    with connect() as con:
        row = con.execute("SELECT shopping_ticked FROM plans WHERE id = ?", (plan_id,)).fetchone()
    return set(json.loads(row["shopping_ticked"] or "[]")) if row else set()


def set_shopping_tick(plan_id, item, ticked):
    """Tick (or untick) one shopping-list item of a plan."""
    items = shopping_ticks(plan_id)
    items = items | {item} if ticked else items - {item}
    with connect() as con:
        con.execute("UPDATE plans SET shopping_ticked = ? WHERE id = ?", (json.dumps(sorted(items)), plan_id))


def mark_plan_finished(plan_id):
    with connect() as con:
        con.execute("UPDATE plans SET finished = 1 WHERE id = ?", (plan_id,))
