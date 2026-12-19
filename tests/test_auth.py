"""Sign-in through Supabase Auth (src/auth.py), with a stand-in for its web service: no real account is ever made.

The answers copy what Supabase Auth sends back: a session with the user on success, and
{"code": ..., "error_code": ..., "msg": ...} on an error.
"""
import pytest

from src import auth, db
from src.calculator import UserProfile

PASSWORD = "green-plate-7"


class FakeSupabase:
    """Keeps accounts in a dict and answers like Supabase Auth's /signup and /token endpoints."""

    def __init__(self):
        self.users, self.calls, self.down, self.limited = {}, [], False, False

    def post(self, path, body, token=None, method="POST"):
        self.calls.append(path)
        if self.down:
            raise auth.AuthError("The sign-in service can't be reached right now. Please try again in a minute.")
        if self.limited:
            return 429, {"code": 429, "error_code": "over_request_rate_limit", "msg": "Request rate limit reached"}
        if path == "user":  # a new password, with the session of a fresh sign-in
            assert method == "PUT"
            email = next(e for e, (uid, _) in self.users.items() if token == f"token-{uid}")
            self.users[email] = (self.users[email][0], body["password"])
            return 200, {"id": self.users[email][0]}
        email, password = body["email"], body["password"]
        if path == "signup":
            if len(password) < 6:
                return 422, {"code": 422, "error_code": "weak_password", "msg": "Password should be at least 6 characters."}
            if email in self.users:
                return 422, {"code": 422, "error_code": "user_already_exists", "msg": "User already registered"}
            self.users[email] = (f"uuid-{len(self.users) + 1}", password)
        user = self.users.get(email)
        if user is None or user[1] != password:
            return 400, {"code": 400, "error_code": "invalid_credentials", "msg": "Invalid login credentials"}
        return 200, {"access_token": f"token-{user[0]}", "user": {"id": user[0], "email": email}}


@pytest.fixture()
def supabase(tmp_path, monkeypatch):
    monkeypatch.setenv("NUTRI_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co/")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "sb_publishable_test")
    fake = FakeSupabase()
    monkeypatch.setattr(auth, "_post", fake.post)
    db.init_db()
    return fake


def person(name="Mona"):
    return UserProfile(name, 30, "female", 60, 165, 2, "maintain")


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co/")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "legacy-key")              # the older key name works too
    assert auth.settings() == ("https://example.supabase.co", "legacy-key")
    monkeypatch.delenv("SUPABASE_URL")
    assert not auth.uses_supabase()


def test_supabase_database_setting_wins_over_an_old_database_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://neon.example/db")    # still added by the old Neon integration
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://supabase.example/db")
    assert db.database_url() == "postgresql://supabase.example/db"
    monkeypatch.delenv("SUPABASE_DB_URL")
    assert db.database_url() == "postgresql://neon.example/db"


def test_password_with_special_characters_is_encoded(monkeypatch):
    """A pasted password with / ? # @ must not end the address early (the live site once looked for a server
    named after the user)."""
    from psycopg.conninfo import conninfo_to_dict
    host = "aws-1-eu-central-1.pooler.supabase.com"
    for password in ("ab/cd?ef#gh@ij", "plain123", "50%off"):
        monkeypatch.setenv("SUPABASE_DB_URL", f" postgresql://postgres.ref:{password}@{host}:6543/postgres ")
        parts = conninfo_to_dict(db.database_url())
        assert (parts["host"], parts["port"], parts["user"], parts["dbname"]) == (host, "6543", "postgres.ref", "postgres")
        assert parts["password"] == password
    monkeypatch.setenv("SUPABASE_DB_URL", f"postgresql://postgres.ref:ab%2Fcd@{host}:6543/postgres")  # already encoded
    assert conninfo_to_dict(db.database_url())["password"] == "ab/cd"
    monkeypatch.setenv("SUPABASE_DB_URL", f"postgresql://postgres.ref:[Secret123]@{host}:6543/postgres")  # brackets kept
    assert conninfo_to_dict(db.database_url())["password"] == "Secret123"


def test_connection_summary_never_shows_the_password():
    host = "aws-1-eu-central-1.pooler.supabase.com"
    line = db.describe_url(f"postgresql://postgres.ref:Secret123@{host}:6543/postgres")
    assert "Secret123" not in line and "password: 9 characters" in line and f"host={host} port=6543" in line
    assert "placeholder" in db.describe_url(f"postgresql://postgres.ref:[YOUR-PASSWORD]@{host}:6543/postgres")
    assert "brackets" in db.describe_url(f"postgresql://postgres.ref:Se[cret]123@{host}:6543/postgres")
    line = db.describe_url('.venv\\Scripts\\python.exe -c "import psycopg"')   # the wrong thing pasted
    assert "unreadable" in line and "psycopg" not in line


def test_sign_up_keeps_no_password_here(supabase):
    uid = db.create_user(person(), "Mona@Example.com", PASSWORD)
    assert supabase.users == {"mona@example.com": ("uuid-1", PASSWORD)}
    with db.connect() as con:
        row = con.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    assert row["auth_id"] == "uuid-1" and row["password_hash"] is None and row["pin_hash"] is None
    assert db.verify_login("mona@example.com", PASSWORD) == ("ok", uid)
    assert db.verify_login("mona@example.com", "wrong-password") == ("wrong", None)
    assert db.check_token(uid, db.session_token(uid))


def test_wrong_passwords_still_lock_the_account(supabase):
    db.create_user(person(), "mona@example.com", PASSWORD)
    statuses = [db.verify_login("mona@example.com", "wrong-password")[0] for _ in range(db.MAX_FAILED_LOGINS)]
    assert statuses[-1] == "locked"
    calls = len(supabase.calls)
    assert db.verify_login("mona@example.com", PASSWORD) == ("locked", None)
    assert len(supabase.calls) == calls                                # a locked account doesn't even ask Supabase


def test_a_sign_up_whose_profile_was_not_saved_can_finish(supabase):
    supabase.users["mona@example.com"] = ("uuid-9", PASSWORD)          # Supabase has the account, the app has no profile
    assert db.verify_login("mona@example.com", PASSWORD) == ("no_profile", None)
    uid = db.create_user(person(), "mona@example.com", PASSWORD)       # signing up again with the same password works
    assert db.verify_login("mona@example.com", PASSWORD) == ("ok", uid)
    supabase.users["omar@example.com"] = ("uuid-10", "someone-elses")
    with pytest.raises(auth.AuthError, match="already exists"):
        db.create_user(person("Omar"), "omar@example.com", PASSWORD)


def test_supabase_problems_become_plain_messages(supabase):
    with pytest.raises(auth.AuthError, match="at least 8"):           # checked here before asking Supabase
        db.create_user(person(), "mona@example.com", "short")
    supabase.limited = True
    with pytest.raises(auth.AuthError, match="Too many attempts"):
        db.create_user(person(), "mona@example.com", PASSWORD)
    supabase.limited, supabase.down = False, True
    with pytest.raises(auth.AuthError, match="can't be reached"):
        db.create_user(person(), "mona@example.com", PASSWORD)
    assert db.list_users() == []                                       # nothing half-saved


def test_signup_waiting_for_email_confirmation_is_explained(monkeypatch):
    monkeypatch.setattr(auth, "_post", lambda path, body: (200, {"id": "uuid-1", "email": body["email"],
                                                                 "confirmation_sent_at": "now"}))
    with pytest.raises(auth.AuthError, match="confirmed"):
        auth.sign_up("mona@example.com", PASSWORD)
    monkeypatch.setattr(auth, "_post", lambda path, body: (200, {"id": "uuid-1", "identities": []}))
    with pytest.raises(auth.AuthError, match="already exists"):
        auth.sign_up("mona@example.com", PASSWORD)


def test_old_profile_moves_to_supabase(supabase):
    uid = db.save_user(person())                                       # a profile from before emails, with a PIN
    salt = "ab" * 16
    with db.connect() as con:
        con.execute("UPDATE users SET pin_hash = ?, pin_salt = ? WHERE id = ?", (db._hash_secret("4821", salt), salt, uid))
    assert db.verify_login("Mona", "") == ("wrong", None)
    assert db.verify_login("Mona", "4821") == ("needs_email", uid)
    db.set_credentials(uid, "mona@example.com", PASSWORD)
    assert supabase.users["mona@example.com"][0] == db._read_sql("SELECT auth_id FROM users")["auth_id"][0]
    assert db.verify_login("mona@example.com", PASSWORD) == ("ok", uid)


def test_delete_on_this_pc_leaves_supabase_alone(supabase):
    uid = db.create_user(person(), "mona@example.com", PASSWORD)
    db.delete_user(uid)                                                # SQLite: no auth schema to touch
    assert db.get_user(uid) is None


def test_change_password_in_supabase(supabase):
    uid = db.create_user(person(), "mona@example.com", PASSWORD)
    assert db.change_password(uid, "wrong-password", "new-plate-88") == "wrong"
    assert db.change_password(uid, PASSWORD, "new-plate-88") == "ok"
    assert db.verify_login("mona@example.com", "new-plate-88") == ("ok", uid)
    assert db.verify_login("mona@example.com", PASSWORD)[0] == "wrong"
    with db.connect() as con:
        assert con.execute("SELECT password_hash FROM users WHERE id = ?", (uid,)).fetchone()["password_hash"] is None
