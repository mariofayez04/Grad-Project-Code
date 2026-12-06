"""TEST_DATABASE_URL=postgresql://... runs the tests on Postgres instead of SQLite.
Use a throwaway database: every test wipes it. Never point it at the live Supabase project.
Sign-in always uses the password check on this PC: the tests never create Supabase accounts (tests/test_auth.py
checks the Supabase side with a stand-in for its web service)."""
import os

import pytest

from src import db


@pytest.fixture(autouse=True)
def postgres_instead_of_sqlite(monkeypatch):
    for setting in ("SUPABASE_DB_URL", "SUPABASE_URL", "SUPABASE_PUBLISHABLE_KEY", "SUPABASE_ANON_KEY"):
        monkeypatch.delenv(setting, raising=False)                  # the live Supabase project is never touched
    url = os.environ.get("TEST_DATABASE_URL")
    if url:
        monkeypatch.setenv("DATABASE_URL", url)
        with db.connect() as con:
            con.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
