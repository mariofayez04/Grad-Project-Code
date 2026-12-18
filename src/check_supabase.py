"""Read-only health check of the hosted database (Supabase Postgres).

    python -m src.check_supabase

Reads SUPABASE_DB_URL (or DATABASE_URL) like the app does. The connection is opened read-only, so nothing can be
written, and no personal data is printed: only counts, table and column names, and yes / no answers.
Exit code 0 if every check passes, 1 if one fails.
"""
import re
import sys

import psycopg

from src import db

TEST_EMAIL = r"@(example\.(com|org|net|test)|test\.local)$|\.test$"


def expected_columns():
    """{table: {column, ...}} from the app's SCHEMA and MIGRATIONS (what a fully set-up database has)."""
    cols = {}
    for table, body in re.findall(r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\n\);", db.SCHEMA, re.S):
        cols[table] = {line.split()[0] for line in body.strip().splitlines()
                       if line.strip() and not line.strip().upper().startswith(("PRIMARY", "UNIQUE", "FOREIGN", "--"))}
    for table, extra in db.MIGRATIONS.items():
        cols.setdefault(table, set()).update(extra)
    return cols


def main():
    url = db.database_url()
    if not url:
        print("SUPABASE_DB_URL (or DATABASE_URL) is not set in this terminal.")
        return 1
    print("Database:", db.describe_url(url))
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))

    with psycopg.connect(url, options="-c default_transaction_read_only=on", connect_timeout=15) as con:
        cur = con.cursor()
        cur.execute("SHOW transaction_read_only")
        check("Connection is read-only", cur.fetchone()[0] == "on")
        cur.execute("SELECT current_setting('server_version')")
        print("  Postgres", cur.fetchone()[0])

        cur.execute("SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'public'")
        have = {}
        for t, c in cur.fetchall():
            have.setdefault(t, set()).add(c)
        for table, cols in expected_columns().items():
            missing = sorted(cols - have.get(table, set()))
            check(f"Table {table} and its columns", table in have and not missing,
                  "missing table" if table not in have else (f"missing {', '.join(missing)}" if missing else ""))

        cur.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
        indexes = {r[0] for r in cur.fetchall()}
        wanted = {re.search(r"EXISTS (\w+)", s).group(1) for s in db.INDEXES}
        check("Indexes", wanted <= indexes, ", ".join(sorted(wanted - indexes)) and f"missing {', '.join(sorted(wanted - indexes))}")

        cur.execute("SELECT relname, relrowsecurity FROM pg_class WHERE relnamespace = 'public'::regnamespace "
                    "AND relkind = 'r'")
        rls = dict(cur.fetchall())
        open_tables = [t for t in db.TABLES if not rls.get(t)]
        check("Row level security on every table (closes the public Data API)", not open_tables,
              f"off on {', '.join(open_tables)}" if open_tables else "")
        cur.execute("SELECT rolname FROM pg_roles WHERE rolname IN ('anon', 'authenticated')")
        roles = [r[0] for r in cur.fetchall()]
        granted = []
        for role in roles:
            for t in db.TABLES:
                cur.execute("SELECT has_table_privilege(%s, %s, 'SELECT')", (role, f"public.{t}"))
                if cur.fetchone()[0]:
                    granted.append(f"{role}:{t}")
        check("Public roles can't read the tables", not granted, ", ".join(granted))

        counts = {}
        for t in db.TABLES:
            cur.execute(f"SELECT count(*) FROM {t}")
            counts[t] = cur.fetchone()[0]
        print("  Rows:", ", ".join(f"{t} {n}" for t, n in counts.items()))

        cur.execute("SELECT count(*) FROM plan_items pi LEFT JOIN plans p ON p.id = pi.plan_id WHERE p.id IS NULL")
        check("No meal rows without a plan", cur.fetchone()[0] == 0)
        cur.execute("SELECT count(*) FROM plans p LEFT JOIN users u ON u.id = p.user_id WHERE u.id IS NULL")
        check("No plans without a user", cur.fetchone()[0] == 0)
        cur.execute("SELECT count(*) FROM (SELECT user_id FROM plans WHERE finished = 0 GROUP BY user_id "
                    "HAVING count(*) > 1) x")
        check("At most one unfinished week per user", cur.fetchone()[0] == 0)
        cur.execute("SELECT count(*) FROM users WHERE email IS NOT NULL AND auth_id IS NULL AND password_hash IS NULL")
        check("Every email account can sign in (Supabase Auth or a password)", cur.fetchone()[0] == 0)
        cur.execute("SELECT count(*) FROM users WHERE email ~* %s", (TEST_EMAIL,))
        n = cur.fetchone()[0]
        check("No test accounts left (example.com, .test ...)", n == 0, f"{n} found" if n else "")
        if "shopping_ticked" in have.get("plans", set()):  # a missing column is already reported above
            cur.execute("SELECT count(*) FROM plans WHERE shopping_ticked IS NULL OR shopping_ticked NOT LIKE '[%%'")
            check("Saved shopping ticks are valid lists", cur.fetchone()[0] == 0)

    print(f"{sum(results)} of {len(results)} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
