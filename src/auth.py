"""Signing in with an email address and a password.

Two ways to check a password, with the same sign-in form:
  Supabase Auth  when the settings SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY are set (the live site). Supabase keeps
                 the password; the app only stores the Supabase user id (users.auth_id).
  On this PC     without them (local runs and the tests): a salted PBKDF2-SHA256 hash in the app's own database
                 (src/db.py), so nothing needs the internet.

The publishable key is meant to be public: it only lets the app ask Supabase Auth to sign people up and in.
The Supabase project must have "Confirm email" switched off: on the free plan Supabase only sends emails to the
project's own team, so nobody else could confirm their address.
"""
import json
import os
import re
import urllib.error
import urllib.request

MIN_PASSWORD = 8
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
TIMEOUT_S = 15


class AuthError(ValueError):
    """Something the person should be told; str() is the message for the page."""


def normalize_email(email):
    return (email or "").strip().lower()


def validate_email(email):
    if not EMAIL_RE.match(normalize_email(email)):
        raise AuthError("Please enter a valid email address.")


def validate_password(password):
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"The password must be at least {MIN_PASSWORD} characters.")


def settings():
    """(project URL, publishable key) of Supabase Auth, or None to check passwords on this PC."""
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = (os.environ.get("SUPABASE_PUBLISHABLE_KEY") or os.environ.get("SUPABASE_ANON_KEY") or "").strip()
    return (url, key) if url and key else None


def uses_supabase():
    return settings() is not None


def _post(path, body, token=None, method="POST"):
    """POST to Supabase Auth. Returns (HTTP status, JSON body). Network problems raise AuthError."""
    url, key = settings()
    request = urllib.request.Request(f"{url}/auth/v1/{path}", data=json.dumps(body).encode(), method=method,
                                     headers={"apikey": key, "Content-Type": "application/json"}
                                     | ({"Authorization": f"Bearer {token}"} if token else {}))
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise AuthError("The sign-in service can't be reached right now. Please try again in a minute.") from e


def _code(data):
    return str(data.get("error_code") or data.get("error") or "")


def _fail(status, data):
    """Turn a Supabase Auth error into a message for the page."""
    code = _code(data)
    if status == 429 or code.startswith("over_"):
        raise AuthError("Too many attempts. Please wait a few minutes and try again.")
    if code == "weak_password":
        raise AuthError("This password is too easy to guess. Please choose a longer one.")
    if code in ("email_address_invalid", "validation_failed", "email_address_not_authorized"):
        raise AuthError("Please enter a valid email address.")
    if code in ("signup_disabled", "email_provider_disabled"):
        raise AuthError("New accounts are switched off at the moment.")
    if code == "email_not_confirmed":
        raise AuthError("This email address hasn't been confirmed yet.")
    message = data.get("msg") or data.get("message") or data.get("error_description") or f"error {status}"
    raise AuthError(f"Signing in didn't work ({message}). Please try again.")


def sign_in(email, password):
    """Supabase user id if the email and password are right, None if they are not."""
    status, data = _post("token?grant_type=password", {"email": normalize_email(email), "password": password or ""})
    if status == 200 and (data.get("user") or {}).get("id"):
        return data["user"]["id"]
    if _code(data) in ("invalid_credentials", "invalid_grant") or (status == 400 and not _code(data)):
        return None
    _fail(status, data)


def change_password(email, current, new):
    """Set a new password in Supabase Auth, with the session a fresh sign-in gives."""
    status, data = _post("token?grant_type=password", {"email": normalize_email(email), "password": current})
    if status != 200 or not data.get("access_token"):
        _fail(status, data)
    status, data = _post("user", {"password": new}, token=data["access_token"], method="PUT")
    if status != 200:
        if _code(data) == "same_password":
            raise AuthError("The new password is the same as the current one.")
        _fail(status, data)


def sign_up(email, password):
    """Create a Supabase Auth user and return its id. If the email already has an account with this same password
    (an earlier sign-up whose profile wasn't saved), that account is used."""
    email = normalize_email(email)
    status, data = _post("signup", {"email": email, "password": password})
    if status == 200:
        user = data.get("user") or data
        if data.get("access_token") and user.get("id"):
            return user["id"]
        if user.get("identities") == []:  # Supabase's answer for a taken email while confirmation is on
            raise AuthError("An account with this email already exists. Sign in instead.")
        raise AuthError("Your account was made but needs its email address confirmed before you can sign in. "
                        "Please tell the site owner.")
    if _code(data) in ("user_already_exists", "email_exists"):
        existing = sign_in(email, password)
        if existing:
            return existing
        raise AuthError("An account with this email already exists. Sign in instead.")
    _fail(status, data)
