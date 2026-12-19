"""Start-up: pages open without waiting for the AI models, and a model is never loaded twice."""
import os
import subprocess
import sys
import threading
import time

import pytest

from src.config import EMBEDDINGS, PROJECT_ROOT
from src.lazy import load_once, warm_up


def test_two_threads_load_once():
    calls = []

    @load_once
    def model():
        calls.append(1)
        time.sleep(0.2)
        return object()

    assert not model.is_loaded()
    got = []
    threads = [threading.Thread(target=lambda: got.append(model())) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(calls) == 1 and len({id(g) for g in got}) == 1 and model.is_loaded()


def test_failed_warm_up_is_tried_again():
    calls = []

    @load_once
    def model():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("no disk")
        return "ready"

    @load_once
    def other():
        return "other"

    warm_up(model, other, delay=0).join(5)
    assert not model.is_loaded() and other.is_loaded()  # the error stops neither the thread nor a later load
    assert model() == "ready"


@pytest.mark.skipif(not EMBEDDINGS.exists(), reason="run `python -m src.embeddings` first")
def test_first_page_does_not_wait_for_the_models(tmp_path):
    """In a fresh process: the sign-in page is drawn before PyTorch or Transformers is imported."""
    code = ("import sys, src.lazy as lazy\n"
            "seen = []\n"
            "lazy.warm_up = lambda *loaders, **k: seen.append([f.__name__ for f in loaders])\n"
            "from streamlit.testing.v1 import AppTest\n"
            "at = AppTest.from_file('app.py', default_timeout=60).run()\n"
            "assert not at.exception and at.text_input[0].label == 'Email'\n"
            "assert seen == [['load_ner', 'load_model']], seen\n"
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules\n")
    env = {k: v for k, v in os.environ.items() if k not in ("SUPABASE_DB_URL", "SUPABASE_URL", "DATABASE_URL")}
    env["NUTRI_DB_PATH"] = str(tmp_path / "start.db")
    done = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
