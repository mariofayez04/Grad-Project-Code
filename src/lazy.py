"""AI models that load once, when first needed or in the background.

Importing PyTorch and Transformers takes far longer than everything else the app does at start-up, so no page waits
for it: app.py starts warm_up() in a thread after the first page is drawn. Anything that needs a model before it is
ready waits for that same load.
"""
import sys
import threading
import time
from functools import lru_cache, wraps

# One lock for all models: lru_cache alone lets two threads that arrive together load the same model twice.
_LOCK = threading.RLock()


def load_once(fn):
    """Like lru_cache(maxsize=1) for a function without arguments, but safe with threads. A failed load is not
    remembered, so the next call tries again."""
    cached = lru_cache(maxsize=1)(fn)

    @wraps(fn)
    def wrapper():
        with _LOCK:
            return cached()

    wrapper.is_loaded = lambda: cached.cache_info().currsize > 0
    wrapper.cache_clear = cached.cache_clear
    return wrapper


def warm_up(*loaders, delay=0.5):
    """Run the loaders one after the other in a background thread. The short delay lets the page reach the browser
    first. An error is only logged: the model is loaded again when it is needed."""
    def run():
        time.sleep(delay)
        for load in loaders:
            try:
                load()
            except Exception as e:
                print(f"NutriPlan: {load.__name__} failed in the background ({type(e).__name__})", file=sys.stderr, flush=True)
    thread = threading.Thread(target=run, name="nutriplan-warm-up", daemon=True)
    thread.start()
    return thread
