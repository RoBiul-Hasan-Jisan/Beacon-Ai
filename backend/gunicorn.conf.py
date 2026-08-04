"""
gunicorn.conf.py — production server configuration.

Run:  gunicorn -c gunicorn.conf.py wsgi:app
"""

import multiprocessing
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '5000')}"

# NOTE: the in-memory prediction cache (used by /api/report/<id>.pdf) is
# per-worker. With >1 worker, a PDF request can miss if it lands on a
# different worker than the one that computed the prediction. For a real
# multi-worker production deployment, replace _PREDICTION_CACHE in app.py
# with a shared store (Redis, database) — the interface (_cache_put / dict
# lookup) is intentionally minimal to make that swap easy.
workers = int(os.environ.get("GUNICORN_WORKERS", "1"))
worker_class = "sync"
threads = int(os.environ.get("GUNICORN_THREADS", "4"))

timeout = 60
graceful_timeout = 30
keepalive = 5

accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info").lower()

preload_app = True
