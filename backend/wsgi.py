"""
wsgi.py — WSGI entry point for production servers (gunicorn, uwsgi).

Usage:
    gunicorn -c gunicorn.conf.py wsgi:app
"""

from app import app  # noqa: F401
