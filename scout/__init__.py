"""Codex Scout — pipeline for SEAPF policy discovery, extraction and review.

Stages communicate through the database and plain data objects only.
Only scout/db.py may import sqlite3.
"""

__version__ = "0.1.0"