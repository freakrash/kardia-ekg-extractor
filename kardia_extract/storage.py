"""SQLite store: one row per processed PDF, plus a ledger of handled e-mails."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  record_id TEXT, received_at TEXT, sender TEXT, patient_id TEXT, patient_ref TEXT,
  message_key TEXT, attachment_name TEXT, pdf_sha256 TEXT UNIQUE, status TEXT, error TEXT,
  recorded_at TEXT, kardia_determination TEXT, kardia_hr_bpm REAL, stated_duration_s REAL,
  recovered_duration_s REAL, extraction TEXT,
  hr_mean_bpm REAL, hr_first30s_bpm REAL, sdnn_ms REAL, rmssd_ms REAL, pnn50_pct REAL, excluded_rr_pct REAL,
  qt_ms REAL, qtcf_ms REAL, qtcb_ms REAL, t_amp_mv REAL, flags TEXT, result_json TEXT, output_dir TEXT
);
CREATE TABLE IF NOT EXISTS messages (
  message_key TEXT PRIMARY KEY, sender TEXT, subject TEXT, handled_at TEXT, status TEXT, detail TEXT
);
"""


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        self.db.commit()

    def message_seen(self, key):
        return self.db.execute("SELECT 1 FROM messages WHERE message_key=?", (key,)).fetchone() is not None

    def mark_message(self, key, sender, subject, status, detail=""):
        self.db.execute("INSERT OR REPLACE INTO messages VALUES (?,?,?,?,?,?)",
                        (key, sender, subject, dt.datetime.now(dt.timezone.utc).isoformat(), status, detail))
        self.db.commit()

    def pdf_known(self, sha):
        r = self.db.execute("SELECT record_id FROM recordings WHERE pdf_sha256=? AND status='processed'", (sha,)).fetchone()
        return r[0] if r else None

    def add(self, summary, result, sender=None, message_key=None, attachment=None, error=None, output_dir=None):
        kr = (result or {}).get("kardia_report") or {}
        self.db.execute(
            """INSERT OR REPLACE INTO recordings (record_id, received_at, sender, patient_id, patient_ref,
               message_key, attachment_name, pdf_sha256, status, error, recorded_at, kardia_determination,
               kardia_hr_bpm, stated_duration_s, recovered_duration_s, extraction, hr_mean_bpm, hr_first30s_bpm,
               sdnn_ms, rmssd_ms, pnn50_pct, excluded_rr_pct, qt_ms, qtcf_ms, qtcb_ms, t_amp_mv, flags,
               result_json, output_dir) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (summary.get("record_id"), dt.datetime.now(dt.timezone.utc).isoformat(), sender,
             (result or {}).get("patient_id"), (result or {}).get("patient_ref"), message_key, attachment,
             ((result or {}).get("source") or {}).get("sha256"), summary.get("status") or ("failed" if error else None),
             error, kr.get("recorded_at_from_filename") or kr.get("recorded_at_text"),
             summary.get("kardia_determination"), summary.get("kardia_hr_bpm"), summary.get("stated_duration_s"),
             summary.get("recovered_duration_s"), summary.get("extraction"), summary.get("hr_mean_bpm"),
             summary.get("hr_first30s_bpm"), summary.get("sdnn_ms"), summary.get("rmssd_ms"),
             summary.get("pnn50_pct"), summary.get("excluded_rr_pct"), summary.get("qt_ms"),
             summary.get("qtcf_ms"), summary.get("qtcb_ms"), summary.get("t_amp_mv"), summary.get("flags"),
             json.dumps(result) if result else None, output_dir))
        self.db.commit()
