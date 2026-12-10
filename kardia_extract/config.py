"""Settings from environment variables (optionally loaded from a .env file)."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass


def load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _b(name, default=False):
    v = os.environ.get(name, "")
    return default if v == "" else v.strip().lower() in ("1", "true", "yes", "on")


def _s(name, default=None):
    v = os.environ.get(name, "")
    return default if v == "" else v


@dataclass
class Settings:
    # mailbox the patients e-mail their Kardia PDFs to
    imap_host: str = None
    imap_port: int = 993
    imap_user: str = None
    imap_password: str = None
    imap_oauth2_token: str = None          # Microsoft 365 / Google OAuth access token (XOAUTH2)
    imap_folder: str = "INBOX"
    imap_processed_folder: str = None      # e.g. "Kardia/Processed" (moved there after success)
    imap_failed_folder: str = None         # e.g. "Kardia/Failed"
    imap_lookback_days: int = 7
    poll_interval_s: int = 120
    # storage
    data_dir: str = "./kardia_data"
    keep_source_pdf: bool = True
    store_identifiers: bool = False        # never write patient name / DOB to results unless enabled
    id_hash_salt: str = None
    # intake rules
    allowed_senders_file: str = None       # CSV: email,patient_id
    max_attachment_mb: float = 20.0
    # optional acknowledgement e-mail to the sender
    ack_email: bool = False
    ack_include_results: bool = False
    smtp_host: str = None
    smtp_port: int = 587
    smtp_user: str = None
    smtp_password: str = None
    smtp_from: str = None
    # optional push of results to the website back-end
    webhook_url: str = None
    webhook_secret: str = None             # HMAC-SHA256 signature in X-Kardia-Signature

    @classmethod
    def from_env(cls, dotenv=".env"):
        load_dotenv(dotenv)
        s = cls(
            imap_host=_s("IMAP_HOST"), imap_port=int(_s("IMAP_PORT", 993)), imap_user=_s("IMAP_USER"),
            imap_password=_s("IMAP_PASSWORD"), imap_oauth2_token=_s("IMAP_OAUTH2_TOKEN"),
            imap_folder=_s("IMAP_FOLDER", "INBOX"), imap_processed_folder=_s("IMAP_PROCESSED_FOLDER"),
            imap_failed_folder=_s("IMAP_FAILED_FOLDER"), imap_lookback_days=int(_s("IMAP_LOOKBACK_DAYS", 7)),
            poll_interval_s=int(_s("POLL_INTERVAL_S", 120)), data_dir=_s("DATA_DIR", "./kardia_data"),
            keep_source_pdf=_b("KEEP_SOURCE_PDF", True), store_identifiers=_b("STORE_IDENTIFIERS", False),
            id_hash_salt=_s("ID_HASH_SALT"), allowed_senders_file=_s("ALLOWED_SENDERS_FILE"),
            max_attachment_mb=float(_s("MAX_ATTACHMENT_MB", 20)), ack_email=_b("ACK_EMAIL", False),
            ack_include_results=_b("ACK_INCLUDE_RESULTS", False), smtp_host=_s("SMTP_HOST"),
            smtp_port=int(_s("SMTP_PORT", 587)), smtp_user=_s("SMTP_USER"), smtp_password=_s("SMTP_PASSWORD"),
            smtp_from=_s("SMTP_FROM"), webhook_url=_s("WEBHOOK_URL"), webhook_secret=_s("WEBHOOK_SECRET"),
        )
        os.makedirs(s.data_dir, exist_ok=True)
        if not s.id_hash_salt:
            p = os.path.join(s.data_dir, ".id_salt")
            if not os.path.exists(p):
                with open(p, "w") as f:
                    f.write(secrets.token_hex(16))
            with open(p) as f:
                s.id_hash_salt = f.read().strip()
        return s
