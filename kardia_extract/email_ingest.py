"""IMAP intake for PDFs sent from the Kardia app ("Email to provider").

Any IMAP mailbox works (Gmail/Workspace app password, M365 OAuth2 token, host
mail). Messages are handled once (Message-ID ledger), PDFs once (SHA-256).
Mail is flagged/moved, never deleted.
"""
from __future__ import annotations

import csv
import datetime as dt
import email
import email.policy
import hashlib
import hmac
import imaplib
import json
import logging
import os
import shutil
import smtplib
import tempfile
import time
import urllib.request
from email.message import EmailMessage
from email.utils import parseaddr

from .pipeline import process_pdf, summary_row
from .storage import Store

log = logging.getLogger("kardia_extract.email")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def extract_pdfs(msg, max_bytes):
    """Return [(filename, bytes)] for every PDF in the message, incl. forwarded/inline ones."""
    found = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        ctype = (part.get_content_type() or "").lower()
        name = part.get_filename() or ""
        if ctype == "application/pdf" or name.lower().endswith(".pdf") or \
                (ctype == "application/octet-stream" and name.lower().endswith(".pdf")):
            data = part.get_payload(decode=True) or b""
            if not data.startswith(b"%PDF"):
                continue
            if len(data) > max_bytes:
                log.warning("attachment %s too large (%d bytes) - skipped", name, len(data))
                continue
            safe = os.path.basename(name) or "kardia.pdf"
            found.append((safe, data))
    return found


def load_allowlist(path):
    """CSV with header email,patient_id. Returns {email: patient_id} or None if not configured."""
    if not path:
        return None
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            e = (row.get("email") or "").strip().lower()
            if e:
                out[e] = (row.get("patient_id") or "").strip() or None
    return out


def message_key(msg, raw):
    mid = (msg.get("Message-ID") or "").strip()
    return mid if mid else "sha256:" + hashlib.sha256(raw).hexdigest()


def handle_message(raw, settings, store, results_dir=None):
    """Process one raw RFC822 message. Returns a status dict."""
    msg = email.message_from_bytes(raw, policy=email.policy.default)
    key = message_key(msg, raw)
    sender = parseaddr(msg.get("From", ""))[1].lower()
    subject = str(msg.get("Subject", ""))
    if store.message_seen(key):
        return {"status": "already_handled", "message_key": key}
    allow = load_allowlist(settings.allowed_senders_file)
    if allow is not None and sender not in allow:
        store.mark_message(key, sender, subject, "rejected_sender")
        log.warning("message from unregistered sender %s rejected", sender)
        return {"status": "rejected_sender", "sender": sender, "message_key": key}
    patient_id = allow.get(sender) if allow else None
    pdfs = extract_pdfs(msg, int(settings.max_attachment_mb * 1024 * 1024))
    if not pdfs:
        store.mark_message(key, sender, subject, "no_pdf")
        return {"status": "no_pdf", "sender": sender, "message_key": key}

    results_dir = results_dir or os.path.join(settings.data_dir, "results")
    out = {"status": "processed", "sender": sender, "message_key": key, "records": []}
    for fname, data in pdfs:
        sha = hashlib.sha256(data).hexdigest()
        known = store.pdf_known(sha)
        if known:
            out["records"].append({"file": fname, "status": "duplicate", "record_id": known})
            continue
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, fname)
            with open(p, "wb") as f:
                f.write(data)
            try:
                res = process_pdf(p, out_dir=results_dir, filename=fname, patient_id=patient_id,
                                  salt=settings.id_hash_salt or "", store_identifiers=settings.store_identifiers,
                                  extra={"received": {"via": "email", "message_key": key,
                                                      "received_at": dt.datetime.now(dt.timezone.utc).isoformat()}})
                rec_dir = os.path.join(results_dir, res["record_id"])
                if settings.keep_source_pdf and os.path.isdir(rec_dir):
                    shutil.copy(p, os.path.join(rec_dir, "source.pdf"))
                summ = summary_row(res)
                store.add(summ, res, sender=sender, message_key=key, attachment=fname, output_dir=rec_dir)
                out["records"].append(summ)
                if settings.webhook_url:
                    post_webhook(settings, res)
            except Exception as e:  # keep the poller alive; record the failure
                log.exception("processing %s failed", fname)
                store.add({"record_id": None, "status": "failed"}, {"source": {"sha256": sha}},
                          sender=sender, message_key=key, attachment=fname, error=repr(e))
                out["records"].append({"file": fname, "status": "failed", "error": repr(e)})
                out["status"] = "partial_failure"
    store.mark_message(key, sender, subject, out["status"], json.dumps([r.get("record_id") for r in out["records"]]))
    if settings.ack_email and settings.smtp_host:
        try:
            send_ack(settings, sender, subject, out)
        except Exception:
            log.exception("acknowledgement e-mail failed")
    return out


def ack_text(out, include_results):
    lines = ["Thank you - your EKG recording was received and processed.",
             "Your care team will review it. This e-mail is an automatic receipt, not a medical opinion.", ""]
    if include_results:
        for r in out["records"]:
            if r.get("status") == "processed":
                lines.append(f"Recording {r.get('record_id')}: average heart rate {r.get('hr_mean_bpm')} bpm")
    lines.append("If you feel unwell, contact your doctor or emergency services - do not wait for a reply.")
    return "\n".join(lines)


def send_ack(settings, to_addr, subject, out):
    m = EmailMessage()
    m["From"] = settings.smtp_from or settings.smtp_user
    m["To"] = to_addr
    m["Subject"] = "Re: " + (subject or "EKG recording") + " - received"
    m.set_content(ack_text(out, settings.ack_include_results))
    if settings.smtp_port == 465:
        s = smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=30)
    else:
        s = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30)
        s.starttls()
    with s:
        if settings.smtp_user:
            s.login(settings.smtp_user, settings.smtp_password)
        s.send_message(m)


def post_webhook(settings, result):
    body = json.dumps(result).encode()
    req = urllib.request.Request(settings.webhook_url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    if settings.webhook_secret:
        sig = hmac.new(settings.webhook_secret.encode(), body, hashlib.sha256).hexdigest()
        req.add_header("X-Kardia-Signature", "sha256=" + sig)
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.status


# ----------------------------------------------------------------------------
# IMAP
# ----------------------------------------------------------------------------

class ImapPoller:
    def __init__(self, settings, store=None, imap_factory=None):
        self.s = settings
        self.store = store or Store(os.path.join(settings.data_dir, "kardia.sqlite"))
        self.imap_factory = imap_factory or (lambda: imaplib.IMAP4_SSL(settings.imap_host, settings.imap_port))

    def _connect(self):
        c = self.imap_factory()
        if self.s.imap_oauth2_token:
            auth = f"user={self.s.imap_user}\x01auth=Bearer {self.s.imap_oauth2_token}\x01\x01".encode()
            c.authenticate("XOAUTH2", lambda _: auth)
        else:
            c.login(self.s.imap_user, self.s.imap_password)
        return c

    def _move(self, c, uid, folder):
        if not folder:
            return
        try:
            c.create(folder)
        except Exception:
            pass
        caps = getattr(c, "capabilities", ()) or ()
        if "MOVE" in caps:
            c.uid("MOVE", uid, folder)
        else:  # copy and flag; nothing is expunged by this program
            c.uid("COPY", uid, folder)
            c.uid("STORE", uid, "+FLAGS", "(\\Deleted)")

    def poll_once(self):
        c = self._connect()
        handled = []
        try:
            c.select(self.s.imap_folder)
            d = dt.date.today() - dt.timedelta(days=self.s.imap_lookback_days)
            since = f"{d.day:02d}-{MONTHS[d.month - 1]}-{d.year}"
            typ, data = c.uid("SEARCH", None, "SINCE", since)
            uids = (data[0] or b"").split() if typ == "OK" else []
            for uid in uids:
                typ, msgdata = c.uid("FETCH", uid, "(BODY.PEEK[])")
                if typ != "OK" or not msgdata or not isinstance(msgdata[0], tuple):
                    continue
                raw = msgdata[0][1]
                res = handle_message(raw, self.s, self.store)
                if res["status"] == "already_handled":
                    continue
                handled.append(res)
                c.uid("STORE", uid, "+FLAGS", "(\\Seen)")
                if res["status"] == "processed":
                    self._move(c, uid, self.s.imap_processed_folder)
                elif res["status"] in ("partial_failure", "rejected_sender"):
                    self._move(c, uid, self.s.imap_failed_folder)
        finally:
            try:
                c.logout()
            except Exception:
                pass
        return handled

    def run_forever(self):
        log.info("polling %s every %ss", self.s.imap_host, self.s.poll_interval_s)
        while True:
            try:
                for r in self.poll_once():
                    log.info("handled message %s -> %s", r.get("message_key"), r.get("status"))
            except Exception:
                log.exception("poll failed; retrying")
            time.sleep(self.s.poll_interval_s)
