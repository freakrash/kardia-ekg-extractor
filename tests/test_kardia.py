"""Run with:  python -m unittest discover -s tests -v   (no pytest needed)"""
import hashlib
import hmac
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kardia_extract.config import Settings
from kardia_extract.ecg_analysis import analyze, classify_rr, hrv_time_domain, qtc_values
from kardia_extract.email_ingest import ImapPoller, extract_pdfs, handle_message
from kardia_extract.pdf_parser import parse_metadata, read_kardia_pdf
from kardia_extract.pipeline import process_pdf
from kardia_extract.storage import Store
from kardia_extract.synthetic import kardia_email, kardia_pdf, six_lead, synth_ecg


def _settings(td, **kw):
    s = Settings.from_env(dotenv=os.path.join(td, "no.env"))
    s.data_dir = os.path.join(td, "data")
    os.makedirs(s.data_dir, exist_ok=True)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


class TestFormulas(unittest.TestCase):
    def test_qtc(self):
        q = qtc_values(400.0, 1000.0)  # HR 60: all corrections equal QT
        for v in q.values():
            self.assertAlmostEqual(v, 400.0, places=6)
        q = qtc_values(360.0, 750.0)   # HR 80
        self.assertAlmostEqual(q["bazett"], 360 / np.sqrt(0.75), places=6)
        self.assertAlmostEqual(q["fridericia"], 360 / 0.75 ** (1 / 3), places=6)
        self.assertAlmostEqual(q["framingham"], 360 + 154 * 0.25, places=6)
        self.assertAlmostEqual(q["hodges"], 360 + 1.75 * 20, places=6)

    def test_nn_rule_excludes_pvc_pair(self):
        rr = np.array([800, 810, 790, 500, 1100, 800, 805, 795, 810, 800], float)
        v = classify_rr(rr)
        self.assertFalse(v[3])
        self.assertFalse(v[4])
        self.assertTrue(v[[0, 1, 2, 5, 6, 7, 8, 9]].all())
        h = hrv_time_domain(rr, v)
        self.assertEqual(h["n_successive_pairs"], 6)


class TestAnalysisAccuracy(unittest.TestCase):
    def _run(self, **kw):
        x, tr = synth_ecg(seed=21, **kw)
        t = np.arange(len(x)) / 300.0
        t5 = np.arange(0, t[-1], 1 / 500.0)
        return analyze(np.interp(t5, t, x), 500.0), tr

    def test_sinus(self):
        a, tr = self._run()
        self.assertAlmostEqual(a["heart_rate"]["mean_bpm"], tr.hr_mean, delta=0.5)
        self.assertAlmostEqual(a["hrv"]["rmssd_ms"], tr.rmssd, delta=2)
        self.assertAlmostEqual(a["hrv"]["sdnn_ms"], tr.sdnn, delta=2)
        tq = tr.qt_median_ms / (tr.rr_for_qt_ms / 1000) ** (1 / 3)
        self.assertAlmostEqual(a["qt"]["qtc_ms"]["fridericia"], tq, delta=15)

    def test_flat_t_flagged(self):
        a, _ = self._run(t_amp=0.05)
        self.assertIn("low_t_wave_amplitude", a["qt"]["flags"])

    def test_af_flagged(self):
        a, _ = self._run(af=True, hr=100)
        self.assertIn("irregular_rhythm_or_frequent_ectopy", a["flags"])

    def test_frequency_domain_only_when_long(self):
        a, _ = self._run(duration_s=30)
        self.assertIsNone(a["hrv"]["frequency_domain"])
        b, _ = self._run(duration_s=300)
        self.assertGreater(b["hrv"]["frequency_domain"]["hf_ms2"], 0)


class TestParser(unittest.TestCase):
    def test_metadata_variants(self):
        m, ident = parse_metadata(["Kardia Prepared for Jane Q Public  DOB: 03/04/1961  65 yrs\n"
                                   "Recorded: Aug 17, 2026 at 3:42 PM  Duration: 1 min 21 s\n"
                                   "Heart Rate: 105 BPM  Atrial Fibrillation\nKardiaMobile  25mm/s 10mm/mV"],
                                  filename="ecg-20260817-154201.pdf")
        self.assertEqual(m["duration_s"], 81)
        self.assertEqual(m["heart_rate_bpm"], 105)
        self.assertEqual(m["determination"], "Atrial Fibrillation")
        self.assertEqual(m["recorded_at_from_filename"], "2026-08-17T15:42:01")
        self.assertEqual(ident["name"], "Jane Q Public")
        self.assertEqual(ident["dob"], "03/04/1961")
        m2, _ = parse_metadata(["Kardia  Duration: 19s  Heart Rate: -- BPM  Too Short"])
        self.assertEqual(m2["duration_s"], 19)
        self.assertIsNone(m2["heart_rate_bpm"])
        self.assertEqual(m2["determination"], "Too Short")

    def test_six_lead_grouping(self):
        with tempfile.TemporaryDirectory() as td:
            xi, _ = synth_ecg(duration_s=24, seed=3)
            xii, _ = synth_ecg(duration_s=24, seed=3, r_amp=1.3)
            p = os.path.join(td, "6l.pdf")
            kardia_pdf(p, None, leads=six_lead(xi, xii), meta={"device": "KardiaMobile 6L", "hr_txt": "72"})
            rec = read_kardia_pdf(p)
            self.assertEqual(sorted(rec.leads), sorted(["I", "II", "III", "aVR", "aVL", "aVF"]))
            self.assertAlmostEqual(rec.leads["II"].t[-1], 24.0, delta=0.05)

    def test_identifiers_not_in_output(self):
        with tempfile.TemporaryDirectory() as td:
            x, _ = synth_ecg(seed=2)
            p = os.path.join(td, "a.pdf")
            kardia_pdf(p, x, meta={"name": "Jane Q Public", "dob": "03/04/1961", "hr_txt": "72"})
            res = process_pdf(p, out_dir=td, salt="x")
            blob = json.dumps(res)
            self.assertNotIn("Jane", blob)
            self.assertNotIn("1961", blob)
            self.assertIsNotNone(res["patient_ref"])
            self.assertTrue(os.path.exists(os.path.join(td, res["record_id"], "qa_plot.png")))


class TestEndToEndPDF(unittest.TestCase):
    """Synthetic Kardia-layout PDF -> full pipeline -> compare with ground truth."""

    def _check(self, res, tr, qtc_tol=20.0):
        a = res["analysis"]
        self.assertAlmostEqual(a["heart_rate"]["mean_bpm"], tr.hr_mean, delta=1.0)
        self.assertAlmostEqual(a["hrv"]["rmssd_ms"], tr.rmssd, delta=3.0)
        self.assertAlmostEqual(a["hrv"]["sdnn_ms"], tr.sdnn, delta=3.0)
        tq = tr.qt_median_ms / (tr.rr_for_qt_ms / 1000) ** (1 / 3)
        self.assertAlmostEqual(a["qt"]["qtc_ms"]["fridericia"], tq, delta=qtc_tol)

    def test_vector_5min_with_pvcs(self):
        with tempfile.TemporaryDirectory() as td:
            x, tr = synth_ecg(seed=3, duration_s=300, pvc_every=9)
            p = kardia_pdf(os.path.join(td, "a.pdf"), x, meta={"hr_txt": "72"})
            res = process_pdf(p, out_dir=None)
            self.assertEqual(res["source"]["extraction"], "vector")
            self.assertAlmostEqual(res["source"]["calibration"]["recovered_duration_s"], 300, delta=1.0)
            self._check(res, tr)

    def test_raster_fallback(self):
        from kardia_extract.synthetic import rasterize_pdf
        with tempfile.TemporaryDirectory() as td:
            x, tr = synth_ecg(seed=4, duration_s=30)
            p = kardia_pdf(os.path.join(td, "v.pdf"), x, meta={"hr_txt": "72"})
            r = rasterize_pdf(p, os.path.join(td, "r.pdf"))
            res = process_pdf(r, out_dir=None)
            self.assertEqual(res["source"]["extraction"], "raster")
            self._check(res, tr)

    def test_summary_page_duplicate_strip_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            x, tr = synth_ecg(seed=5, duration_s=60)
            p = kardia_pdf(os.path.join(td, "s.pdf"), x, meta={"hr_txt": "72"}, summary_strip=True)
            res = process_pdf(p, out_dir=None)
            self.assertAlmostEqual(res["source"]["calibration"]["recovered_duration_s"], 60, delta=1.0)
            self.assertTrue(any("repeats the start" in w for w in res["warnings"]))
            self._check(res, tr)

    def test_calibration_pulse_removed(self):
        with tempfile.TemporaryDirectory() as td:
            x, tr = synth_ecg(seed=6, duration_s=60)
            p = kardia_pdf(os.path.join(td, "c.pdf"), x, meta={"hr_txt": "72"}, cal_pulse=True)
            res = process_pdf(p, out_dir=None)
            self._check(res, tr)

    def test_high_hr_flag(self):
        x, tr = synth_ecg(seed=7, hr=140, duration_s=60)
        t = np.arange(len(x)) / 300.0
        a = analyze(np.interp(np.arange(0, t[-1], 1 / 500.0), t, x), 500.0)
        self.assertIn("high_heart_rate_qt_less_reliable", a["qt"]["flags"])

    def test_minute_rounded_duration_not_refitted(self):
        # New 5-page Kardia export prints "Duration: 1mins" for a 54-s recording
        with tempfile.TemporaryDirectory() as td:
            x, tr = synth_ecg(seed=8, duration_s=54)
            p = kardia_pdf(os.path.join(td, "d.pdf"), x, meta={"hr_txt": "72", "duration_txt": "1mins"})
            res = process_pdf(p, out_dir=None)
            cal = res["source"]["calibration"]
            self.assertAlmostEqual(cal["recovered_duration_s"], 54, delta=1.0)
            self.assertNotIn("refitted", cal["method"])
            self._check(res, tr)

    def test_new_layout_identifiers(self):
        p1 = ("EKG Recording 1L Recording\n\nPrepared for Sex\n\nMale\n\nAge 22yrs\n\n"
              "Date of Birth Pat Example 3/24/04 EKG Recording Overview\n\nHeart Rate:\n\n87 BPM\n\n"
              "Duration:\n\n1mins\n")
        p2 = "Heart Patient: Pat Example\n\nRate: 87 BPM\nEnhanced Filter, Mains Frequency: 60Hz\n"
        m, ident = parse_metadata([p1, p2])
        self.assertEqual(ident["name"], "Pat Example")
        self.assertEqual(ident["dob"], "3/24/04")
        self.assertEqual(m["heart_rate_bpm"], 87)
        self.assertTrue(m["duration_minutes_only"])
        self.assertEqual(m["mains_filter_hz"], 60)


class TestWindows(unittest.TestCase):
    def test_first_last_10s(self):
        x, tr = synth_ecg(seed=9, duration_s=60, t_amp=0.30)
        t = np.arange(len(x)) / 300.0
        a = analyze(np.interp(np.arange(0, t[-1], 1 / 500.0), t, x), 500.0)
        w = a["windows"]
        for key, (t0, t1) in (("first_10s", (0, 10)), ("last_10s", (t[-1] - 10, t[-1]))):
            r = tr.r_times
            m = (r[1:] >= t0) & (r[1:] < t1)
            true_rr = np.diff(r)[m].mean() * 1000
            self.assertAlmostEqual(w[key]["mean_rr_ms"], true_rr, delta=3.0)
            self.assertAlmostEqual(w[key]["t_wave_amplitude_mv"], 0.30, delta=0.06)


class FakeIMAP:
    """Just enough of imaplib.IMAP4_SSL for the poller."""
    capabilities = ("IMAP4REV1", "MOVE")

    def __init__(self, messages):
        self.messages = messages      # {uid(bytes): raw}
        self.flags, self.moved = {}, {}

    def login(self, u, p):
        return "OK", [b"logged in"]

    def select(self, f):
        return "OK", [b"%d" % len(self.messages)]

    def create(self, f):
        return "OK", []

    def uid(self, cmd, *a):
        if cmd == "SEARCH":
            return "OK", [b" ".join(self.messages)]
        if cmd == "FETCH":
            return "OK", [(b"1 (BODY[] {n}", self.messages[a[0]]), b")"]
        if cmd == "STORE":
            self.flags.setdefault(a[0], []).append(a[2])
            return "OK", []
        if cmd == "MOVE":
            self.moved[a[0]] = a[1]
            return "OK", []
        raise AssertionError(cmd)

    def logout(self):
        return "BYE", []


class TestEmail(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        x, _ = synth_ecg(seed=8)
        p = os.path.join(self.td.name, "k.pdf")
        kardia_pdf(p, x, meta={"hr_txt": "72"})
        with open(p, "rb") as f:
            self.pdf = f.read()

    def tearDown(self):
        self.td.cleanup()

    def test_extract_pdfs_and_forwarded(self):
        import email
        import email.policy
        from email.message import EmailMessage
        inner = email.message_from_bytes(kardia_email(self.pdf), policy=email.policy.default)
        outer = EmailMessage()
        outer["From"] = "clinic@example.com"
        outer.set_content("fwd")
        outer.add_attachment(inner)  # message/rfc822
        found = extract_pdfs(outer, 10 ** 8)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0][1].startswith(b"%PDF"))

    def test_allowlist_rejects_unknown_sender(self):
        al = os.path.join(self.td.name, "allow.csv")
        with open(al, "w") as f:
            f.write("email,patient_id\nknown@example.com,P001\n")
        s = _settings(self.td.name, allowed_senders_file=al)
        st = Store(os.path.join(self.td.name, "a.sqlite"))
        r = handle_message(kardia_email(self.pdf, sender="stranger@example.com"), s, st)
        self.assertEqual(r["status"], "rejected_sender")
        r = handle_message(kardia_email(self.pdf, sender="Known@Example.com", filename="x.pdf"), s, st)
        self.assertEqual(r["status"], "processed")
        rec = st.db.execute("SELECT patient_id, status FROM recordings").fetchone()
        self.assertEqual(rec, ("P001", "processed"))

    def test_same_pdf_twice_is_duplicate(self):
        s = _settings(self.td.name)
        st = Store(os.path.join(self.td.name, "b.sqlite"))
        handle_message(kardia_email(self.pdf, filename="a.pdf"), s, st)
        r = handle_message(kardia_email(self.pdf, filename="b.pdf"), s, st)  # new message, same PDF
        self.assertEqual(r["records"][0]["status"], "duplicate")

    def test_imap_poller(self):
        s = _settings(self.td.name, imap_host="imap.example.com", imap_user="ekg@example.com",
                      imap_password="x", imap_processed_folder="Kardia/Processed")
        fake = FakeIMAP({b"7": kardia_email(self.pdf)})
        p = ImapPoller(s, store=Store(os.path.join(self.td.name, "c.sqlite")), imap_factory=lambda: fake)
        out = p.poll_once()
        self.assertEqual(out[0]["status"], "processed")
        self.assertIn("(\\Seen)", fake.flags[b"7"])
        self.assertEqual(fake.moved[b"7"], "Kardia/Processed")
        self.assertEqual(p.poll_once(), [])  # second poll: nothing new

    def test_webhook_signed(self):
        got = {}

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                got["body"], got["sig"] = body, self.headers.get("X-Kardia-Signature")
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        th = threading.Thread(target=srv.handle_request, daemon=True)
        th.start()
        s = _settings(self.td.name, webhook_url=f"http://127.0.0.1:{srv.server_port}/kardia",
                      webhook_secret="topsecret")
        handle_message(kardia_email(self.pdf), s, Store(os.path.join(self.td.name, "d.sqlite")))
        th.join(10)
        srv.server_close()
        expect = "sha256=" + hmac.new(b"topsecret", got["body"], hashlib.sha256).hexdigest()
        self.assertEqual(got["sig"], expect)
        self.assertEqual(json.loads(got["body"])["status"], "processed")

    def test_ack_email_has_no_numbers_by_default(self):
        s = _settings(self.td.name, ack_email=True, smtp_host="smtp.example.com", smtp_port=587,
                      smtp_user="u", smtp_password="p", smtp_from="ekg@example.com")
        with mock.patch("smtplib.SMTP") as smtp:
            handle_message(kardia_email(self.pdf), s, Store(os.path.join(self.td.name, "e.sqlite")))
            sent = smtp.return_value.send_message.call_args[0][0]
        self.assertEqual(sent["To"], "patient@example.com")
        self.assertNotIn("bpm", sent.get_content())


if __name__ == "__main__":
    unittest.main()
