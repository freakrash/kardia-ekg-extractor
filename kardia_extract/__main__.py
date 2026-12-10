"""
Command line:
  python -m kardia_extract process FILE.pdf [...] [--out DIR]   one or more PDFs
  python -m kardia_extract batch FOLDER [--out DIR]             every PDF in a folder + summary.csv
  python -m kardia_extract eml MESSAGE.eml [--out DIR]          an e-mail saved from a mail client
  python -m kardia_extract poll [--once]                        watch the IMAP mailbox (.env settings)
  python -m kardia_extract selftest                             synthetic end-to-end check with ground truth
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import os
import sys
import tempfile


def _fmt(v, nd=1):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _print_table(rows):
    cols = [("file", 28), ("stated_duration_s", 7), ("recovered_duration_s", 7), ("kardia_hr_bpm", 6),
            ("hr_first30s_bpm", 6), ("hr_mean_bpm", 6), ("rmssd_ms", 6), ("sdnn_ms", 6), ("qt_ms", 5),
            ("qtcf_ms", 5), ("flags", 40)]
    hdr = ["file", "dur", "recov", "K-HR", "HR30", "HRall", "RMSSD", "SDNN", "QT", "QTcF", "flags"]
    print("  ".join(h.ljust(w) for h, (_, w) in zip(hdr, cols)))
    for r in rows:
        print("  ".join(_fmt(r.get(k)).ljust(w)[:w if k != "flags" else 200] for k, w in cols))


def cmd_process(args):
    from .pipeline import process_pdf, summary_row
    rows = []
    for p in args.files:
        res = process_pdf(p, out_dir=args.out, force_raster=args.raster, salt=args.salt or "")
        rows.append(summary_row(res))
        if args.json:
            print(json.dumps(res, indent=2))
    _print_table(rows)
    print(f"\noutputs in {os.path.abspath(args.out)}")


def cmd_batch(args):
    from .pipeline import process_pdf, summary_row
    files = sorted(glob.glob(os.path.join(args.folder, "**", "*.pdf"), recursive=True))
    rows = []
    for p in files:
        try:
            res = process_pdf(p, out_dir=args.out, salt=args.salt or "")
            r = summary_row(res)
        except Exception as e:
            r = {"file": os.path.basename(p), "status": "failed", "flags": repr(e)}
        r["file"] = os.path.relpath(p, args.folder)
        rows.append(r)
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "summary.csv")
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    _print_table(rows)
    print(f"\n{len(rows)} PDFs -> {out}")


def cmd_eml(args):
    from .config import Settings
    from .email_ingest import handle_message
    from .storage import Store
    s = Settings.from_env(args.env)
    if args.out:
        s.data_dir = args.out
        os.makedirs(s.data_dir, exist_ok=True)
    store = Store(os.path.join(s.data_dir, "kardia.sqlite"))
    with open(args.file, "rb") as f:
        print(json.dumps(handle_message(f.read(), s, store), indent=2))


def cmd_poll(args):
    from .config import Settings
    from .email_ingest import ImapPoller
    s = Settings.from_env(args.env)
    if not (s.imap_host and s.imap_user):
        sys.exit("IMAP_HOST and IMAP_USER must be set (see .env.example)")
    p = ImapPoller(s)
    if args.once:
        print(json.dumps(p.poll_once(), indent=2, default=str))
    else:
        p.run_forever()


def cmd_selftest(args):
    import numpy as np
    from .synthetic import synth_ecg, kardia_pdf, rasterize_pdf, kardia_email
    from .pipeline import process_pdf
    from .config import Settings
    from .email_ingest import handle_message
    from .storage import Store
    cases = [("sinus 72 bpm, 30 s", dict()), ("sinus 5 min", dict(duration_s=300)),
             ("bradycardia 48", dict(hr=48)), ("tachycardia 118", dict(hr=118)),
             ("muscle noise", dict(emg_mv=0.05, noise_mv=0.03)), ("PVCs, 5 min", dict(duration_s=300, pvc_every=9)),
             ("reversed electrodes", dict(invert=True))]
    ok_all = True
    print(f"{'case':22s} {'route':6s} {'HR err':>7s} {'SDNN err':>9s} {'RMSSD err':>10s} {'QTcF err':>9s}  result")
    with tempfile.TemporaryDirectory() as td:
        for name, kw in cases:
            x, tr = synth_ecg(seed=11, **kw)
            p = os.path.join(td, "c.pdf")
            kardia_pdf(p, x, meta={"hr_txt": f"{tr.hr_mean:.0f}"})
            routes = [("vector", p)]
            if name in ("sinus 72 bpm, 30 s", "PVCs, 5 min"):
                rp = os.path.join(td, "c_r.pdf")
                rasterize_pdf(p, rp)
                routes.append(("raster", rp))
            for route, pp in routes:
                a = process_pdf(pp, out_dir=None)["analysis"]
                q = a["qt"]["qtc_ms"]["fridericia"]
                tq = tr.qt_median_ms / (tr.rr_for_qt_ms / 1000) ** (1 / 3)
                e = (a["heart_rate"]["mean_bpm"] - tr.hr_mean, a["hrv"]["sdnn_ms"] - tr.sdnn,
                     a["hrv"]["rmssd_ms"] - tr.rmssd, q - tq)
                ok = abs(e[0]) <= 1 and abs(e[1]) <= 3 and abs(e[2]) <= 3 and abs(e[3]) <= 20
                ok_all &= ok
                print(f"{name:22s} {route:6s} {e[0]:+7.2f} {e[1]:+9.2f} {e[2]:+10.2f} {e[3]:+9.1f}  {'PASS' if ok else 'FAIL'}")
        # e-mail route
        x, tr = synth_ecg(seed=5)
        p = os.path.join(td, "m.pdf")
        kardia_pdf(p, x, meta={"hr_txt": f"{tr.hr_mean:.0f}"})
        os.environ.setdefault("DATA_DIR", os.path.join(td, "data"))
        s = Settings.from_env(dotenv=os.path.join(td, "none.env"))
        s.data_dir = os.path.join(td, "data")
        st = Store(os.path.join(td, "t.sqlite"))
        with open(p, "rb") as f:
            raw = kardia_email(f.read())
        r1 = handle_message(raw, s, st)
        r2 = handle_message(raw, s, st)
        ok = r1["status"] == "processed" and r2["status"] == "already_handled"
        ok_all &= ok
        print(f"{'e-mail ingest + dedup':22s} {'email':6s} {'':>38s}  {'PASS' if ok else 'FAIL'}")
    print("\nSELFTEST", "PASSED" if ok_all else "FAILED")
    sys.exit(0 if ok_all else 1)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="kardia_extract", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process")
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default="kardia_results")
    p.add_argument("--raster", action="store_true", help="force image-based extraction")
    p.add_argument("--json", action="store_true", help="print full JSON")
    p.add_argument("--salt", default=None)
    p.set_defaults(fn=cmd_process)
    p = sub.add_parser("batch")
    p.add_argument("folder")
    p.add_argument("--out", default="kardia_results")
    p.add_argument("--salt", default=None)
    p.set_defaults(fn=cmd_batch)
    p = sub.add_parser("eml")
    p.add_argument("file")
    p.add_argument("--out", default=None)
    p.add_argument("--env", default=".env")
    p.set_defaults(fn=cmd_eml)
    p = sub.add_parser("poll")
    p.add_argument("--once", action="store_true")
    p.add_argument("--env", default=".env")
    p.set_defaults(fn=cmd_poll)
    p = sub.add_parser("selftest")
    p.set_defaults(fn=cmd_selftest)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
