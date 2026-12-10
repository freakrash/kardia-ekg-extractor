"""PDF in -> de-identified measurements out (JSON + CSV + QA figure)."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os

import numpy as np

from . import __version__
from .ecg_analysis import analyze
from .pdf_parser import read_kardia_pdf, resample

FS_ANALYSIS = 500.0


def _clean(o):
    """Round floats, drop private keys, make JSON-safe."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else round(v, 2)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def patient_ref(identifiers, salt):
    name, dob = identifiers.get("name"), identifiers.get("dob")
    if not name and not dob:
        return None
    key = f"{salt}|{(name or '').strip().lower()}|{(dob or '').strip()}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def process_pdf(pdf_path, out_dir=None, filename=None, patient_id=None, salt="", make_plot=True,
                force_raster=False, store_identifiers=False, extra=None):
    filename = filename or os.path.basename(pdf_path)
    with open(pdf_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    rec = read_kardia_pdf(pdf_path, force_raster=force_raster, filename=filename)
    meta = rec.meta
    rec_time = meta.get("recorded_at_from_filename") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    record_id = f"{rec_time[:10].replace('-', '')}_{sha[:10]}"
    result = {
        "schema_version": "1.0",
        "record_id": record_id,
        "patient_id": patient_id,
        "patient_ref": patient_ref(rec.identifiers, salt),
        "source": {"filename": filename, "sha256": sha, "pages": rec.n_pages,
                   "extraction": rec.extraction, "calibration": rec.calibration,
                   "leads_found": list(rec.leads)},
        "kardia_report": {k: v for k, v in meta.items() if k != "is_kardia"},
        "analysis": None,
        "warnings": list(rec.warnings),
        "processing": {"software": f"kardia_extract {__version__}",
                       "processed_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "disclaimer": "Automated measurements for clinician review. Not an interpretation or diagnosis.",
    }
    if store_identifiers:
        result["identifiers"] = rec.identifiers
    if extra:
        result.update(extra)
    if not rec.leads:
        result["status"] = "no_waveform"
        return _finish(result, None, None, out_dir, make_plot)

    lead = "I" if "I" in rec.leads else next(iter(rec.leads))
    L = rec.leads[lead]
    sig = resample(L.t, L.mv, FS_ANALYSIS)
    a = analyze(sig, FS_ANALYSIS, kardia_determination=meta.get("determination"))
    hr = a.get("heart_rate", {})
    if hr and meta.get("heart_rate_bpm"):
        ref = hr.get("first_30s_bpm") or hr.get("mean_bpm")
        hr["kardia_reported_bpm"] = meta["heart_rate_bpm"]
        hr["difference_vs_kardia_bpm"] = ref - meta["heart_rate_bpm"]
        if abs(ref - meta["heart_rate_bpm"]) > max(5, 0.1 * meta["heart_rate_bpm"]):
            a["flags"].append("hr_differs_from_kardia_report")
    a["lead"] = lead
    a["native_sampling_hz"] = L.native_fs_estimate
    result["analysis"] = a
    if "II" in rec.leads and lead != "II":
        L2 = rec.leads["II"]
        a2 = analyze(resample(L2.t, L2.mv, FS_ANALYSIS), FS_ANALYSIS, meta.get("determination"))
        result["qt_lead_II"] = a2.get("qt")
    result["status"] = "processed"
    return _finish(result, a, L, out_dir, make_plot)


def _finish(result, a, L, out_dir, make_plot):
    clean = _clean(result)
    if out_dir:
        d = os.path.join(out_dir, result["record_id"])
        os.makedirs(d, exist_ok=True)
        paths = {"json": os.path.join(d, "result.json")}
        if L is not None:
            paths["waveform_csv"] = os.path.join(d, f"ecg_lead_{L.lead}.csv")
            with open(paths["waveform_csv"], "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["time_s", "ecg_mv"])
                for t, v in zip(L.t, L.mv):
                    w.writerow([f"{t:.5f}", f"{v:.4f}"])
        if a is not None and "_fid" in a:
            paths["beats_csv"] = os.path.join(d, "beats.csv")
            with open(paths["beats_csv"], "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["beat", "time_s", "rr_ms_to_previous", "rr_is_nn"])
                for k, fi in enumerate(a["_fid"]):
                    rr = a["_rr"][k - 1] if k else ""
                    ok = bool(a["_valid"][k - 1]) if k else ""
                    w.writerow([k, f"{fi / FS_ANALYSIS:.4f}", f"{rr:.1f}" if k else "", ok])
            if make_plot:
                from .plotting import qa_figure
                kr = result.get("kardia_report", {})
                title = (f"{result['record_id']}   recorded {kr.get('recorded_at_text') or kr.get('recorded_at_from_filename') or '?'}"
                         f"   Kardia: {kr.get('determination') or '-'}, {kr.get('heart_rate_bpm') or '-'} bpm, "
                         f"{kr.get('duration_s') or '?'} s   extraction: {result['source']['extraction']}")
                paths["qa_plot"] = qa_figure(os.path.join(d, "qa_plot.png"), a, FS_ANALYSIS, a.get("lead", "I"), title)
        clean["outputs"] = {k: os.path.relpath(v, out_dir) for k, v in paths.items()}
        with open(paths["json"], "w") as f:
            json.dump(clean, f, indent=2)
    return clean


def summary_row(res):
    """Flat summary used for batch tables, the database and e-mail acknowledgements."""
    a = res.get("analysis") or {}
    hr, hrv, qt = a.get("heart_rate") or {}, a.get("hrv") or {}, a.get("qt") or {}
    kr = res.get("kardia_report") or {}
    cal = (res.get("source") or {}).get("calibration") or {}
    return {
        "record_id": res.get("record_id"), "file": (res.get("source") or {}).get("filename"),
        "status": res.get("status"), "extraction": (res.get("source") or {}).get("extraction"),
        "kardia_determination": kr.get("determination"), "kardia_hr_bpm": kr.get("heart_rate_bpm"),
        "stated_duration_s": kr.get("duration_s"), "recovered_duration_s": cal.get("recovered_duration_s"),
        "hr_mean_bpm": hr.get("mean_bpm"), "hr_first30s_bpm": hr.get("first_30s_bpm"),
        "sdnn_ms": hrv.get("sdnn_ms"), "rmssd_ms": hrv.get("rmssd_ms"), "pnn50_pct": hrv.get("pnn50_pct"),
        "excluded_rr_pct": hrv.get("excluded_intervals_pct"),
        "qt_ms": qt.get("qt_ms"), "qtcf_ms": (qt.get("qtc_ms") or {}).get("fridericia"),
        "qtcb_ms": (qt.get("qtc_ms") or {}).get("bazett"), "t_amp_mv": qt.get("t_wave_amplitude_mv"),
        "flags": ";".join(a.get("flags", []) + qt.get("flags", [])),
    }
