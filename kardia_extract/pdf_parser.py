"""Kardia PDF reader: report fields from the text layer, ECG from the vector trace.

Kardia draws the strip as vector paths with one point per sample (300 Hz), so
the signal can be read back directly. Scanned/image-only PDFs go through a
raster fallback instead.

Layout notes from real KardiaMobile exports:
  - US Letter; 1L strip pages have 4 rows of ~8 s (566.7 pt wide)
  - 25 mm/s = 70.866 pt/s, 10 mm/mV = 28.346 pt/mV
  - trace split into ~128-point curves; full-width rules at each row baseline
    and halfway between rows (not rows!)
  - average-beat and R-R plots on the summary pages cover the first 30 s only
  - newer exports print duration rounded to minutes ("1mins")
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

PT_PER_MM = 72.0 / 25.4
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF"]
KARDIA_FS = 300.0

DETERMINATIONS = [
    "Possible Atrial Fibrillation", "Atrial Fibrillation", "Sinus Rhythm with Multiple PVCs",
    "Sinus Rhythm with PVCs", "Sinus Rhythm with SVE", "Sinus Rhythm with Wide QRS",
    "Normal Sinus Rhythm", "Sinus Bradycardia", "Sinus Tachycardia", "Sinus Rhythm",
    "Bradycardia", "Tachycardia", "Unclassified", "Unreadable", "Too Short", "Too Long",
    "No Analysis", "Atrial Flutter", "Heart Block", "Normal",
]
TAG_WORDS = ["Sitting", "Standing", "Lying Down", "Lying", "After Exercise", "Exercise", "Fasting",
             "Fatigue", "Caffeine", "Alcohol", "Stress", "Palpitations", "Shortness of Breath",
             "Dizziness", "Chest Pain", "Anxiety", "Post Meal", "Before Bed", "Woke Up"]
DEVICES = ["KardiaMobile 6L", "KardiaMobile Card", "Kardia 12L", "KardiaBand", "KardiaMobile"]


# ----------------------------------------------------------------------------
# metadata
# ----------------------------------------------------------------------------

def _first(patterns, text, flags=re.I):
    for p in patterns:
        m = re.search(p, text, flags)
        if m:
            return m
    return None


def parse_duration(text):
    m = re.search(r"Duration\s*[:\-]?\s*(\d+)\s*(?:min|m)(?:ute)?s?\s*(?:and\s*)?(\d+)\s*(?:s|sec|seconds?)\b", text, re.I)
    if m:
        return 60 * int(m.group(1)) + int(m.group(2))
    m = re.search(r"Duration\s*[:\-]?\s*(\d+)\s*(?:min|m)(?:ute)?s?\b(?!\s*/)", text, re.I)
    if m:
        return 60 * int(m.group(1))
    m = re.search(r"Duration\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b", text, re.I)
    if m:
        return float(m.group(1))
    m = re.search(r"\b(\d+)\s*min\s*(\d+)\s*s(?:ec)?\b", text, re.I)
    if m:
        return 60 * int(m.group(1)) + int(m.group(2))
    return None


def parse_metadata(pages_text, filename=None):
    """Extract Kardia report fields. Identifiers are returned separately."""
    text = "\n".join(t or "" for t in pages_text)
    first = pages_text[0] if pages_text else ""
    meta = {}
    m = _first([r"(?:Heart\s*Rate|Average\s*HR|HR)\s*[:\-]?\s*(\d{2,3})\s*(?:BPM|bpm)",
                r"\b(\d{2,3})\s*BPM\b"], first) or _first([r"\b(\d{2,3})\s*BPM\b"], text)
    meta["heart_rate_bpm"] = int(m.group(1)) if m else None
    meta["duration_s"] = parse_duration(first) or parse_duration(text)
    dsrc = first if parse_duration(first) else text
    meta["duration_minutes_only"] = bool(
        meta["duration_s"] and not re.search(r"Duration\s*[:\-]?\s*\d+\s*(?:min|m)\w*\s*(?:and\s*)?\d+\s*s", dsrc, re.I)
        and re.search(r"Duration\s*[:\-]?\s*\d+\s*(?:min|m)", dsrc, re.I))
    low = text.lower()
    meta["determination"] = next((d for d in DETERMINATIONS if d.lower() in low), None)
    meta["device"] = next((d for d in DEVICES if d.lower() in low), None)
    if meta["device"] is None and re.search(r"\b6L\s+Recording", text):
        meta["device"] = "KardiaMobile 6L"
    if meta["device"] is None and re.search(r"\b1L\s+Recording", text):
        meta["device"] = "KardiaMobile (1L)"
    if meta["device"] is None and ("kardia" in low or "alivecor" in low):
        meta["device"] = "Kardia (model not stated)"
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*/\s*s", text, re.I)
    meta["paper_speed_mm_s"] = float(m.group(1)) if m else None
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*/\s*mV", text, re.I)
    meta["gain_mm_mv"] = float(m.group(1)) if m else None
    m = re.search(r"Mains\s*(?:Filter|Frequency)\s*[:\-]?\s*(50|60)\s*Hz", text, re.I)
    meta["mains_filter_hz"] = int(m.group(1)) if m else None
    meta["enhanced_filter"] = bool(re.search(r"Enhanced\s*Filter", text, re.I)) or None
    meta["analysis_lead_stated"] = "I" if re.search(r"done on Lead I\b", text, re.I) else None
    m = _first([r"Recorded\s*(?:on|at)?\s*[:\-]?\s*(?:(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day,?\s*)?([A-Z][a-z]{2,8}\.?\s+\d{1,2},?\s+\d{4}(?:\s*(?:at|,)?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp]\.?[Mm]\.?)?)?)",
                r"Recorded\s*(?:on|at)?\s*[:\-]?\s*(\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}(?:\s*,?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp][Mm])?)?)"], text)
    meta["recorded_at_text"] = m.group(1).strip() if m else None
    if filename:
        fm = re.search(r"(20\d{2})(\d{2})(\d{2})[-_]?(\d{2})(\d{2})(\d{2})", filename)
        if fm:
            meta["recorded_at_from_filename"] = "%s-%s-%sT%s:%s:%s" % fm.groups()
    tags = [t for t in TAG_WORDS if re.search(r"\b%s\b" % re.escape(t), text, re.I)]
    meta["tags"] = sorted(set(tags), key=tags.index) or None
    m = re.search(r"\b(\d{1,3})\s*(?:yrs|years|yo|y/o)\b", text, re.I)
    meta["age_years"] = int(m.group(1)) if m else None
    m = re.search(r"\b(Male|Female)\b", text, re.I)
    meta["sex"] = m.group(1).capitalize() if m else None
    meta["is_kardia"] = ("kardia" in low) or ("alivecor" in low)

    ident = {}
    # Labels and values are not always adjacent in the text layer (new 5-page export:
    # "Prepared for Sex / Male / ... Date of Birth <name> 3/24/04"), so candidates
    # that are themselves field labels are rejected and "Patient: <name>" is preferred.
    labelish = re.compile(r"^(?:sex|male|female|age|dob|date of birth|recorded|heart|duration)\b", re.I)
    name = None
    for pat in (r"Patient\s*:\s*([^\n]+?)(?:\s{2,}|\s+Recorded|\s+Heart|$)",
                r"Prepared for\s+([^\n]+?)(?:\s{2,}|\s+DOB|\s+Sex|\s+\d{1,3}\s*yrs|$)",
                r"\bName\s*[:\-]\s*([^\n]+?)(?:\s{2,}|$)"):
        for m in re.finditer(pat, text, re.I | re.M):
            cand = m.group(1).strip(" :-")
            if cand and not labelish.match(cand) and re.search(r"[A-Za-z]{2,}", cand):
                name = cand
                break
        if name:
            break
    ident["name"] = name
    date_pat = r"([0-9]{1,4}[/\-.][0-9]{1,2}[/\-.][0-9]{1,4}|[A-Z][a-z]{2,8}\.?\s+\d{1,2},?\s+\d{4})"
    m = re.search(r"(?:DOB|Date of Birth|Born)\s*[:\-]?\s*" + date_pat, text, re.I) or \
        re.search(r"(?:DOB|Date of Birth|Born)[^\n0-9]{0,60}?" + date_pat, text, re.I)
    ident["dob"] = m.group(1).strip() if m else None
    return meta, ident


# ----------------------------------------------------------------------------
# rows
# ----------------------------------------------------------------------------

@dataclass
class Row:
    page: int
    x: np.ndarray          # page units, increasing
    y: np.ndarray          # page units, y increasing upwards
    units_per_mm: float
    source: str            # "vector" | "raster"
    lead: str = "I"

    @property
    def x0(self):
        return float(self.x[0])

    @property
    def x1(self):
        return float(self.x[-1])

    @property
    def yc(self):
        return float(np.median(self.y))

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def density(self):
        return len(self.x) / max(self.width, 1e-9)


def _lum(color):
    if color is None:
        return 0.0
    c = list(color) if isinstance(color, (list, tuple)) else [color]
    try:
        c = [float(v) for v in c]
    except (TypeError, ValueError):
        return 0.0
    if len(c) == 1:
        return c[0]
    if len(c) == 3:
        return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    if len(c) == 4:  # CMYK
        r, g, b = [(1 - c[i]) * (1 - c[3]) for i in range(3)]
        return 0.299 * r + 0.587 * g + 0.114 * b
    return 0.0


def _cluster_1d(values, gap):
    order = np.argsort(values)
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if values[b] - values[a] > gap:
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)
    return groups


def vector_rows(pdf):
    """Candidate waveform rows from vector paths on every page."""
    rows = []
    for pno, page in enumerate(pdf.pages):
        H = float(page.height)
        pieces = []
        for obj in page.curves:
            pts = obj.get("pts") or []
            if len(pts) < 6:
                continue
            if obj.get("fill") and not obj.get("stroke"):
                continue
            if _lum(obj.get("stroking_color")) > 0.85:
                continue
            a = np.asarray(pts, float)
            x, y = a[:, 0], H - a[:, 1]
            dx = np.diff(x)
            if np.mean(dx >= -0.01) < 0.9 or x[-1] - x[0] <= 0:
                continue  # not a left-to-right time series (glyphs, circles, logos)
            if np.ptp(y) < 1e-3 and x[-1] - x[0] > 100:
                continue  # perfectly flat full-width rule
            pieces.append((x, y))
        if not pieces:
            continue
        # chain pieces that continue each other (shared or adjacent endpoints)
        pieces.sort(key=lambda p: p[0][0])
        chains = []
        for x, y in pieces:
            best, bd = None, None
            for ch in chains:
                ex, ey = ch[0][-1][-1], ch[1][-1][-1]
                ddx, ddy = x[0] - ex, abs(y[0] - ey)
                if -0.6 <= ddx <= 1.5 and ddy < 15:
                    if bd is None or ddy < bd:
                        best, bd = ch, ddy
            if best is None:
                chains.append(([x], [y]))
            else:
                best[0].append(x)
                best[1].append(y)
        merged = []
        for xs, ys in chains:
            x = np.concatenate(xs)
            y = np.concatenate(ys)
            merged.append((x, y))
        # group chains lying on the same row (y-centre within 25 pt)
        yc = np.array([np.median(y) for _, y in merged])
        for g in _cluster_1d(yc, 25.0):
            parts = sorted((merged[i] for i in g), key=lambda p: p[0][0])
            x = parts[0][0]
            y = parts[0][1]
            for px, py in parts[1:]:
                keep = px > x[-1] - 1e-6
                x = np.concatenate([x, px[keep]])
                y = np.concatenate([y, py[keep]])
            # a calibration pulse has perfectly vertical edges (duplicate x), so it
            # must be trimmed before duplicate-x points are collapsed below
            r0 = _trim_cal_pulse(Row(pno, x, y, PT_PER_MM, "vector"), PT_PER_MM * 10.0)
            x, y = r0.x, r0.y
            # drop exact duplicate x (shared chunk endpoints)
            _, ui = np.unique(np.round(x, 4), return_index=True)
            ui.sort()
            rows.append(Row(pno, x[ui], y[ui], PT_PER_MM, "vector"))
    return rows


def _trim_cal_pulse(row, units_per_mv):
    """Remove a rectangular calibration pulse at either end of a row, if drawn."""
    x, y = row.x, row.y
    if len(x) < 10:
        return row
    dx, dy = np.diff(x), np.diff(y)
    vert = np.flatnonzero((np.abs(dx) < 0.02 * row.units_per_mm) & (np.abs(dy) > 0.5 * units_per_mv))
    if len(vert) >= 2:
        lim = x[0] + 0.1 * row.width
        lead = vert[x[vert] < lim]
        if len(lead) >= 2:
            k = lead[-1] + 2
            row = Row(row.page, x[k:], y[k:], row.units_per_mm, row.source, row.lead)
    return row


def grid_units_per_mm(page):
    """Estimate grid pitch (pt/mm) from vertical grid lines; None if not confident."""
    xs = []
    for ln in page.lines:
        if abs(ln["x1"] - ln["x0"]) < 0.05 and (ln["bottom"] - ln["top"]) > 20:
            xs.append(round(ln["x0"], 2))
    xs = np.unique(xs)
    if len(xs) < 20:
        return None
    d = np.diff(xs)
    d = d[d > 0.5]
    if not len(d):
        return None
    vals, counts = np.unique(np.round(d, 1), return_counts=True)
    mode = vals[np.argmax(counts)]
    close = d[np.abs(d - mode) < 0.15 * mode]
    if len(close) < 15 or close.std() / close.mean() > 0.05:
        return None
    s = close.mean()
    if 1.5 <= s <= 4.5:
        return s
    if 9.0 <= s <= 22.0:
        return s / 5.0
    return None


# ----------------------------------------------------------------------------
# raster fallback
# ----------------------------------------------------------------------------

def raster_rows(path, pdf, dpi=200):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(path)
    upm = dpi / 25.4
    rows = []
    for pno in range(len(doc)):
        img = np.asarray(doc[pno].render(scale=dpi / 72.0).to_pil().convert("RGB"), float) / 255.0
        H, W, _ = img.shape
        lum = img @ np.array([0.299, 0.587, 0.114])
        chroma = img.max(2) - img.min(2)
        mask = (lum < 0.5) & (chroma < 0.25)
        # blank text glyphs when a text layer exists
        try:
            s = dpi / 72.0
            for ch in pdf.pages[pno].chars:
                y0, y1 = int(ch["top"] * s) - 2, int(ch["bottom"] * s) + 2
                x0, x1 = int(ch["x0"] * s) - 2, int(ch["x1"] * s) + 2
                mask[max(0, y0):y1, max(0, x0):x1] = False
        except Exception:
            pass
        # remove straight horizontal rules (>= 20 mm runs in a single pixel row)
        run = int(20 * upm)
        for r in np.flatnonzero(mask.sum(1) > run):
            m = np.concatenate([[0], mask[r].astype(np.int8), [0]])
            st, en = np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)
            for a, b in zip(st, en):
                if b - a >= run:
                    mask[r, a:b] = False
        prof = np.convolve(mask.sum(1), np.ones(int(upm)), mode="same")
        on = prof > 0
        m = np.concatenate([[0], on.astype(np.int8), [0]])
        st, en = np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)
        bands = []
        for a, b in zip(st, en):
            if bands and a - bands[-1][1] < 2 * upm:
                bands[-1][1] = b
            else:
                bands.append([a, b])
        for a, b in bands:
            if b - a < 5 * upm:
                continue
            sub = mask[a:b]
            cols = np.flatnonzero(sub.any(0))
            if len(cols) < 30 * upm:
                continue
            c0, c1 = cols[0], cols[-1]
            if len(cols) / (c1 - c0 + 1) < 0.6:
                continue
            xs = np.arange(c0, c1 + 1)
            ys = np.full(len(xs), np.nan)
            rr = np.arange(a, b)
            for k, c in enumerate(xs):
                col = sub[:, c]
                if col.any():
                    ys[k] = rr[col].mean()
            good = np.isfinite(ys)
            ys = np.interp(xs, xs[good], ys[good])
            rows.append(Row(pno, xs.astype(float), (H - ys).astype(float), upm, "raster"))
    return rows


# ----------------------------------------------------------------------------
# selection, leads, assembly
# ----------------------------------------------------------------------------

def select_strip_rows(rows, units_per_s_phys):
    """Keep rows that belong to the rhythm strip; drop average-beat / R-R plots etc."""
    rows = [r for r in rows if len(r.x) >= 20 and r.width > 5 * r.units_per_mm]
    if not rows:
        return []
    wmax = max(r.width for r in rows)
    ref = [r for r in rows if r.width >= 0.8 * wmax]
    if rows[0].source == "vector":
        near300 = [r for r in ref if abs(r.density * units_per_s_phys / KARDIA_FS - 1) < 0.15]
        ref = near300 or ref
        dens = np.median([r.density for r in ref])
    # strip margin = leftmost start among full-width rows (the pulse row starts later;
    # with only two full rows a median would land between them)
    x0 = min(r.x0 for r in ref)
    x1 = np.median([r.x1 for r in ref])
    keep = []
    for r in rows:
        tol = 3 * r.units_per_mm
        starts_on_margin = abs(r.x0 - x0) <= tol
        # first row of a strip starts after the 1 mV calibration pulse (~0.5 s
        # later than the other rows) but still runs to the right edge
        after_pulse = abs(r.x1 - x1) <= tol and 0 < r.x0 - x0 <= 30 * r.units_per_mm
        if not (starts_on_margin or after_pulse):
            continue
        if r.source == "vector" and abs(r.density / dens - 1) > 0.25:
            continue
        keep.append(r)
    return keep


def assign_leads(rows, pdf, meta):
    """Label rows with their lead. Rows are simultaneous leads only on 6L pages."""
    by_page = {}
    for r in rows:
        by_page.setdefault(r.page, []).append(r)
    is_6l = bool(meta.get("device") and "6L" in meta["device"])
    for pno, rs in by_page.items():
        rs.sort(key=lambda r: -r.yc)
        labels = {}
        if pdf is not None:
            H = float(pdf.pages[pno].height)
            words = [w for w in pdf.pages[pno].extract_words() if w["text"] in LEAD_NAMES]
            for r in rs:
                best = None
                for w in words:
                    wy = H - (w["top"] + w["bottom"]) / 2
                    if abs(w["x0"] - r.x0) < 45 and abs(wy - r.yc) < 50:
                        d = abs(wy - r.yc)
                        if best is None or d < best[0]:
                            best = (d, w["text"])
                if best:
                    labels[id(r)] = best[1]
        if len(set(labels.values())) >= 2:
            for r in rs:
                r.lead = labels.get(id(r), "?")
        elif is_6l and len(rs) == 6:
            for r, nm in zip(rs, LEAD_NAMES):
                r.lead = nm
        else:
            for r in rs:
                r.lead = "I"
    return rows


def _rows_to_series(rows, units_per_s, units_per_mv):
    ts, vs, segs = [], [], []
    off = 0.0
    for r in rows:
        x = r.x
        dt = (np.median(np.diff(x)) if len(x) > 2 else 1.0) / units_per_s
        t = off + (x - x[0]) / units_per_s
        v = (r.y - np.median(r.y)) / units_per_mv
        ts.append(t)
        vs.append(v)
        segs.append({"page": r.page + 1, "t_start_s": round(float(t[0]), 4), "t_end_s": round(float(t[-1]), 4),
                     "n_points": int(len(x))})
        off = t[-1] + dt
    return np.concatenate(ts), np.concatenate(vs), segs


@dataclass
class LeadSignal:
    lead: str
    t: np.ndarray
    mv: np.ndarray
    segments: list
    native_fs_estimate: float


@dataclass
class KardiaRecord:
    meta: dict
    identifiers: dict
    leads: dict = field(default_factory=dict)
    extraction: str = ""
    calibration: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    n_pages: int = 0


def read_kardia_pdf(path, force_raster=False, filename=None):
    import pdfplumber
    rec = None
    with pdfplumber.open(path) as pdf:
        texts = [(p.extract_text() or "") for p in pdf.pages]
        meta, ident = parse_metadata(texts, filename=filename)
        rec = KardiaRecord(meta=meta, identifiers=ident, n_pages=len(pdf.pages))
        if not meta["is_kardia"]:
            rec.warnings.append("no Kardia/AliveCor text found - layout assumptions may not hold")
        speed = meta.get("paper_speed_mm_s") or 25.0
        gain = meta.get("gain_mm_mv") or 10.0
        rows = [] if force_raster else vector_rows(pdf)
        upm, cal_method = PT_PER_MM, "physical scale (25 mm/s, 10 mm/mV at 72 pt/in)"
        if rows:
            g = None
            for p in pdf.pages[: min(len(pdf.pages), 4)]:
                g = grid_units_per_mm(p)
                if g:
                    break
            if g and abs(g / PT_PER_MM - 1) > 0.03:
                upm, cal_method = g, "measured grid pitch"
                for r in rows:
                    r.units_per_mm = g
            rows = select_strip_rows(rows, upm * speed)
        total_pts = sum(len(r.x) for r in rows)
        if total_pts < 300:
            if not force_raster:
                rec.warnings.append("no usable vector trace - using raster fallback")
            rows = select_strip_rows(raster_rows(path, pdf), 0)
            rec.extraction = "raster"
            upm = rows[0].units_per_mm if rows else upm
        else:
            rec.extraction = "vector"
        if not rows:
            rec.warnings.append("no ECG trace found in PDF")
            return rec
        units_per_mv = upm * gain
        rows = [_trim_cal_pulse(r, units_per_mv) for r in rows]
        assign_leads(rows, pdf, meta)

    units_per_s = upm * speed
    rows.sort(key=lambda r: (r.page, -r.yc))
    leads = {}
    for nm in dict.fromkeys(r.lead for r in rows):
        lr = [r for r in rows if r.lead == nm]
        # drop a duplicated preview strip on the first page (identical to the start of the strip pages)
        pages = sorted(set(r.page for r in lr))
        if len(pages) >= 2:
            first = [r for r in lr if r.page == pages[0]]
            rest = [r for r in lr if r.page != pages[0]]
            t1, v1, _ = _rows_to_series(first, units_per_s, units_per_mv)
            t2, v2, _ = _rows_to_series(rest, units_per_s, units_per_mv)
            tt = np.arange(0, min(t1[-1], t2[-1]), 0.01)
            if len(tt) > 200:
                a, b = np.interp(tt, t1, v1), np.interp(tt, t2, v2)
                if np.corrcoef(a, b)[0, 1] > 0.95:
                    lr = rest
                    rec.warnings.append(f"lead {nm}: page {pages[0] + 1} repeats the start of the strip - skipped")
        leads[nm] = lr

    # time calibration check against the stated duration
    stated = rec.meta.get("duration_s")
    main = leads.get("I") or next(iter(leads.values()))
    span_units = sum(r.width for r in main)
    dur = span_units / units_per_s
    cal = {"units": "pt" if rec.extraction == "vector" else "px", "units_per_mm": upm,
           "units_per_s": units_per_s, "units_per_mv": units_per_mv, "method": cal_method,
           "paper_speed_mm_s": speed, "gain_mm_mv": gain, "recovered_duration_s": round(dur, 2),
           "stated_duration_s": stated}
    tol = max(2.5, 0.05 * stated) if stated else 0
    if stated and rec.meta.get("duration_minutes_only"):
        tol = 60.0  # Kardia prints e.g. "1mins" for a 54-s recording: no refit inside the rounding window
        cal["stated_duration_note"] = "printed in whole minutes; used only as a coarse check"
    if stated and abs(dur - stated) > tol:
        units_per_s = span_units / stated
        cal["method"] += " -> time scale refitted to stated duration"
        cal["units_per_s"] = units_per_s
        rec.warnings.append(f"recovered duration {dur:.1f}s vs stated {stated}s - time scale refitted")
    rec.calibration = cal
    for nm, lr in leads.items():
        t, v, segs = _rows_to_series(lr, units_per_s, units_per_mv)
        t, ui = np.unique(t, return_index=True)
        v = v[ui]
        fs_est = float(1.0 / np.median(np.diff(t))) if len(t) > 2 else 0.0
        rec.leads[nm] = LeadSignal(nm, t, v, segs, fs_est)
    return rec


def resample(t, v, fs=500.0):
    tt = np.arange(t[0], t[-1], 1.0 / fs)
    return np.interp(tt, t, v)
