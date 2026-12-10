"""
Synthetic test bench: ECG with exact ground truth + Kardia-style PDF writer.

The PDF layout reproduces the geometry measured on real KardiaMobile 1L exports
(as measured on real exports): US Letter 612 x 792 pt, 4 waveform rows per strip page, each row
~566.7 pt (8 s) wide at 25 mm/s (70.866 pt/s) and 10 mm/mV (28.35 pt/mV), trace
drawn as 128-point vector curves sampled at 300 Hz, full-width baseline lines and
a second full-width line midway between rows, plus a summary page carrying an
average-beat plot and an R-R interval plot that must NOT be mistaken for trace.

No third-party PDF library is needed (minimal writer below), so `selftest` runs
on any server that can run the extractor.
"""
from __future__ import annotations

import io
import zlib
from dataclasses import dataclass, field

import numpy as np

PT_PER_MM = 72.0 / 25.4
PT_PER_S = 25.0 * PT_PER_MM      # 70.866
PT_PER_MV = 10.0 * PT_PER_MM     # 28.346


# ----------------------------------------------------------------------------
# ECG synthesis
# ----------------------------------------------------------------------------

def _g(t, a, mu, s):
    return a * np.exp(-0.5 * ((t - mu) / s) ** 2)


def _ag(t, a, mu, sl, sr):
    s = np.where(t < mu, sl, sr)
    return a * np.exp(-0.5 * ((t - mu) / s) ** 2)


@dataclass
class Truth:
    r_times: np.ndarray
    kinds: list
    qt_ms: np.ndarray            # per normal beat (tangent-method definition)
    nn_ms: np.ndarray
    nn_valid: np.ndarray
    sdnn: float = 0.0
    rmssd: float = 0.0
    pnn50: float = 0.0
    hr_mean: float = 0.0
    qt_median_ms: float = 0.0
    rr_for_qt_ms: float = 0.0
    params: dict = field(default_factory=dict)


Q_MU, Q_S = -0.030, 0.008
QRS_ON_REL = Q_MU - 2 * Q_S        # "true" QRS onset relative to R (s)


def synth_ecg(duration_s=30.0, fs=300.0, hr=72.0, rsa_ms=35.0, lf_ms=20.0, jitter_ms=12.0,
              qtc_f_ms=410.0, r_amp=1.0, t_amp=0.30, noise_mv=0.015, emg_mv=0.0,
              wander_mv=0.10, pvc_every=0, af=False, invert=False, seed=0):
    rng = np.random.default_rng(seed)
    rr0 = 60.0 / hr
    # RR series
    r_times, kinds = [], []
    t = 0.35
    k = 0
    while t < duration_s - 0.4:
        r_times.append(t)
        k += 1
        if af:
            rr = rng.uniform(0.45, 1.05) * rr0 / 0.75
            kind = "A"
        else:
            rr = (rr0 + rsa_ms / 1000 * np.sin(2 * np.pi * 0.25 * t)
                  + lf_ms / 1000 * np.sin(2 * np.pi * 0.10 * t + 1.0)
                  + rng.normal(0, jitter_ms / 1000))
            kind = "N"
        kinds.append(kind)
        if pvc_every and not af and k % pvc_every == 0:
            # PVC with compensatory pause: coupling 0.62*RR, pause makes 2*RR
            r_times.append(t + 0.62 * rr)
            kinds.append("V")
            t += 2 * rr
        else:
            t += rr
    r_times = np.array(r_times)
    n = int(round(duration_s * fs))
    tt = np.arange(n) / fs
    x = np.zeros(n)
    qts = []
    for i, (rt, kind) in enumerate(zip(r_times, kinds)):
        rr_prev = r_times[i] - r_times[i - 1] if i > 0 else rr0
        loc = (tt > rt - 0.4) & (tt < rt + 0.8)
        u = tt[loc] - rt
        if kind == "V":
            x[loc] += (_g(u, -1.4 * r_amp, 0.0, 0.035) + _g(u, 0.5 * r_amp, -0.05, 0.02)
                       + _ag(u, 0.35, 0.30, 0.08, 0.06))
            continue
        qt = qtc_f_ms / 1000.0 * (np.clip(rr_prev, 0.3, 2.0) ** (1 / 3))
        s_r = 0.035
        t_end_rel = QRS_ON_REL + qt
        t_peak = t_end_rel - 2 * s_r
        beat = (_g(u, -0.08 * r_amp, Q_MU, Q_S) + _g(u, r_amp, 0.0, 0.0095)
                + _g(u, -0.20 * r_amp, 0.028, 0.009) + _ag(u, t_amp, t_peak, 0.055, s_r))
        if kind == "N":
            beat += _g(u, 0.10, -0.165, 0.022)
        x[loc] += beat
        if kind == "N":
            qts.append(qt * 1000)
    if af:
        x += 0.04 * np.sin(2 * np.pi * 6.1 * tt + rng.uniform(0, 6)) + 0.03 * np.sin(2 * np.pi * 7.3 * tt)
    x += wander_mv * np.sin(2 * np.pi * 0.23 * tt + rng.uniform(0, 6))
    x += rng.normal(0, noise_mv, n)
    if emg_mv:
        from scipy import signal
        sos = signal.butter(4, [20, min(120, fs / 2 - 1)], btype="band", fs=fs, output="sos")
        e = signal.sosfilt(sos, rng.normal(0, 1, n))
        x += emg_mv * e / e.std()
    if invert:
        x = -x

    # ground truth HRV: intervals between two consecutive non-ectopic beats
    rr_all = np.diff(r_times) * 1000
    ok = np.array([kinds[i] != "V" and kinds[i + 1] != "V" for i in range(len(rr_all))])
    truth = Truth(r_times=r_times, kinds=kinds, qt_ms=np.array(qts), nn_ms=rr_all, nn_valid=ok)
    nn = rr_all[ok]
    pair = ok[:-1] & ok[1:]
    d = np.diff(rr_all)[pair]
    truth.sdnn = float(nn.std(ddof=1)) if len(nn) > 1 else float("nan")
    truth.rmssd = float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan")
    truth.pnn50 = float(100 * np.mean(np.abs(d) > 50)) if len(d) else float("nan")
    truth.hr_mean = float(60 * (len(r_times) - 1) / (r_times[-1] - r_times[0]))
    truth.qt_median_ms = float(np.median(qts)) if qts else float("nan")
    truth.rr_for_qt_ms = float(np.median(nn)) if len(nn) else float("nan")
    truth.params = dict(duration_s=duration_s, hr=hr, qtc_f_ms=qtc_f_ms, af=af, pvc_every=pvc_every,
                        invert=invert, noise_mv=noise_mv, emg_mv=emg_mv, t_amp=t_amp)
    return x, truth


# ----------------------------------------------------------------------------
# minimal PDF writer
# ----------------------------------------------------------------------------

def write_pdf(path_or_buf, pages, page_w=612.0, page_h=792.0, images=None):
    """pages: list of content-stream strings. images: {page_index: (name, w, h, rgb_bytes)}."""
    images = images or {}
    objs = []

    def add(b):
        objs.append(b)
        return len(objs)

    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id = add(b"")
    kids = []
    for i, content in enumerate(pages):
        xobj = ""
        if i in images:
            name, w, h, rgb = images[i]
            data = zlib.compress(rgb)
            iid = add((b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB "
                       b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n" % (w, h, len(data)))
                      + data + b"\nendstream")
            xobj = f"/XObject << /{name} {iid} 0 R >>"
        data = zlib.compress(content.encode("latin-1"))
        cid = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream")
        pid = add((f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {page_w:g} {page_h:g}] "
                   f"/Contents {cid} 0 R /Resources << /Font << /F1 {font} 0 R >> {xobj} >> >>").encode())
        kids.append(pid)
    objs[pages_id - 1] = (f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] "
                          f"/Count {len(kids)} >>").encode()
    cat = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offs = []
    for i, b in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + b + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for o in offs:
        out += b"%010d 00000 n \n" % o
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, cat, xref)
    if hasattr(path_or_buf, "write"):
        path_or_buf.write(bytes(out))
    else:
        with open(path_or_buf, "wb") as f:
            f.write(bytes(out))


def _txt(x, y, s, size=9):
    s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /F1 {size} Tf {x:.2f} {y:.2f} Td ({s}) Tj ET\n"


def _grid(x0, x1, yb, yt):
    c = ["q 0.2 w 1 0.82 0.85 RG\n"]
    xs = np.arange(x0, x1 + 0.01, PT_PER_MM)
    for i, x in enumerate(xs):
        if i % 5:
            c.append(f"{x:.3f} {yb:.3f} m {x:.3f} {yt:.3f} l S\n")
    ys = np.arange(yb, yt + 0.01, PT_PER_MM)
    for i, y in enumerate(ys):
        if i % 5:
            c.append(f"{x0:.3f} {y:.3f} m {x1:.3f} {y:.3f} l S\n")
    c.append("0.5 w 0.95 0.55 0.6 RG\n")
    for x in xs[::5]:
        c.append(f"{x:.3f} {yb:.3f} m {x:.3f} {yt:.3f} l S\n")
    for y in ys[::5]:
        c.append(f"{x0:.3f} {y:.3f} m {x1:.3f} {y:.3f} l S\n")
    c.append("Q\n")
    return "".join(c)


def _trace(xs, ys, chunk=128):
    c = ["q 0 0 0 RG 0.6 w 1 J 1 j\n"]
    i = 0
    while i < len(xs) - 1:
        j = min(len(xs), i + chunk)
        pts = [f"{xs[i]:.3f} {ys[i]:.3f} m"] + [f"{xs[k]:.3f} {ys[k]:.3f} l" for k in range(i + 1, j)]
        c.append(" ".join(pts) + " S\n")
        i = j - 1  # consecutive curves share their end/start point
    c.append("Q\n")
    return "".join(c)


def _header(meta, page_no, n_pages):
    h = _txt(36, 760, "Kardia", 16)
    h += _txt(36, 742, f"Prepared for {meta.get('name', 'Test Patient')}  DOB: {meta.get('dob', '01/02/1961')}  "
                       f"{meta.get('age', 64)} yrs  {meta.get('sex', 'Male')}")
    h += _txt(36, 730, f"Recorded: {meta.get('recorded', 'Sep 30, 2026 at 8:15 AM')}   "
                       f"Duration: {meta['duration_txt']}")
    h += _txt(36, 718, f"Heart Rate: {meta.get('hr_txt', '--')} BPM   {meta.get('determination', 'Normal Sinus Rhythm')}")
    h += _txt(36, 706, f"{meta.get('device', 'KardiaMobile')}  Enhanced Filter  Mains Filter: 60Hz  "
                       f"Scale: 25mm/s, 10mm/mV   Tags: {meta.get('tags', 'Sitting')}")
    h += _txt(500, 20, f"Page {page_no} of {n_pages}", 7)
    return h


def kardia_pdf(path, x_mv, fs_native=300.0, meta=None, leads=None, summary_strip=False, cal_pulse=False):
    """
    Render a Kardia-style PDF. `x_mv` = lead I at fs_native (1L) or `leads`
    = {"I": arr, "II": arr, ...} for a 6L layout (6 labelled rows per page).
    """
    meta = dict(meta or {})
    dur = len(x_mv) / fs_native if leads is None else len(next(iter(leads.values()))) / fs_native
    m, s = divmod(int(round(dur)), 60)
    meta.setdefault("duration_txt", f"{m} min {s} s" if m else f"{s}s")
    left = (612 - 566.7) / 2
    row_n = int(round(8.0 * fs_native))  # samples per row
    pages = []

    # summary page: average beat + RR plot (decoys) [+ optional duplicate 30-s strip]
    c = ""
    beat = np.asarray(x_mv if leads is None else leads["I"])[: int(fs_native)]
    bx = 360 + np.arange(len(beat)) / fs_native * PT_PER_S
    c += _trace(bx, 560 + beat * PT_PER_MV)
    c += _txt(360, 640, "Average Beat")
    rr_x = np.linspace(60, 300, 36)
    rr_y = 560 + 20 * np.sin(np.linspace(0, 6, 36))
    c += "q 0 0 0 RG 0.8 w " + " ".join(
        [f"{rr_x[0]:.2f} {rr_y[0]:.2f} m"] + [f"{a:.2f} {b:.2f} l" for a, b in zip(rr_x[1:], rr_y[1:])]) + " S Q\n"
    c += _txt(60, 640, "R-R Interval (0-30 s)")
    if summary_strip and leads is None:
        for r in range(3):
            seg = x_mv[r * row_n:(r + 1) * row_n]
            if len(seg) < 2:
                break
            yb = 420 - r * 110
            c += _grid(left, left + 566.7, yb - 45, yb + 45)
            c += _trace(left + np.arange(len(seg)) / fs_native * PT_PER_S, yb + seg * PT_PER_MV)
    pages.append(c)

    if leads is None:
        rows = [x_mv[i:i + row_n] for i in range(0, len(x_mv), row_n)]
        for p0 in range(0, len(rows), 4):
            c = ""
            for r, seg in enumerate(rows[p0:p0 + 4]):
                yb = 600 - r * 150
                c += _grid(left, left + 566.7, yb - 60, yb + 60)
                c += f"q 0.4 w 0.3 0.3 0.3 RG {left:.2f} {yb:.2f} m {left + 566.7:.2f} {yb:.2f} l S Q\n"
                if r < 3:
                    c += f"q 0.3 w 0.6 0.6 0.6 RG {left:.2f} {yb - 75:.2f} m {left + 566.7:.2f} {yb - 75:.2f} l S Q\n"
                xs = left + np.arange(len(seg)) / fs_native * PT_PER_S
                ys = yb + seg * PT_PER_MV
                if cal_pulse:  # 1 mV x 0.2 s square pulse drawn in the same path, then 1 mm gap
                    w = 0.2 * PT_PER_S
                    xs = np.concatenate([[left, left, left + w, left + w], xs + w + PT_PER_MM])
                    ys = np.concatenate([[yb, yb + PT_PER_MV, yb + PT_PER_MV, yb], ys])
                c += _trace(xs, ys)
                c += _txt(left, yb + 62, f"{(p0 + r) * 8} s", 7)
            pages.append(c)
    else:
        names = ["I", "II", "III", "aVR", "aVL", "aVF"]
        n_tot = len(leads["I"])
        for s0 in range(0, n_tot, row_n):
            c = ""
            for r, nm in enumerate(names):
                seg = leads[nm][s0:s0 + row_n]
                yb = 640 - r * 105
                c += _grid(left, left + 566.7, yb - 45, yb + 45)
                c += _trace(left + np.arange(len(seg)) / fs_native * PT_PER_S, yb + seg * PT_PER_MV)
                c += _txt(left + 2, yb + 30, nm, 9)
            pages.append(c)
    n_pages = len(pages)
    pages = [_header(meta, i + 1, n_pages) + c for i, c in enumerate(pages)]
    write_pdf(path, pages)
    return path


def rasterize_pdf(src, dst, dpi=200):
    """Turn a vector PDF into an image-only PDF (to exercise the raster fallback)."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(src)
    pages, images = [], {}
    for i in range(len(doc)):
        img = doc[i].render(scale=dpi / 72.0).to_pil().convert("RGB")
        w, h = img.size
        images[i] = ("Im0", w, h, img.tobytes())
        pages.append(f"q 612 0 0 792 0 0 cm /Im0 Do Q\n")
    write_pdf(dst, pages, images=images)
    return dst


def kardia_email(pdf_bytes, filename="ecg-20260930-081500.pdf", sender="patient@example.com",
                 to="ekg@example.org"):
    """An e-mail as the Kardia app would hand it to the phone's mail client."""
    from email.message import EmailMessage
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to
    msg["Subject"] = "EKG Recording"
    msg["Message-ID"] = "<synthetic-%s@example.com>" % filename
    msg.set_content("Please find my EKG recording attached.")
    msg.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename=filename)
    return msg.as_bytes()


def six_lead(lead_i, lead_ii):
    i, ii = np.asarray(lead_i), np.asarray(lead_ii)
    return {"I": i, "II": ii, "III": ii - i, "aVR": -(i + ii) / 2, "aVL": i - ii / 2, "aVF": ii - i / 2}
