"""Single-lead ECG analysis: QRS detection, HR, HRV, QT/QTc.

QRS detection follows Elgendi (PLoS One 2013) with a local threshold, T-wave
rejection and search-back. Beats are re-aligned on the median QRS template so
every beat is timed at the same point (R/S jitter otherwise inflates RMSSD).
QT is measured on the median beat with the tangent method; per-beat QT is kept
as a cross-check.
"""
from __future__ import annotations

import numpy as np
from scipy import signal, ndimage

# ----------------------------------------------------------------------------
# filters
# ----------------------------------------------------------------------------

def _sos_filt(x, fs, kind, f, order=2):
    sos = signal.butter(order, f, btype=kind, fs=fs, output="sos")
    padlen = min(len(x) - 1, 3 * (2 * len(sos) + 1) * 10)
    return signal.sosfiltfilt(sos, x, padlen=max(padlen, 0))


def moving_average(x, n):
    n = max(1, int(round(n)))
    if n == 1:
        return x.copy()
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def baseline_median(x, fs):
    """Two-stage median filter baseline (200 ms then 600 ms) - preserves ST-T."""
    w1 = int(round(0.2 * fs)) | 1
    w2 = int(round(0.6 * fs)) | 1
    b = ndimage.median_filter(x, size=w1, mode="nearest")
    b = ndimage.median_filter(b, size=w2, mode="nearest")
    return b


def preprocess(x, fs):
    """Return dict of filtered versions of the raw single-lead ECG (mV)."""
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=np.nanmedian(x) if np.isfinite(x).any() else 0.0)
    clean = _sos_filt(x, fs, "bandpass", [0.5, 40.0], order=2)
    morph = x - baseline_median(x, fs)
    morph = _sos_filt(morph, fs, "lowpass", 40.0, order=4)
    return {"raw": x, "clean": clean, "morph": morph}


def artifact_mask(x, fs, factor=6.0, min_mv=1.5):
    """
    Seconds whose peak-to-peak amplitude is far above the recording's typical
    level (finger placement / movement). Real ectopic beats are a few times the
    normal QRS, not >6x, so they are not masked.
    """
    n, w = len(x), int(fs)
    mask = np.zeros(n, bool)
    nb = n // w
    if nb < 4:
        return mask
    env = np.array([np.ptp(x[i * w:(i + 1) * w]) for i in range(nb)])
    typ = np.median(env)
    bad = np.where((env > factor * typ) & (env > min_mv))[0]
    for i in bad:
        mask[max(0, (i - 1) * w + w // 2):min(n, (i + 1) * w + w // 2)] = True
    return mask


# ----------------------------------------------------------------------------
# R-peak detection
# ----------------------------------------------------------------------------

def _blocks(mask):
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _polarity(clean, locs, fs):
    """+1 if the dominant QRS deflection is positive, -1 if negative."""
    h = int(0.06 * fs)
    pos, neg = [], []
    for i in locs:
        a, b = max(0, i - h), min(len(clean), i + h + 1)
        seg = clean[a:b]
        base = np.median(clean[max(0, i - int(0.3 * fs)):min(len(clean), i + int(0.3 * fs))])
        pos.append(seg.max() - base)
        neg.append(base - seg.min())
    if not pos:
        return 1
    return 1 if np.median(pos) >= 0.8 * np.median(neg) else -1


def detect_r_peaks(clean, fs):
    """
    Detect QRS complexes. Returns (fiducial_indices_float, polarity, info).
    `clean` is the 0.5-40 Hz band-passed ECG.
    """
    n = len(clean)
    f = _sos_filt(clean, fs, "bandpass", [8.0, 20.0], order=3)
    y = f * f
    w1 = 0.097 * fs
    ma_qrs = moving_average(y, w1)
    ma_beat = moving_average(y, 0.611 * fs)
    # Elgendi offset beta*mean(y); computed over a 6-s local window so that
    # amplitude changes during the recording do not break detection.
    z_local = moving_average(y, 6.0 * fs) if n > 6 * fs else np.full(n, y.mean())
    thr1 = ma_beat + 0.08 * z_local
    starts, ends = _blocks(ma_qrs > thr1)
    cand = []
    for s, e in zip(starts, ends):
        if e - s < 0.75 * w1:
            continue
        cand.append(s + int(np.argmax(np.abs(f[s:e]))))
    cand = np.array(cand, dtype=int)
    if len(cand) < 2:
        return np.array([], float), 1, {"reason": "fewer than 2 QRS candidates"}

    pol = _polarity(clean, cand, fs)
    s_clean = pol * clean
    slope = np.abs(np.gradient(f))

    def localize(i):
        h = int(0.075 * fs)
        a, b = max(0, i - h), min(n, i + h + 1)
        return a + int(np.argmax(s_clean[a:b]))

    def energy(i):
        h = int(0.05 * fs)
        a, b = max(0, i - h), min(n, i + h + 1)
        return slope[a:b].max()

    peaks = [localize(i) for i in cand]
    # refractory 250 ms (keep the stronger) + T-wave rejection < 360 ms
    out = []
    for p in sorted(set(peaks)):
        if out and p - out[-1] < 0.25 * fs:
            if energy(p) > energy(out[-1]):
                out[-1] = p
            continue
        if out and p - out[-1] < 0.36 * fs and energy(p) < 0.5 * energy(out[-1]):
            continue
        out.append(p)
    peaks = np.array(out, dtype=int)

    # search-back for missed beats
    if len(peaks) >= 4:
        ref_energy = np.median(ma_qrs[peaks])
        added = True
        it = 0
        while added and it < 3:
            added, it = False, it + 1
            rr = np.diff(peaks)
            new = []
            for k in range(len(rr)):
                lo, hi = max(0, k - 4), min(len(rr), k + 5)
                med = np.median(rr[lo:hi])
                if rr[k] > 1.6 * med:
                    a = peaks[k] + int(0.25 * fs)
                    b = peaks[k + 1] - int(0.25 * fs)
                    if b <= a:
                        continue
                    j = a + int(np.argmax(ma_qrs[a:b]))
                    if ma_qrs[j] > 0.25 * ref_energy and ma_qrs[j] > ma_beat[j]:
                        new.append(localize(j))
            if new:
                peaks = np.unique(np.concatenate([peaks, new]))
                added = True

    fid = refine_fiducials(s_clean, peaks, fs)
    return fid, pol, {"n_candidates": int(len(cand))}


def refine_fiducials(s_clean, peaks, fs, half_win=0.08, max_lag=0.03):
    """
    Align each beat to the median QRS template by cross-correlation and return
    sub-sample fiducial positions (float indices). Beats that do not correlate
    keep their original position.
    """
    n = len(s_clean)
    h = int(half_win * fs)
    L = int(max_lag * fs)
    valid = [p for p in peaks if p - h - L >= 0 and p + h + L < n]
    if len(valid) < 3:
        return peaks.astype(float)
    segs = np.array([s_clean[p - h:p + h + 1] for p in valid])
    tmpl = np.median(segs, axis=0)
    tmpl = tmpl - tmpl.mean()
    tnorm = np.linalg.norm(tmpl) + 1e-12
    t_peak = int(np.argmax(tmpl))  # template fiducial (dominant-polarity peak)
    out = []
    for p in peaks:
        if p - h - L < 0 or p + h + L >= n:
            out.append(float(p))
            continue
        cc = np.empty(2 * L + 1)
        for j, lag in enumerate(range(-L, L + 1)):
            seg = s_clean[p + lag - h:p + lag + h + 1]
            seg = seg - seg.mean()
            cc[j] = np.dot(seg, tmpl) / (np.linalg.norm(seg) * tnorm + 1e-12)
        j = int(np.argmax(cc))
        if cc[j] < 0.7:
            # atypical beat (e.g. PVC): mark its largest deflection
            a0, b0 = max(0, p - h), min(n, p + h + 1)
            seg = s_clean[a0:b0]
            out.append(float(a0 + np.argmax(np.abs(seg - np.median(seg)))))
            continue
        frac = 0.0
        if 0 < j < len(cc) - 1:
            den = cc[j - 1] - 2 * cc[j] + cc[j + 1]
            if den < 0:
                frac = 0.5 * (cc[j - 1] - cc[j + 1]) / den
        lag = (j - L) + frac
        # fiducial = segment start + template peak position
        out.append(p + lag - h + t_peak)
    out = np.array(out)
    # keep order and spacing sane
    out = np.sort(out)
    keep = np.concatenate([[True], np.diff(out) > 0.2 * fs])
    return out[keep]


def beat_correlations(s_clean, fid, fs, half_win=0.08):
    """Correlation of each beat's QRS with the median QRS template."""
    n = len(s_clean)
    h = int(half_win * fs)
    idx = np.round(fid).astype(int)
    ok = (idx - h >= 0) & (idx + h < n)
    corr = np.full(len(idx), np.nan)
    if ok.sum() < 3:
        return corr
    segs = np.array([s_clean[i - h:i + h + 1] for i in idx[ok]])
    tmpl = np.median(segs, axis=0)
    tmpl -= tmpl.mean()
    for k, i in enumerate(idx):
        if ok[k]:
            seg = s_clean[i - h:i + h + 1] - s_clean[i - h:i + h + 1].mean()
            corr[k] = np.dot(seg, tmpl) / (np.linalg.norm(seg) * np.linalg.norm(tmpl) + 1e-12)
    return corr


def prune_noise_beats(fid, s_clean, fs, corr_max=0.5, tol=0.20, max_rounds=10):
    """
    Drop detections that are noise rather than beats: the complex does not look
    like the patient's own QRS (template correlation < corr_max) AND taking it
    out does not open a gap longer than a normal RR interval. A genuine
    premature beat is followed by a pause, so removing it would leave a gap of
    ~2x normal and it is kept; runs of noise spikes are removed one by one.
    """
    fid = np.asarray(fid, float)
    for _ in range(max_rounds):
        if len(fid) < 6:
            break
        corr = np.nan_to_num(beat_correlations(s_clean, fid, fs), nan=1.0)
        t = fid / fs
        rr = np.diff(t)
        # reference RR from intervals between two well-formed beats only, so a
        # burst of noise spikes cannot drag the local median down
        good = corr >= 0.7
        gg = good[:-1] & good[1:]
        ref_t, ref_rr = (t[:-1] + rr / 2)[gg], rr[gg]
        if len(ref_rr) < 3:
            break
        # QRS size (peak-to-peak within +/-50 ms): small complexes that only
        # partly resemble the template are also suspects
        h = int(0.05 * fs)
        ptp = np.array([np.ptp(s_clean[max(0, int(f) - h):int(f) + h + 1]) for f in fid])
        small = ptp < 0.5 * np.median(ptp[good]) if good.any() else np.zeros(len(fid), bool)
        suspect = (corr < corr_max) | (small & (corr < 0.85))
        drop = set()
        for i in np.argsort(corr):
            if not suspect[i]:
                continue
            if i == 0 or i == len(fid) - 1 or i in drop or (i - 1) in drop or (i + 1) in drop:
                continue
            near = np.abs(ref_t - t[i]) <= 15.0
            med = np.median(ref_rr[near]) if near.sum() >= 3 else np.median(ref_rr)
            merged = t[i + 1] - t[i - 1]
            if merged <= (1 + tol) * med:
                drop.add(int(i))
        if not drop:
            break
        fid = np.delete(fid, sorted(drop))
    return fid


# ----------------------------------------------------------------------------
# RR / NN
# ----------------------------------------------------------------------------

def classify_rr(rr_ms, rel_tol=0.20, lo=250.0, hi=2000.0, half=5):
    """Valid (NN) mask for each RR interval: physiological limits + 20 % local-median rule."""
    rr = np.asarray(rr_ms, float)
    n = len(rr)
    valid = (rr >= lo) & (rr <= hi)
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        neigh = np.r_[rr[a:i], rr[i + 1:b]]
        neigh = neigh[(neigh >= lo) & (neigh <= hi)]
        if len(neigh) >= 2:
            med = np.median(neigh)
            if abs(rr[i] - med) > rel_tol * med:
                valid[i] = False
    return valid


def hrv_time_domain(rr_ms, valid):
    rr = np.asarray(rr_ms, float)
    nn = rr[valid]
    pair = valid[:-1] & valid[1:]
    d = np.diff(rr)[pair]
    res = {"n_nn": int(len(nn)), "n_successive_pairs": int(len(d))}
    if len(nn) < 3:
        return res
    mean_nn = nn.mean()
    sdnn = nn.std(ddof=1)
    res.update(mean_nn_ms=mean_nn, sdnn_ms=sdnn, cvnn_pct=100 * sdnn / mean_nn,
               hr_from_nn_bpm=60000.0 / mean_nn)
    if len(d) >= 2:
        rmssd = float(np.sqrt(np.mean(d ** 2)))
        sdsd = float(d.std(ddof=1))
        sd1 = np.sqrt(0.5) * sdsd
        sd2_sq = 2 * sdnn ** 2 - 0.5 * sdsd ** 2
        res.update(rmssd_ms=rmssd, ln_rmssd=float(np.log(rmssd)) if rmssd > 0 else None,
                   sdsd_ms=sdsd,
                   pnn50_pct=100.0 * np.mean(np.abs(d) > 50.0),
                   pnn20_pct=100.0 * np.mean(np.abs(d) > 20.0),
                   sd1_ms=float(sd1), sd2_ms=float(np.sqrt(sd2_sq)) if sd2_sq > 0 else None)
    return res


def hrv_frequency_domain(beat_t_s, rr_ms, valid, min_duration_s=120.0, fs_interp=4.0):
    """Welch PSD of the (ectopic-interpolated) NN tachogram. None if too short/irregular."""
    rr = np.asarray(rr_ms, float)
    t = np.asarray(beat_t_s, float)[1:]  # time of the beat that closes each interval
    if len(rr) < 10 or t[-1] - t[0] < min_duration_s:
        return None
    if valid.mean() < 0.8:
        return None
    rr_c = rr.copy()
    rr_c[~valid] = np.interp(t[~valid], t[valid], rr[valid])
    tt = np.arange(t[0], t[-1], 1.0 / fs_interp)
    from scipy.interpolate import CubicSpline
    x = CubicSpline(t, rr_c)(tt)
    x = signal.detrend(x, type="linear")
    nper = int(min(len(x), 256))
    f, p = signal.welch(x, fs=fs_interp, window="hann", nperseg=nper, noverlap=nper // 2,
                        detrend=False, scaling="density")

    def band(lo, hi):
        m = (f >= lo) & (f < hi)
        return float(np.trapezoid(p[m], f[m])) if m.sum() > 1 else 0.0

    vlf, lf, hf = band(0.0033, 0.04), band(0.04, 0.15), band(0.15, 0.40)
    tot = vlf + lf + hf
    return {"window_s": float(t[-1] - t[0]), "vlf_ms2": vlf, "lf_ms2": lf, "hf_ms2": hf,
            "total_power_ms2": tot,
            "lf_nu": 100 * lf / (lf + hf) if lf + hf > 0 else None,
            "hf_nu": 100 * hf / (lf + hf) if lf + hf > 0 else None,
            "lf_hf_ratio": lf / hf if hf > 0 else None,
            "method": "Welch PSD of 4 Hz cubic-spline NN tachogram (ectopics interpolated)"}


# ----------------------------------------------------------------------------
# QT delineation
# ----------------------------------------------------------------------------

def _seg(x, center, a_s, b_s, fs):
    """Extract x on a fine grid around a float index `center` (sub-sample aligned)."""
    off = np.arange(int(round(-a_s * fs)), int(round(b_s * fs)) + 1)
    pos = center + off
    if pos[0] < 0 or pos[-1] > len(x) - 1:
        return None
    return np.interp(pos, np.arange(len(x)), x)


def delineate(beat, fs, r_idx, rr_s):
    """
    Delineate one (median or single) beat whose dominant-polarity peak sits at r_idx.
    Returns dict with indices (float) relative to `beat` or None on failure.
    """
    b = np.asarray(beat, float)
    d = np.gradient(b) * fs  # mV/s
    n = len(b)
    ms = lambda v: int(round(v * fs / 1000.0))

    # isoelectric level: flattest 20 ms window in [R-160, R-30] ms
    a, z = max(0, r_idx - ms(160)), max(1, r_idx - ms(30))
    w = max(2, ms(20))
    best, iso = np.inf, np.median(b[a:z]) if z > a else 0.0
    for s in range(a, max(a + 1, z - w)):
        v = np.mean(np.abs(d[s:s + w]))
        if v < best:
            best, iso = v, float(np.mean(b[s:s + w]))
    qrs_amp = float(np.max(b[max(0, r_idx - ms(60)):r_idx + ms(60)]) -
                    np.min(b[max(0, r_idx - ms(60)):r_idx + ms(60)]))
    if qrs_amp <= 0:
        return None

    # QRS onset
    up_a = max(0, r_idx - ms(70))
    i_up = up_a + int(np.argmax(np.abs(d[up_a:r_idx + 1])))
    dmax = abs(d[i_up])
    slope_thr, amp_thr = 0.05 * dmax, 0.05 * qrs_amp
    q_on = None
    for i in range(i_up, max(0, r_idx - ms(150)), -1):
        if abs(d[i]) < slope_thr and abs(b[i] - iso) < amp_thr:
            q_on = i
            break
    if q_on is None:
        return None
    # sub-sample refinement on |d| crossing
    if q_on + 1 < n and abs(d[q_on + 1]) != abs(d[q_on]):
        fr = (slope_thr - abs(d[q_on])) / (abs(d[q_on + 1]) - abs(d[q_on]))
        q_on = q_on + float(np.clip(fr, 0, 1))

    # J point (QRS end): after R, past the last steep segment within 120 ms
    zone_end = min(n - 1, r_idx + ms(120))
    steep = np.flatnonzero(np.abs(d[r_idx:zone_end]) > 0.15 * dmax)
    last_steep = r_idx + (steep[-1] if len(steep) else 0)
    j_pt = last_steep
    for i in range(last_steep, zone_end):
        if abs(d[i]) < 0.08 * dmax:
            j_pt = i
            break

    # T wave search window
    t_a = int(max(j_pt + ms(40), r_idx + ms(100)))
    t_b = int(min(n - 2, r_idx + ms(min(620.0, 0.70 * rr_s * 1000.0 + 40))))
    if t_b - t_a < ms(60):
        return None
    seg = b[t_a:t_b] - iso
    i_max, i_min = int(np.argmax(seg)), int(np.argmin(seg))
    a_max, a_min = seg[i_max], -seg[i_min]
    # dominant lobe; for biphasic T use the terminal lobe if it is substantial
    if a_max >= a_min:
        lobe, tp, amp = +1, t_a + i_max, a_max
        if i_min > i_max and a_min >= 0.4 * a_max:
            lobe, tp, amp = -1, t_a + i_min, a_min
    else:
        lobe, tp, amp = -1, t_a + i_min, a_min
        if i_max > i_min and a_max >= 0.4 * a_min:
            lobe, tp, amp = +1, t_a + i_max, a_max
    # tangent at steepest descent back towards baseline after the T peak
    tail_b = int(min(n - 2, tp + ms(200)))
    if tail_b - tp < 3:
        return None
    dd = lobe * d[tp:tail_b]
    i_s = tp + int(np.argmin(dd))  # most negative slope towards baseline
    slope = d[i_s]
    if lobe * slope >= 0 or abs(slope) < 1e-6:
        return None
    t_end = i_s + (iso - b[i_s]) / (slope / fs)  # slope is mV/s -> mV/sample
    method = "tangent"
    if not (tp < t_end < tp + ms(250)):
        # fallback: return to within 10 % of T amplitude
        rel = np.abs(b[tp:tail_b] - iso) < 0.10 * amp
        k = np.flatnonzero(rel)
        if not len(k):
            return None
        t_end, method = float(tp + k[0]), "threshold"
    return {"iso": iso, "q_on": float(q_on), "j": float(j_pt), "t_peak": float(tp),
            "t_end": float(t_end), "t_amp": float(lobe * amp), "qrs_amp": qrs_amp,
            "tangent_idx": float(i_s), "tangent_slope": float(slope), "t_end_method": method}


def qtc_values(qt_ms, rr_ms):
    rr_s = rr_ms / 1000.0
    hr = 60000.0 / rr_ms
    return {"fridericia": qt_ms / rr_s ** (1 / 3),
            "bazett": qt_ms / np.sqrt(rr_s),
            "framingham": qt_ms + 154.0 * (1.0 - rr_s),
            "hodges": qt_ms + 1.75 * (hr - 60.0)}


def qt_analysis(morph, s_clean, fid, rr_ms, valid_rr, corr, fs, polarity):
    """Median-beat QT with per-beat cross-check."""
    res = {"qt_ms": None, "flags": []}
    n_beats = len(fid)
    if n_beats < 4:
        res["flags"].append("too_few_beats")
        return res
    # a beat is usable if both adjoining intervals are NN and its QRS matches the template
    usable = np.zeros(n_beats, bool)
    for k in range(1, n_beats - 1):
        usable[k] = valid_rr[k - 1] and valid_rr[k] and (np.nan_to_num(corr[k]) >= 0.85)
    idx = np.flatnonzero(usable)
    if len(idx) < 5:
        res["flags"].append("too_few_typical_beats")
        return res
    rr_used = np.array([rr_ms[k - 1] for k in idx])
    rr_med = float(np.median(rr_used)) / 1000.0
    pre = min(0.30, 0.45 * rr_med)
    post = min(0.70, max(0.35, rr_med - 0.10))
    sig = polarity * morph  # analyse with dominant QRS positive; T sign follows
    segs = [s for s in (_seg(sig, fid[k], pre, post, fs) for k in idx) if s is not None]
    if len(segs) < 5:
        res["flags"].append("too_few_typical_beats")
        return res
    segs = np.array(segs)
    tmpl = np.median(segs, axis=0)
    r_idx = int(round(pre * fs))
    # re-centre on the template peak (sub-sample alignment already done)
    w = int(0.02 * fs)
    r_idx = r_idx - w + int(np.argmax(tmpl[r_idx - w:r_idx + w + 1]))
    dl = delineate(tmpl, fs, r_idx, rr_med)
    if dl is None:
        res["flags"].append("t_wave_end_not_found")
        return res
    to_ms = 1000.0 / fs
    qt = (dl["t_end"] - dl["q_on"]) * to_ms
    qrs = (dl["j"] - dl["q_on"]) * to_ms
    # amplitude in mV in the original polarity
    t_amp_mv = dl["t_amp"] * polarity
    # noise: residual of individual beats vs template in the ST-T region
    a, b = int(dl["j"]), int(min(len(tmpl) - 1, dl["t_end"] + 0.04 * fs))
    resid = segs[:, a:b] - tmpl[a:b]
    noise_rms = float(np.sqrt(np.mean(resid ** 2))) if b > a else np.nan

    # per-beat cross-check (lightly smoothed)
    sig_s = _sos_filt(sig, fs, "lowpass", 25.0, order=2)
    per = []
    for k in idx:
        s = _seg(sig_s, fid[k], pre, post, fs)
        if s is None:
            continue
        d1 = delineate(s, fs, r_idx, rr_ms[k - 1] / 1000.0)
        if d1 is None:
            continue
        # template-guided: on a single noisy beat the T-end search can run into
        # the next P wave, so only accept fiducials close to the median-beat ones
        if abs(d1["t_end"] - dl["t_end"]) * to_ms > 80 or abs(d1["q_on"] - dl["q_on"]) * to_ms > 30:
            continue
        q1 = (d1["t_end"] - d1["q_on"]) * to_ms
        if 200 <= q1 <= 700:
            per.append(q1)
    per = np.array(per)

    res.update({
        "qt_ms": qt, "rr_ms": rr_med * 1000.0, "qrs_duration_ms": qrs,
        "qtc_ms": qtc_values(qt, rr_med * 1000.0), "primary_qtc": "fridericia",
        "t_wave_amplitude_mv": t_amp_mv, "qrs_amplitude_mv": dl["qrs_amp"],
        "beats_used": int(len(segs)), "t_end_method": dl["t_end_method"],
        "template_noise_rms_mv": noise_rms,
        "per_beat": {"n": int(len(per)),
                     "median_qt_ms": float(np.median(per)) if len(per) else None,
                     "iqr_qt_ms": [float(np.percentile(per, 25)), float(np.percentile(per, 75))] if len(per) else None,
                     "sd_qt_ms": float(per.std(ddof=1)) if len(per) > 2 else None},
        "_template": tmpl, "_delineation": dl, "_pre_s": pre, "_r_idx": r_idx,
    })
    if not (200 <= qt <= 700):
        res["flags"].append("qt_implausible_not_reported")
        res["qt_ms"] = None
        res["qtc_ms"] = None
    if abs(t_amp_mv) < 0.10:
        res["flags"].append("low_t_wave_amplitude")
    if len(segs) < 8:
        res["flags"].append("few_beats_in_template")
    if len(per) >= 5 and res["qt_ms"] is not None and abs(np.median(per) - qt) > 30:
        res["flags"].append("per_beat_vs_median_beat_discrepancy")
    if np.isfinite(noise_rms) and abs(t_amp_mv) > 0 and noise_rms > 0.5 * abs(t_amp_mv):
        res["flags"].append("noisy_st_t_segment")
    # withhold QT that the data do not support, rather than show a number
    why = []
    if len(segs) < 10:
        why.append("fewer than 10 beats in the median beat")
    if len(segs) and len(per) / len(segs) < 0.10:
        why.append("fewer than 10% of single beats agree with the median-beat fiducials")
    if "low_t_wave_amplitude" in res["flags"] and "noisy_st_t_segment" in res["flags"]:
        why.append("T wave < 0.10 mV in a noisy ST-T segment")
    if why and res["qt_ms"] is not None:
        res["flags"].append("qt_withheld_unreliable")
        res["withheld_reason"] = "; ".join(why)
        res["qt_ms"] = None
        res["qtc_ms"] = None
    if res.get("rr_ms") and res["rr_ms"] < 500:
        # > 120 bpm: the next P wave rides on the T wave and biases the tangent end-point
        res["flags"].append("high_heart_rate_qt_less_reliable")
    return res


def window_measures(a, fs, t0, t1, t_peak_offset_s=None):
    """
    Mean NN interval and T-wave amplitude (median beat, isoelectric-referenced,
    original polarity) for beats inside [t0, t1) seconds of the recording.
    With t_peak_offset_s the amplitude is read at the whole-recording T-peak
    latency, which is far steadier on ~10 noisy beats than re-detecting the peak.
    """
    out = {"t_start_s": round(float(t0), 2), "t_end_s": round(float(t1), 2),
           "mean_rr_ms": None, "n_intervals": 0, "t_wave_amplitude_mv": None, "n_beats_t": 0}
    fid = a.get("_fid")
    if fid is None or len(fid) < 4:
        return out
    t, rr, valid, pp, pol = fid / fs, a["_rr"], a["_valid"], a["_pp"], a["_pol"]
    iv = (t[1:] >= t0) & (t[1:] < t1) & valid
    out["n_intervals"] = int(iv.sum())
    if iv.sum() >= 3:
        out["mean_rr_ms"] = float(rr[iv].mean())
    corr = np.nan_to_num(beat_correlations(pol * pp["clean"], fid, fs))
    idx = [k for k in range(1, len(fid) - 1)
           if t0 <= t[k] < t1 and valid[k - 1] and valid[k] and corr[k] >= 0.85]
    if len(idx) < 4:
        return out
    rr_med = float(np.median([rr[k - 1] for k in idx])) / 1000.0
    pre, post = min(0.30, 0.45 * rr_med), min(0.70, max(0.35, rr_med - 0.10))
    sig = pol * pp["morph"]
    segs = [x for x in (_seg(sig, fid[k], pre, post, fs) for k in idx) if x is not None]
    if len(segs) < 4:
        return out
    tmpl = np.median(np.array(segs), axis=0)
    r_idx = int(round(pre * fs))
    w = int(0.02 * fs)
    r_idx = r_idx - w + int(np.argmax(tmpl[r_idx - w:r_idx + w + 1]))
    dl = delineate(tmpl, fs, r_idx, rr_med)
    if t_peak_offset_s is not None:
        iso = dl["iso"] if dl is not None else float(np.median(tmpl[max(0, r_idx - int(0.12 * fs)):r_idx - int(0.06 * fs)]))
        c = r_idx + int(round(t_peak_offset_s * fs))
        h = int(0.01 * fs)
        if h <= c < len(tmpl) - h:
            out["t_wave_amplitude_mv"] = float((tmpl[c - h:c + h + 1].mean() - iso) * pol)
            out["n_beats_t"] = len(segs)
    elif dl is not None:
        out["t_wave_amplitude_mv"] = float(dl["t_amp"] * pol)
        out["n_beats_t"] = len(segs)
    return out


# ----------------------------------------------------------------------------
# top level
# ----------------------------------------------------------------------------

def analyze(sig_mv, fs, kardia_determination=None):
    """Full analysis of one lead. Returns a JSON-able dict plus private arrays (keys starting with '_')."""
    sig_mv = np.asarray(sig_mv, float)
    dur = len(sig_mv) / fs
    out = {"duration_s": dur, "fs_hz": fs, "flags": []}
    if dur < 5:
        out["flags"].append("recording_too_short")
        return out
    pp = preprocess(sig_mv, fs)
    art = artifact_mask(pp["clean"], fs)
    if art.any():
        # blank artefact seconds with short cosine ramps so the filters see no step
        g = (~art).astype(float)
        k = int(0.1 * fs)
        g = np.convolve(g, np.hanning(2 * k + 1) / np.hanning(2 * k + 1).sum(), mode="same")
        for key in ("clean", "morph"):
            pp[key] = pp[key] * g
        out["artifact_seconds_excluded"] = round(float(art.sum() / fs), 1)
        out["flags"].append("artifact_segments_excluded")
    fid, pol, info = detect_r_peaks(pp["clean"], fs)
    n_raw = len(fid)
    fid = prune_noise_beats(fid, pol * pp["clean"], fs)
    out["polarity"] = "normal" if pol > 0 else "inverted"
    if pol < 0:
        out["flags"].append("inverted_qrs_polarity")
    if len(fid) < 3:
        out["flags"].append("no_reliable_qrs_detection")
        return out
    t = fid / fs
    rr = np.diff(t) * 1000.0
    valid = classify_rr(rr)
    clean_iv = np.ones(len(rr), bool)
    if art.any():
        for i in range(len(rr)):
            if art[int(fid[i]):int(fid[i + 1]) + 1].any():
                clean_iv[i] = False
        valid &= clean_iv
    corr = beat_correlations(pol * pp["clean"], fid, fs)

    inst_hr = 60000.0 / rr
    hr = {"n_beats": int(len(fid)),
          "mean_bpm": float(60000.0 / rr[clean_iv].mean()) if clean_iv.any() else None,
          "median_bpm": float(np.median(inst_hr)),
          "min_bpm": float(np.percentile(inst_hr, 2)) if len(rr) > 10 else float(inst_hr.min()),
          "max_bpm": float(np.percentile(inst_hr, 98)) if len(rr) > 10 else float(inst_hr.max())}
    m30 = t <= t[0] + 30.0
    if m30.sum() >= 3 and dur > 35:
        iv = m30[1:] & clean_iv
        if iv.sum() >= 2:
            hr["first_30s_bpm"] = float(60000.0 / rr[iv].mean())
    out["heart_rate"] = hr

    excl = 1.0 - valid.mean()
    hrv = hrv_time_domain(rr, valid)
    hrv["window_s"] = float(t[-1] - t[0])
    hrv["excluded_intervals_pct"] = 100.0 * excl
    w = hrv["window_s"]
    hrv["reliability"] = ("standard short-term (>= 4 min)" if w >= 240 else
                          "short (1-4 min): time-domain only" if w >= 60 else
                          "ultra-short (< 1 min): RMSSD most robust; SDNN/pNN50 indicative only")
    hrv["frequency_domain"] = hrv_frequency_domain(t, rr, valid)
    irregular = excl > 0.25 or (kardia_determination and "fibrillation" in kardia_determination.lower())
    if irregular:
        out["flags"].append("irregular_rhythm_or_frequent_ectopy")
    if excl > 0.10:
        out["flags"].append("many_excluded_intervals")
    out["hrv"] = hrv

    qt = qt_analysis(pp["morph"], pp["clean"], fid, rr, valid, corr, fs, pol)
    if irregular and qt.get("qt_ms") is not None:
        qt["flags"].append("irregular_rhythm_qt_less_reliable")
    out["qt"] = qt
    out["beats"] = {"low_template_correlation": int(np.sum(np.nan_to_num(corr) < 0.7)),
                    "noise_detections_removed": int(n_raw - len(fid))}
    out["_fid"] = fid
    out["_rr"], out["_valid"], out["_pp"], out["_pol"] = rr, valid, pp, pol
    if dur >= 25:
        off = None
        qd = out.get("qt", {})
        if qd.get("_delineation") is not None and qd.get("_r_idx") is not None:
            off = (qd["_delineation"]["t_peak"] - qd["_r_idx"]) / fs
        out["windows"] = {"first_10s": window_measures(out, fs, 0.0, 10.0, off),
                          "last_10s": window_measures(out, fs, dur - 10.0, dur, off)}
    out["_rr"] = rr
    out["_valid"] = valid
    out["_pp"] = pp
    out["_pol"] = pol
    return out
