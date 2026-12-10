"""Quality-assurance figure so a clinician can verify every automated measurement."""
from __future__ import annotations

import numpy as np


def qa_figure(path, analysis, fs, lead, title_text, strip_seconds=10.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pp = analysis.get("_pp")
    fid = analysis.get("_fid")
    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1.25], hspace=0.55, wspace=0.3)
    fig.suptitle(title_text, fontsize=11, x=0.01, ha="left")

    def ecg_axes(ax, t0, t1, step=0.2):
        ax.set_xlim(t0, t1)
        for xv in np.arange(np.ceil(t0 / step) * step, t1, step):
            ax.axvline(xv, color="#f4c2c8", lw=0.6, zorder=0)
        ax.set_facecolor("#fff8f8")
        ax.tick_params(labelsize=7)

    if pp is not None:
        x = pp["clean"]
        t = np.arange(len(x)) / fs
        valid = analysis["_valid"]
        beat_ok = np.ones(len(fid), bool)
        for k in range(len(fid)):
            l = valid[k - 1] if k > 0 else True
            r = valid[k] if k < len(valid) else True
            beat_ok[k] = l and r
        for i in range(3):
            ax = fig.add_subplot(gs[i, :])
            t0, t1 = i * strip_seconds, (i + 1) * strip_seconds
            if t0 >= t[-1]:
                ax.axis("off")
                continue
            m = (t >= t0) & (t < t1)
            ecg_axes(ax, t0, t1)
            ax.plot(t[m], x[m], color="k", lw=0.7)
            sel = (fid / fs >= t0) & (fid / fs < t1)
            fi = fid[sel]
            yv = np.interp(fi, np.arange(len(x)), x)
            ax.plot(fi[beat_ok[sel]] / fs, yv[beat_ok[sel]], "o", ms=4, mfc="none", mec="#1a9850")
            ax.plot(fi[~beat_ok[sel]] / fs, yv[~beat_ok[sel]], "x", ms=6, color="#d73027")
            ax.set_ylabel("mV", fontsize=7)
            if i == 0:
                ax.set_title(f"Lead {lead}, first {3 * strip_seconds:.0f} s  (o = NN beat, x = beat next to excluded interval)",
                             fontsize=8, loc="left")

        ax = fig.add_subplot(gs[3, 0:2])
        rr = analysis["_rr"]
        tb = fid[1:] / fs
        ax.plot(tb[valid], rr[valid], ".", ms=4, color="#1a9850", label="NN")
        ax.plot(tb[~valid], rr[~valid], "x", ms=5, color="#d73027", label="excluded")
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel("RR (ms)", fontsize=8)
        h = analysis.get("hrv", {})
        hr = analysis.get("heart_rate", {})
        txt = (f"HR {hr.get('mean_bpm', float('nan')):.0f} bpm   SDNN {h.get('sdnn_ms', float('nan')):.1f} ms   "
               f"RMSSD {h.get('rmssd_ms', float('nan')):.1f} ms   pNN50 {h.get('pnn50_pct', float('nan')):.1f} %   "
               f"excluded {h.get('excluded_intervals_pct', 0):.0f} %")
        ax.set_title("Tachogram  -  " + txt, fontsize=8, loc="left")
        ax.legend(fontsize=7, loc="upper right")
        ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[3, 2])
    q = analysis.get("qt", {})
    tm = q.get("_template")
    if tm is not None:
        # the analysis runs with the dominant QRS made positive; draw the true lead polarity
        sgn = float(analysis.get("_pol", 1) or 1)
        tm = sgn * np.asarray(tm)
        dl = dict(q["_delineation"])
        dl["iso"] *= sgn
        dl["tangent_slope"] *= sgn
        tt = (np.arange(len(tm)) / fs - q["_pre_s"]) * 1000
        ecg_axes(ax, tt[0], tt[-1], step=200.0)
        ax.set_xlim(tt[0], tt[-1])
        ax.plot(tt, tm, "k", lw=1.2)
        ax.axhline(dl["iso"], color="#4575b4", lw=0.8, ls="--")
        to = lambda i: (i / fs - q["_pre_s"]) * 1000
        for key, col in (("q_on", "#d73027"), ("t_end", "#d73027"), ("t_peak", "#fc8d59")):
            ax.axvline(to(dl[key]), color=col, lw=1)
        i_s = dl["tangent_idx"]
        b_s = np.interp(i_s, np.arange(len(tm)), tm)
        xs = np.linspace(to(i_s) - 40, to(dl["t_end"]) + 20, 10)
        ax.plot(xs, b_s + dl["tangent_slope"] * (xs - to(i_s)) / 1000, color="#4575b4", lw=1)
        qtc = q.get("qtc_ms") or {}
        qt_txt = f"{q['qt_ms']:.0f}" if q.get("qt_ms") else "withheld"
        ax.set_title(f"Median beat ({q.get('beats_used', 0)} beats)\nQT {qt_txt} ms  QTcF "
                     f"{qtc.get('fridericia', float('nan')):.0f}  QTcB {qtc.get('bazett', float('nan')):.0f} ms",
                     fontsize=8, loc="left")
        ax.set_xlabel("ms from main QRS deflection", fontsize=8)
    else:
        ax.text(0.5, 0.5, "QT not measured\n" + ", ".join(q.get("flags", [])), ha="center", va="center", fontsize=8)
        ax.axis("off")
    flags = analysis.get("flags", []) + (q.get("flags", []) if q else [])
    fig.text(0.01, 0.01, "Automated measurements for clinician review - not an interpretation or diagnosis. "
             + ("Flags: " + ", ".join(flags) if flags else "No quality flags."), fontsize=7.5, color="#444")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path
