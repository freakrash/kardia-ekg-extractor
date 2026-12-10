"""Detector stress benchmark on synthetic ECG with exact ground truth.

    python tools/validate_detector.py

Reports beat-detection sensitivity (Se) and positive predictivity (PPV) with a
+/-50 ms match window, and mean absolute errors of mean HR (bpm), RMSSD (ms)
and Fridericia QTc (ms) against the generator's ground truth.
Note: in "lead-off first 3 s" the beats inside the flat segment are deleted
from the signal but kept in the truth list, so Se < 100 % there is expected.
"""
import os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kardia_extract.synthetic import synth_ecg, _g
from kardia_extract.ecg_analysis import analyze
FS_N, FS = 300.0, 500.0

def score(det_t, true_t, tol=0.05):
    used = np.zeros(len(det_t), bool); tp = 0
    for t in true_t:
        j = np.argmin(np.abs(det_t - t)) if len(det_t) else None
        if j is not None and abs(det_t[j]-t) <= tol and not used[j]:
            used[j] = True; tp += 1
    fn = len(true_t) - tp; fp = len(det_t) - used.sum()
    return tp, fn, fp

def run(name, seeds=range(5), post=None, **kw):
    TP=FN=FP=0; e_hr=[]; e_rm=[]; e_q=[]
    for sd in seeds:
        x, tr = synth_ecg(seed=sd, **kw)
        tt = np.arange(len(x))/FS_N
        if post: x = post(x, tt, np.random.default_rng(100+sd), tr)
        t5 = np.arange(0, tt[-1], 1/FS)
        a = analyze(np.interp(t5, tt, x), FS)
        det = a.get("_fid", np.array([]))/FS
        tp, fn, fp = score(det, tr.r_times[(tr.r_times>0.3)&(tr.r_times<tt[-1]-0.3)])
        TP+=tp; FN+=fn; FP+=fp
        if "heart_rate" in a: e_hr.append(a["heart_rate"]["mean_bpm"]-tr.hr_mean)
        if not kw.get("af") and a.get("hrv",{}).get("rmssd_ms") is not None: e_rm.append(a["hrv"]["rmssd_ms"]-tr.rmssd)
        q = a.get("qt",{}).get("qtc_ms",{}).get("fridericia") if a.get("qt",{}).get("qtc_ms") else None
        if q and not kw.get("af"): e_q.append(q - tr.qt_median_ms/(tr.rr_for_qt_ms/1000)**(1/3))
    se, ppv = TP/(TP+FN), TP/max(1,TP+FP)
    f = lambda v: f"{np.mean(np.abs(v)):6.2f}" if v else "   n/a"
    print(f"{name:30s} beats={TP+FN:5d} Se={100*se:6.2f}% PPV={100*ppv:6.2f}%  |HR err|={f(e_hr)}  |RMSSD err|={f(e_rm)}  |QTcF err|={f(e_q)}")

def tall_t(x, tt, rng, tr):   # peaked T comparable to R
    for rt, k in zip(tr.r_times, tr.kinds):
        if k=="N": x = x + _g(tt-rt, 0.6, 0.27, 0.045)
    return x
def notched(x, tt, rng, tr): # RSR' notch -> split-beat risk
    for rt in tr.r_times: x = x + _g(tt-rt, 0.55, 0.045, 0.009)
    return x
def motion(x, tt, rng, tr):  # 4 motion artefact bursts of 0.6 s
    for c in rng.uniform(2, tt[-1]-2, 4):
        m = np.abs(tt-c) < 0.3
        x[m] += rng.normal(0, 0.6, m.sum()).cumsum()*0.05
    return x
def steps(x, tt, rng, tr):   # baseline jumps (finger repositioning)
    for c in rng.uniform(2, tt[-1]-2, 3): x = x + 0.8*(tt > c)
    return x
def flatstart(x, tt, rng, tr): # lead-off first 3 s
    x = x.copy(); x[tt<3] = 0; return x



def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    run("sinus 72, 30 s", duration_s=30)
    run("sinus 72, 5 min", duration_s=300, seeds=range(2))
    run("low QRS 0.25 mV", r_amp=0.25, t_amp=0.12, duration_s=60)
    run("tall peaked T (0.9 mV)", post=tall_t, duration_s=60)
    run("notched QRS (RSR')", post=notched, duration_s=60)
    run("heavy EMG 0.12 mV", emg_mv=0.12, noise_mv=0.03, duration_s=60)
    run("motion artefact bursts", post=motion, duration_s=60)
    run("baseline steps", post=steps, duration_s=60)
    run("lead-off first 3 s", post=flatstart, duration_s=60)
    run("PVC bigeminy (every 2nd)", pvc_every=2, duration_s=60)
    run("PVCs every 5", pvc_every=5, duration_s=60)
    run("AF ~100 bpm", af=True, hr=100, duration_s=60)
    run("AF ~140 bpm", af=True, hr=140, duration_s=60)
    run("brady 40", hr=40, duration_s=60)
    run("tachy 150", hr=150, duration_s=60)
    run("inverted + EMG", invert=True, emg_mv=0.06, duration_s=60)


if __name__ == "__main__":
    main()
