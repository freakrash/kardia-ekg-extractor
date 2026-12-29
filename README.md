# kardia_extract, HR, HRV and QT from KardiaMobile PDFs sent by e-mail

Version 1.1.0 · Python 3.9+ · dependencies: numpy, scipy, pdfplumber, pypdfium2, matplotlib (all permissive licences)

---

## 1. What it does

```
Patient records EKG in Kardia app
   └─> "Email to provider"  ─>  phone mail app sends the Kardia PDF
         └─> dedicated mailbox  (e.g. ekg@example.org)
               └─> kardia_extract poll   (IMAP, every 2 min)
                     ├─ sender allowlist → patient ID
                     ├─ PDF → full-length waveform (vector trace, 300 Hz)
                     ├─ HR · HRV · QT/QTc  + quality flags
                     ├─ result.json · ecg_lead_I.csv · beats.csv · qa_plot.png
                     ├─ SQLite results table (one row per recording)
                     └─ optional: signed JSON POST to the website, receipt e-mail to patient
```

Key points:

* **No image digitising for normal Kardia exports.** The rhythm strip inside a Kardia PDF is vector line art in which every point is one ECG sample (300 Hz). The extractor reads those points directly, so the signal is recovered exactly, not estimated from pixels. A raster fallback handles scanned or re-printed strips.
* **The whole recording is analysed**, not only the first 30 s. Kardia's own determination, R-R plot and average beat cover only the first 30 s even for a 5-minute recording. A 5-minute recording therefore gives standard short-term HRV, including the frequency domain.
* **Measurements only.** The output contains numbers and data-quality flags. It never labels a recording normal/abnormal and never produces a diagnosis.
* **No names or dates of birth leave the PDF.** Identifiers printed on Kardia pages are used only to create a salted, non-reversible `patient_ref`; they are not written to JSON, CSV, the database or the webhook unless `STORE_IDENTIFIERS=1`.

## 2. Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python -m kardia_extract selftest                 # synthetic end-to-end check with ground truth, ~30 s
python -m kardia_extract process my_ekg.pdf --out results
python -m kardia_extract batch  /path/to/folder_of_pdfs --out results   # + results/summary.csv
python -m unittest discover -s tests -v           # 23 unit tests
python tools/validate_detector.py                 # detector stress benchmark, ~2 min
```

The same 23 tests run in GitHub Actions on every push and pull request (`.github/workflows/tests.yml`, Python 3.11, `requirements.txt` only). They use synthetic ECGs and PDFs, so no real recordings are needed.

`process` and `batch` print a table, stated vs recovered duration, Kardia's printed HR vs the recomputed HR over the same first 30 s, HR over the full recording, RMSSD, SDNN, QT, QTcF and flags, and write a folder per recording.

## 3. E-mail set-up (server)

1. **Create a dedicated mailbox** used for nothing else (e.g. `ekg@example.org`). Use a provider that will sign a data-processing / business-associate agreement for health data (Google Workspace and Microsoft 365 both offer this). Patients' PDFs carry their name and date of birth.
2. **Copy `.env.example` to `.env`** and fill in IMAP settings.
   * Gmail / Google Workspace: `IMAP_HOST=imap.gmail.com`, an *app password* for `IMAP_PASSWORD`.
   * Microsoft 365: basic auth is disabled; put an OAuth2 access token in `IMAP_OAUTH2_TOKEN` (XOAUTH2 is supported).
   * Host mail on the website's domain (cPanel etc.): the host's IMAP server, port 993.
3. **Register patients** in `allowed_senders.csv` (`email,patient_id`). Mail from any other address is not processed and is recorded as `rejected_sender`. Leave `ALLOWED_SENDERS_FILE` empty only for testing.
4. **Test once:** `python -m kardia_extract poll --once`
5. **Run continuously**, any one of:
   * `docker build -t kardia-extract . && docker run -d --restart unless-stopped --env-file .env -v $PWD/kardia_data:/app/kardia_data kardia-extract`
   * cron: `*/5 * * * * cd /opt/kardia_extract && .venv/bin/python -m kardia_extract poll --once >> poll.log 2>&1`
   * systemd service running `python -m kardia_extract poll`

**Patient instructions** (for the participant sheet): record in the Kardia app → open the recording → *Share / Email* → send to the programme address. Recordings of up to 5 minutes are supported; 5 minutes is recommended for HRV.

How mail is handled: messages are read with `BODY.PEEK`, handled exactly once (ledger keyed by Message-ID), each PDF exactly once (SHA-256, a re-sent PDF is reported as `duplicate`), then flagged *Seen* and optionally moved to `IMAP_PROCESSED_FOLDER` / `IMAP_FAILED_FOLDER`. **The program never deletes mail.** A failing PDF is logged and recorded; the poller keeps running.

### Website integration (optional)

Set `WEBHOOK_URL` and `WEBHOOK_SECRET`: each processed recording is POSTed as JSON with header `X-Kardia-Signature: sha256=<HMAC-SHA256(body, secret)>`. Verify before accepting, e.g. in PHP:

```php
$body = file_get_contents('php://input');
$ok = hash_equals('sha256=' . hash_hmac('sha256', $body, getenv('WEBHOOK_SECRET')),
                  $_SERVER['HTTP_X_KARDIA_SIGNATURE'] ?? '');
```

### Receipt e-mail (optional, off by default)

`ACK_EMAIL=1` sends the patient a neutral receipt ("received; your care team will review it"). `ACK_INCLUDE_RESULTS` adds the heart rate only. QT and HRV are never e-mailed to patients by this program, they are for clinician review.

## 4. Outputs

Per recording, `results/<record_id>/`:

| file | content |
|---|---|
| `result.json` | everything below, de-identified |
| `ecg_lead_I.csv` | recovered waveform, `time_s, ecg_mv`, native 300 Hz points |
| `beats.csv` | every detected beat, RR to previous beat, whether the interval is NN |
| `qa_plot.png` | first 30 s with beat marks, full tachogram, median beat with QT fiducials and tangent |
| `source.pdf` | the original (e-mail route, if `KEEP_SOURCE_PDF=1`) |

`result.json` (abridged):

```json
{
  "record_id": "20260930_5a2679a70a", "patient_id": "P001", "patient_ref": "1f0c...",
  "source": {"extraction": "vector", "calibration": {"units_per_s": 70.87, "units_per_mv": 28.35,
             "recovered_duration_s": 299.87, "stated_duration_s": 300}},
  "kardia_report": {"heart_rate_bpm": 72, "determination": "Normal Sinus Rhythm", "duration_s": 300,
                    "device": "KardiaMobile", "tags": ["Sitting"], "recorded_at_from_filename": "2026-09-30T08:15:00"},
  "analysis": {
    "lead": "I", "native_sampling_hz": 300.3,
    "heart_rate": {"n_beats": 360, "mean_bpm": 72.17, "first_30s_bpm": 72.43,
                   "kardia_reported_bpm": 72, "difference_vs_kardia_bpm": 0.43},
    "hrv": {"window_s": 298.45, "mean_nn_ms": 831.33, "sdnn_ms": 30.77, "rmssd_ms": 34.79,
            "pnn50_pct": 14.53, "sd1_ms": 24.63, "sd2_ms": 35.87, "excluded_intervals_pct": 0.0,
            "reliability": "standard short-term (>= 4 min)",
            "frequency_domain": {"lf_ms2": 208.84, "hf_ms2": 629.99, "lf_nu": 24.9, "hf_nu": 75.1,
                                 "lf_hf_ratio": 0.33}},
    "qt": {"qt_ms": 381.89, "rr_ms": 830.97, "qrs_duration_ms": 93.73,
           "qtc_ms": {"fridericia": 406.21, "bazett": 418.94, "framingham": 407.92, "hodges": 403.25},
           "primary_qtc": "fridericia", "t_wave_amplitude_mv": 0.29, "beats_used": 358,
           "t_end_method": "tangent",
           "per_beat": {"n": 358, "median_qt_ms": 390.11, "iqr_qt_ms": [385.99, 394.54]}, "flags": []},
    "flags": []
  },
  "qt_lead_II": {"...": "KardiaMobile 6L only"}
}
```
(values from a synthetic 5-minute recording)

### Quality flags (measurement reliability, not clinical findings)

| flag | meaning |
|---|---|
| `irregular_rhythm_or_frequent_ectopy` | >25 % of RR intervals excluded, or Kardia reported AF, HRV then reflects the rhythm, not autonomic tone |
| `many_excluded_intervals` | >10 % of intervals excluded as ectopic/artefact |
| `low_t_wave_amplitude` | T wave < 0.10 mV in this lead, QT end is uncertain |
| `irregular_rhythm_qt_less_reliable` | QT measured on an averaged beat during an irregular rhythm |
| `per_beat_vs_median_beat_discrepancy` | per-beat median QT and median-beat QT differ by > 30 ms |
| `noisy_st_t_segment`, `few_beats_in_template`, `too_few_typical_beats`, `t_wave_end_not_found` | QT unreliable or not reported |
| `hr_differs_from_kardia_report` | recomputed first-30-s HR differs from Kardia's printed HR by > 10 %, check the QA plot |
| `inverted_qrs_polarity` | dominant QRS deflection is negative in this lead (rS pattern, or fingers reversed); beats are timed on that deflection |
| `artifact_segments_excluded` | seconds with very large artefact were blanked; their RR intervals are left out of HR and HRV |
| `qt_withheld_unreliable` | QT not reported; `withheld_reason` says why (too few beats, too little per-beat support, or tiny T in a noisy segment) |
| `high_heart_rate_qt_less_reliable` | mean RR < 500 ms (> 120 bpm): the next P wave overlaps the T wave and biases T end (see §6) |

## 5. Methods

**Waveform recovery.** Vector paths are read with pdfplumber. Trace curves are chained end-to-start, grouped into rows, and rows are kept only if they share the strip's left margin and sample density, this rejects Kardia's average-beat and R-R plots and the full-width baseline/mid-row rules. Calibration is 25 mm/s and 10 mm/mV at true page scale (70.866 pt/s, 28.35 pt/mV, as measured on real exports); it is cross-checked against the grid pitch and against the duration printed on the report, and refitted with a warning if they disagree. A first-page strip that duplicates the start of the recording is detected by correlation and skipped. A square 1 mV calibration pulse at the start of a row, if drawn, is recognised by its perfectly vertical edges and removed. On 6L exports rows are assigned to leads from their printed labels.

**Beat detection.** Elgendi's two-moving-average detector (8-20 Hz band, 97 ms and 611 ms windows, β = 0.08) with a locally adaptive offset, a 250 ms refractory period, T-wave rejection and search-back for missed beats [1]. Each beat is then aligned to the median QRS template by cross-correlation with sub-sample interpolation, so every beat is timed at the same point of the complex. Timing every beat at the same point of the complex matters: switching between R and S peaks from beat to beat is a common cause of inflated RMSSD. Detections that do not resemble the patient's own QRS (template correlation < 0.5, or small and < 0.85) are removed when removing them leaves no RR gap longer than normal; a real premature beat is followed by a pause, so it is kept. Seconds of gross artefact (> 6x the recording's typical amplitude) are blanked before detection.

**Window measures.** For the first and last 10 s, result.json also gives the mean NN interval and the T-wave amplitude of that window's median beat, read at the whole-recording T-peak latency relative to the isoelectric level (`analysis.windows`).

**HRV.** NN intervals: 250-2000 ms and within 20 % of the local median; successive differences only between consecutive NN intervals. Time domain: mean NN, SDNN, RMSSD, SDSD, pNN50, pNN20, SD1/SD2. Frequency domain (Welch PSD of a 4 Hz spline-interpolated tachogram; VLF/LF/HF per the Task Force bands [2]) is computed only for windows ≥ 120 s with ≥ 80 % NN. Under 1 minute, RMSSD is the most robust index [3]; LF/HF is reported for completeness but is not a validated index of sympathovagal balance [4].

**QT.** Typical NN beats (both adjoining intervals NN, QRS correlation ≥ 0.85) are averaged into a median beat. QRS onset: first point before the R upstroke where slope < 5 % of maximum and amplitude is within 5 % of QRS amplitude of the isoelectric (flattest PR) level. T end: tangent method, tangent at the steepest T-wave downslope intersected with the isoelectric level; threshold fallback. Per-beat QT is measured as a cross-check. QTc by Fridericia (primary), Bazett, Framingham and Hodges; Fridericia and Framingham correct for rate best, Bazett worst [5]. Single-lead (Kardia lead I) QT measurement has been compared with 12-lead ECG in patients on sotalol/dofetilide [6, 7].

## 6. Validation

**Synthetic ground truth** (`selftest`, `tests/`): ECGs with exactly known R times, RR series and per-beat QT (tangent-method definition) rendered into PDFs reproducing the real Kardia 1L geometry, then processed end to end.

| scenario | route | HR error | SDNN error | RMSSD error | QTcF error |
|---|---|---|---|---|---|
| sinus 72 bpm, 30 s | vector | 0.0 | 0.0 ms | 0.0 ms | −7.9 ms |
| sinus 72 bpm, 30 s | raster | 0.0 | −0.6 ms | −0.8 ms | −5.7 ms |
| sinus, 5 min | vector | 0.0 | 0.0 ms | 0.0 ms | −5.9 ms |
| bradycardia 48 bpm | vector | 0.0 | −0.1 ms | −0.1 ms | −7.2 ms |
| tachycardia 118 bpm | vector | 0.0 | 0.0 ms | 0.0 ms | +3.0 ms |
| muscle (EMG) noise | vector | 0.0 | 0.0 ms | −0.1 ms | −15.4 ms |
| PVCs, 5 min | vector | 0.0 | 0.0 ms | 0.0 ms | −4.2 ms |
| PVCs, 5 min | raster | −0.2 | −0.2 ms | −0.2 ms | −2.9 ms |
| reversed electrodes | vector | 0.0 | 0.0 ms | 0.0 ms | −7.9 ms |

**Detector stress benchmark** (`python tools/validate_detector.py`; 5 seeds per scenario, ±50 ms match window). Conditions that typically make detectors split or miss beats:

| scenario | beats | Se | PPV | \|HR err\| bpm | \|RMSSD err\| ms | \|QTcF err\| ms |
|---|---|---|---|---|---|---|
| sinus 72, 30 s | 180 | 100 % | 100 % | 0.00 | 0.02 | 6.8 |
| sinus 72, 5 min | 720 | 100 % | 100 % | 0.00 | 0.01 | 2.9 |
| low-amplitude QRS (0.25 mV) | 360 | 100 % | 100 % | 0.00 | 0.08 | 12.8 |
| tall peaked T (0.9 mV) | 360 | 100 % | 100 % | 0.00 | 0.02 | 12.1 |
| notched QRS (RSR′) | 360 | 100 % | 100 % | 0.00 | 0.01 | 5.9 |
| heavy muscle noise (0.12 mV) | 360 | 100 % | 100 % | 0.00 | 0.08 | 16.0 |
| motion-artefact bursts | 360 | 100 % | 99.72 % | 0.20 | 0.11 | 6.7 |
| baseline steps (finger repositioning) | 360 | 100 % | 100 % | 0.00 | 0.25 | 5.9 |
| PVCs every 5th beat | 360 | 100 % | 100 % | 0.00 | 0.02 | 7.1 |
| PVC bigeminy | 360 | 100 % | 100 % | 0.00 | withheld | withheld |
| atrial fibrillation ~100 / ~140 bpm | 490 / 684 | 100 % | 100 % | 0.00 | withheld | withheld |
| bradycardia 40 bpm | 200 | 100 % | 100 % | 0.00 | 0.04 | 6.1 |
| tachycardia 150 bpm | 746 | 100 % | 100 % | 0.00 | 0.02 | 30.2 (flagged) |
| reversed electrodes + noise | 360 | 100 % | 100 % | 0.00 | 0.04 | 10.8 |

No beat was split or missed in any scenario containing real beats. "Withheld" means the program correctly declined to report HRV/QT and set flags. QTc bias rises with heart rate (≈ +7 ms at 120 bpm, +18 ms at 130, +29 ms at 150) because the following P wave lands on the T wave; recordings above 120 bpm carry `high_heart_rate_qt_less_reliable`. Mobile single-lead QT accuracy is also reported to fall at high heart rates in the literature.

Beat detection sensitivity and positive predictivity were 100 % in every sinus scenario. QT errors are within the range of manual inter-reader variability; the systematic −5 to −8 ms reflects the onset definition of the synthetic Q wave. In atrial fibrillation the program detects every beat and flags HRV and QT as unreliable, as intended.

**Real Kardia recordings (v1.1.0).** 21 real KardiaMobile 1L exports were processed.

*Set A, 12 recordings (3 people, 54-60 s each):* recording length recovered exactly in all 12; heart rate over Kardia's 30-s window within 0-3 bpm of Kardia's printed value in all 12. Kardia's own beat-to-beat RR intervals were read from the R-R plot in each PDF and compared beat by beat: in 8 of 12 recordings the intervals match at r = 1.00 with ~2.5 ms mean difference (100 % within 10 ms) and RMSSD agrees within ~1 ms; the other 4 are the noisiest recordings (66-94 % of beats within 10 ms). Kardia's R-R plot starts ~6 s (7-9 beats) into the recording.

*Set B, 9 files (19 s - 5 min, including AF, PVCs, supraventricular ectopy, 'Unreadable' and 'Too short'):* length recovered exactly in all 9. On the noisiest of these, heart rate still differs from Kardia by 8-25 bpm; they carry irregular-rhythm or artefact flags and QT is withheld on 4. Treat flagged recordings as needing visual review of the QA plot.

**Still required, physician over-read.** To check new recordings, run

```bash
python -m kardia_extract batch "<folder with Kardia PDFs>" --out validation
```

and check, for every file: recovered vs stated duration (should match within ~1 s), HR30 vs Kardia's printed HR (within ~5 bpm where Kardia gave a value), and the QA plot (beats on every QRS, sensible QT markers). A physician over-read of QT on 10-20 QA plots against manual calliper measurement is the recommended acceptance test.

## 7. Limitations

* QT is measured in one lead (lead I for 1L). QT varies between leads; the 12-lead maximal QT can be longer than a lead-I value. Low-amplitude T waves in lead I make T end uncertain (flagged at < 0.10 mV, consistent with smartwatch QT work [8]).
* Very noisy or ectopy-heavy recordings (the kind Kardia itself calls 'Unreadable' or 'Unclassified') can still produce extra or missed beats; they are flagged, and the QA plot shows every detected beat.
* QT above 120 bpm is biased long by P-on-T overlap (flagged).
* HRV in AF or with frequent ectopy describes the rhythm, not autonomic function (flagged). Recordings under 1 minute give indicative SDNN/pNN50 only.
* Calibration assumes Kardia's standard 25 mm/s and 10 mm/mV unless the report states otherwise; any disagreement with the printed duration triggers a refit and a warning.
* Layout logic is built on real 1L geometry (measured on real exports); 6L lead-label handling is implemented and tested on synthetic 6L pages and should be confirmed on a real 6L file.
* E-mail is not end-to-end encrypted. Confidentiality depends on the mail provider, TLS, and the data-processing agreement in place. Legal requirements (HIPAA in the US; PIPEDA and Québec Law 25 in Canada) should be confirmed for the study setting.
* This is research software for measurement, not a cleared medical device.

## 8. References

1. Elgendi M. Fast QRS detection with an optimized knowledge-based method: evaluation on 11 standard ECG databases. *PLoS One* 2013;8(9):e73557.
2. Task Force of the ESC and NASPE. Heart rate variability: standards of measurement, physiological interpretation and clinical use. *Circulation* 1996;93:1043-65.
3. Nussinovitch U, et al. Reliability of ultra-short ECG indices for heart rate variability. *Ann Noninvasive Electrocardiol* 2011;16(2):117-22.
4. Billman GE. The LF/HF ratio does not accurately measure cardiac sympatho-vagal balance. *Front Physiol* 2013;4:26.
5. Vandenberk B, et al. Which QT correction formulae to use for QT monitoring? *J Am Heart Assoc* 2016;5:e003264 (Hodges formula corrected in erratum, *JAHA* 2018;7:e004252).
6. Garabelli P, et al. Comparison of QT interval readings in normal sinus rhythm between a smartphone heart monitor and a 12-lead ECG for healthy volunteers and inpatients receiving sotalol or dofetilide. *J Cardiovasc Electrophysiol* 2016;27(7):827-32.
7. Chung EH, Guise KD. QTc intervals can be assessed with the AliveCor heart monitor in patients on dofetilide for atrial fibrillation. *J Electrocardiol* 2015;48(1):8-9.
8. Validating QT-interval measurement using the Apple Watch ECG to enable remote monitoring during the COVID-19 pandemic. *Circulation* 2020 (PMC7382529).

## 9. Project layout

```
kardia_extract/
  pdf_parser.py     report fields, vector trace extraction, lead grouping, calibration, raster fallback
  ecg_analysis.py   QRS detection, NN classification, HRV, median-beat QT
  pipeline.py       PDF -> de-identified JSON / CSV / QA plot
  plotting.py       QA figure
  email_ingest.py   IMAP poller, attachment handling, allowlist, receipt e-mail, signed webhook
  storage.py        SQLite results and e-mail ledger
  config.py         settings from .env
  synthetic.py      ground-truth ECG + Kardia-layout PDF generator (used by selftest/tests)
  __main__.py       command line
tests/test_kardia.py   23 unit tests (stdlib unittest)
tools/validate_detector.py   detector stress benchmark (Se/PPV, HR/RMSSD/QTc error)
examples/              a synthetic Kardia-style PDF and its full output
```
