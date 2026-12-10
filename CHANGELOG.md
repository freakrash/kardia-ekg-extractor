# Changelog

## 1.1.0 - 2026-10-06
Validated on 21 real KardiaMobile exports.
- First strip row starts after the 1 mV calibration pulse: it was being dropped (-7.5 s per
  recording). Rows are now accepted if they share the strip's left or right edge.
- Strip margin taken as the leftmost full-width row (two-row strips put a median between them).
- Noise detections removed: complexes that do not match the patient's QRS template (or are small
  and only partly match) are dropped when removal leaves no long RR gap. Reference RR comes from
  intervals between well-formed beats only. Real ectopic beats (followed by a pause) are kept.
- Artefact mask: seconds > 6x the recording's typical amplitude (and > 1.5 mV) are blanked and their
  RR intervals left out of HR/HRV (flag `artifact_segments_excluded`).
- Per-beat QT cross-check is template-guided (within 80 ms of the median-beat T end).
- QT withheld (`qt_withheld_unreliable`, with reason) when < 10 beats, < 10 % per-beat support,
  or a T wave < 0.10 mV in a noisy ST-T segment.
- New first/last 10 s window measures (mean NN RR, T-wave amplitude) in result.json.
- QA plot draws the median beat in true lead polarity.

## 1.0.1 - 2026-10-05
- Support the 5-page Kardia export: duration printed in whole minutes ("1mins")
  is now only a coarse check, so a 54 s recording is no longer rescaled to 60 s.
- Patient name/DOB parsing for the new layout (label and value are separated in
  the text layer); "Mains Frequency" wording; weekday in "Recorded on".
- Calibration pulse is trimmed before duplicate-x points are collapsed.
- QT flag `high_heart_rate_qt_less_reliable` above 120 bpm (P-on-T overlap).
- Detector stress benchmark: `tools/validate_detector.py`.

## 1.0.0 - 2026-10-01
- First release: vector/raster waveform recovery, QRS detection, HRV, median-beat
  QT/QTc, IMAP intake, SQLite store, signed webhook, QA plots, selftest.
