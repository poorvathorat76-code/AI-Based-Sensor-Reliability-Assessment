# Project logic and assessment methodology

## System boundary

The prototype analyses the UCI / ZeMA experimental hydraulic test-rig dataset. It does not connect to a physical press or live sensor gateway. Recorded playback advances to another authentic cycle every 20 seconds in the browser. The original source measurements are not modified.

## Data channels

There are 14 physical channels: PS1–PS6 (pressure, bar), EPS1 (motor power, W), FS1–FS2 (volume flow, L/min), TS1–TS4 (temperature, °C), and VS1 (vibration, mm/s). CE, CP and SE are derived channels and are not treated as physical sensors.

Each cycle lasts 60 seconds. The source uses 100 Hz, 10 Hz and 1 Hz sampling rates. For the browser time-series view, 60 time-aligned samples are selected from each channel's original cycle. These are sampled source points, not interpolated or generated measurements.

## Exactly two ML models

### 1. Joint-state Random Forest

A single RandomForestClassifier predicts one of 144 observed joint component-condition states. Each state encodes the four original profile labels together: cooler condition, valve condition, internal pump leakage and accumulator pressure. The predicted joint state is decoded into four displayed component outputs.

This model predicts component condition labels. It does not predict whether a sensor is physically damaged.

### 2. Sensor-snapshot Isolation Forest

A single IsolationForest is trained on 132,300 synchronized snapshots. Each snapshot contains 14 physical sensor values and the normalized position within the 60-second cycle. A StandardScaler is part of the model pipeline.

The output is converted to a dataset-relative outlier index using an empirical score reference distribution. It is not a calibrated failure probability, sensor-health probability or safety score.

## Unified what-if assessment (one or multiple sensors)

1. Select any combination of physical sensors. The number selected does not choose the diagnosis.
2. Enter the what-if values and choose a hold duration of 1, 5, 15 or 30 seconds. The overlay is applied to a copy of the selected cycle only; the original source arrays are never changed.
3. For every sensor, the backend estimates the expected reading from the other 13 synchronized channels. It finds comparable historical operating points in the authentic dataset using the peer-channel values and cycle position, then calculates a conditional residual and standardized mismatch.
4. The system compares the altered relationship residuals with the unaltered baseline residuals. It checks whether one selected channel is a clearly isolated mismatch or whether several channels are inconsistent together.
5. The Isolation Forest evaluates the altered synchronized snapshots during the what-if hold and the authentic follow-up snapshots after the hold.
6. The next up-to-30-second authentic trajectory is checked for return near the pre-injection level. A single dominant channel mismatch that recovers supports a likely transient sensor-measurement anomaly. Multiple changed channels that recover without one isolated mismatch support a temporary process disturbance. Persistent multichannel inconsistency supports an operating-envelope deviation requiring investigation. Conflicting evidence is reported as inconclusive.
7. Component-condition predictions are displayed separately for the original recorded cycle, alongside the dataset's recorded component labels. A short what-if overlay is not falsely treated as a full-cycle component-condition change.

The conditional-neighbour calculation is a transparent statistical relationship check, not a third project-level ML model. It is based on this dataset and does not establish physical causation or universal hydraulic laws.

## Project thresholds

The thresholds used for the transient z-like deviation, channel-pair correlation inclusion and process severity categories are prototype heuristics. They are configurable and must be tuned using additional validation. They are not regulatory or industrial safety limits.

## Maintenance priority

The maintenance page counts repeated what-if anomaly events for each sensor. The current advisory index is:

`priority = min(100, event_count × 12 + average_event_severity × 0.35)`

This is a transparent recurrence-based prioritisation aid. The dataset has no verified individual sensor failure or replacement labels, so a trained model cannot honestly estimate a probability that a sensor needs replacement. The recommended next step is inspection, calibration verification, wiring/connector checks and human confirmation. Replacement is not automatic.

## Interpretation rules

- A single dominant sensor mismatch that returns near baseline: likely transient sensor measurement anomaly; inspect calibration/wiring if repeated.
- Multiple changed channels that recover and no single channel dominates: temporary process disturbance; do not label as a confirmed machine fault.
- Multiple persistent conditional mismatches: operating-envelope deviation requiring process and component investigation.
- A single channel remains inconsistent without clear recovery: sensor reading requires observation.
- Conflicting or insufficient evidence: inconclusive; do not force a definitive fault.

The system is an educational decision-support prototype, not a certified safety instrument or machine-control system.
