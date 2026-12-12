# AI-Based Sensor Reliability Assessment

A local engineering prototype for the **UCI / ZeMA hydraulic condition-monitoring test rig**. It combines authentic recorded sensor data, a 3D machine representation, two ML models, controlled what-if overrides, explainable assessments and a repeat-event maintenance register.

## Quick start (Windows / VS Code)

1. Extract the complete ZIP to a normal writable folder (for example `Documents\AI_Sensor_Reliability_Assessment`).
2. Install **Python 3.11 or 3.12** and **Node.js 20 or later**. Ensure both are available in PATH.
3. Double-click `RUN_PROJECT.bat`.
4. On first launch, the batch file creates `.venv`, installs Python packages, installs frontend packages, starts Flask and Vite, and opens `http://127.0.0.1:5173`.
5. Keep the two terminal windows open while using the website. Close them to stop the app.

The project is also editable in VS Code. Open the extracted project root folder.

## Four dashboards

1. **Digital Twin** — interactive Three.js 3D representation of the documented hydraulic test-rig topology, with 14 clickable physical sensor markers. The geometry is a stylised engineering representation, not a certified CAD replica.
2. **Sensor readings** — authentic cycle data, 60-point time-series view, 20-second recorded-cycle replay, speedometer-style gauges for the selected sensor and a 14-channel gauge overview. The scenario lab lets the user change any combination of sensors and choose how long the what-if values are held (1, 5, 15 or 30 seconds).
3. **AI diagnosis** — gives one unified verdict based on conditional sensor relationships, the strongest sensor mismatch, the whole-pattern Isolation Forest score and up to 30 seconds of authentic follow-up data. Sensor count does not determine the verdict.
4. **Maintenance** — counts repeated what-if anomaly events per sensor and calculates a transparent advisory priority index. It recommends inspection/calibration checks; it does not claim a verified probability that a sensor must be replaced.



## Screenshots

### Digital Twin
![Digital Twin](docs/screenshots/digital_twin.png)

### Sensor Readings
![Sensor Readings](docs/screenshots/Sensor_monitor.png)

### AI Diagnosis
![AI Diagnosis](docs/screenshots/diagnosis.png)

### Maintenance
![Maintenance](docs/screenshots/maintainence.png)



## Authentic dataset and sensor channels

The included archive is the UCI **Condition Monitoring of Hydraulic Systems** dataset from ZeMA gGmbH. It contains 2,205 authentic 60-second operating cycles from an experimental hydraulic test rig.

Physical channels:

| Channel | Quantity | Unit | Sampling rate |
|---|---|---:|---:|
| PS1–PS6 | Pressure | bar | 100 Hz |
| EPS1 | Motor power | W | 100 Hz |
| FS1–FS2 | Volume flow | L/min | 10 Hz |
| TS1–TS4 | Temperature | °C | 1 Hz |
| VS1 | Vibration | mm/s | 1 Hz |

CE (cooling efficiency), CP (cooling power) and SE (efficiency factor) are derived/virtual channels, not additional physical sensors.

The project includes:
- `data/raw/condition-monitoring-hydraulic-systems.zip` — original dataset archive, retained unchanged.
- `data/processed/hydraulic_features.npz` — provided feature matrix used by the ML training pipeline.
- `data/processed/hydraulic_series_60pt.npz` — 60-point-per-cycle downsampled series extracted from the original raw matrices for responsive visual playback. These values are selected from the original recorded samples; no synthetic values are inserted into recorded mode.
- `data/processed/feature_schema.json` — feature/channel schema.

## Exactly two project-level ML models

### Model 1 — Joint-state Random Forest

One `RandomForestClassifier` predicts a single joint class representing the four component-condition labels supplied by the dataset: cooler condition, valve condition, internal pump leakage and accumulator pressure. The joint class is decoded into the four component results. This is one fitted Random Forest, not four separate component models. The component-wise class support values are aggregated from joint-class tree probabilities and are not calibrated probabilities. These are component-condition predictions, not sensor-health labels.

### Model 2 — Sensor-snapshot Isolation Forest

One multivariate model evaluates synchronized snapshots containing all 14 physical sensor channels plus the position within the 60-second cycle. It is trained on 132,300 downsampled snapshots selected from authentic recorded cycles. Its anomaly score is a dataset-relative outlier index, not a probability of machine failure or sensor failure.

Sensor-specific what-if interpretation additionally uses a data-driven conditional-neighbour analysis: for each channel, the other 13 synchronized sensor readings are used to find comparable authentic historical operating points and estimate the expected value and residual. The analysis compares the baseline residual with the altered residual and checks the following authentic 30-second trajectory after the selected what-if hold duration. This is a statistical relationship calculation, not a third fitted project-level ML model.

The maintenance page uses repeated recorded what-if events plus anomaly evidence to calculate an advisory priority index. It is not a trained replacement classifier.

## Important data-integrity rules

- Recorded mode uses authentic dataset measurements only.
- What-if values are temporary experimental overlays and are stored separately in the local assessment database.
- Original dataset files and recorded measurements are never modified.
- The website does not connect to physical sensors. Its 20-second replay advances through authentic recorded cycles; it is not live hardware telemetry.
- The supplied dataset contains component-condition labels but does **not** contain verified individual sensor-failure/replacement labels. Consequently, the system cannot honestly claim to know a sensor's true failure probability or automatically decide replacement.
- The number of selected sensors never directly determines the diagnosis. The system evaluates conditional peer consistency and temporal recovery.
- One dominant sensor mismatch that returns near baseline can support a likely transient measurement anomaly, even when other sensors are selected.
- Multiple changed channels that recover without one isolated mismatch are treated as a temporary process disturbance, not a confirmed machine fault.
- A persistent multichannel inconsistency is an operating-envelope deviation requiring investigation, not proof of a specific machine defect.
- If the evidence does not isolate a cause, the verdict is inconclusive rather than forcing a fault label.
- The 3D representation is a stylised visual twin of the documented test-rig topology, not an exact manufacturer CAD model.
- This is an educational decision-support prototype, not a certified industrial safety system. Do not use its outputs for automatic shutdown or safety-critical control.

## Local API

Flask runs on `http://127.0.0.1:5001`:

- `GET /api/health`
- `GET /api/summary`
- `GET /api/cycle/<cycle_index>`
- `GET /api/cycle/<cycle_index>/assessment`
- `POST /api/analyze`
- `GET /api/history`
- `GET /api/maintenance`
- `GET /api/model-report`

Vite runs on `http://127.0.0.1:5173` and proxies `/api` to Flask.

## Retrain the two models

With the virtual environment activated:

```powershell
.venv\Scripts\activate
python ml\train_models.py
```

This reads the authentic processed feature matrix and writes `models/hydraulic_ai_models.joblib` and `reports/model_report.json`.

## Manual start (if needed)

Terminal 1:

```powershell
.venv\Scripts\activate
python backend\app.py
```

Terminal 2:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

## Dataset attribution

Nikolai Helwig, Eliseo Pignanelli, Andreas Schütze, “Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics,” Proceedings of IEEE I2MTC 2015, DOI: `10.1109/I2MTC.2015.7151267`. Dataset creator: ZeMA gGmbH. The original archive includes `description.txt` and `documentation.txt`.

The original dataset documentation also cites N. Helwig and A. Schütze, “Detecting and compensating sensor faults in a hydraulic condition monitoring system,” SENSOR 2015, DOI: `10.5162/sensor2015/D8.1`.

See `LICENSES_AND_CITATIONS.md` and the original archive documentation for attribution details.

## Project documentation

- `docs/PROJECT_LOGIC.md` — detailed assessment logic, model boundaries, scoring and limitations.
- `docs/DEMO_GUIDE.md` — recommended four-part project demonstration and viva talking points.
