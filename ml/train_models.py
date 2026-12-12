"""Train exactly two project-level ML models from authentic UCI hydraulic data."""
from pathlib import Path
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = np.load(ROOT / 'data/processed/hydraulic_features.npz', allow_pickle=False)
X = DATA['X'].astype(np.float32)
profile = DATA['profile'].astype(int)
Y = profile[:, :4]
TARGETS = ['cooler_condition', 'valve_condition', 'pump_leakage', 'accumulator_pressure']

# Model 1 is one multiclass Random Forest that predicts a joint component-condition state.
# Each joint class represents the four component labels together; this avoids four separate RF models.
joint_values = np.array(sorted({tuple(row.tolist()) for row in Y}), dtype=np.int32)
lookup = {tuple(row.tolist()): i for i, row in enumerate(joint_values)}
y_joint = np.array([lookup[tuple(row.tolist())] for row in Y], dtype=np.int32)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_joint, test_size=0.2, random_state=42, stratify=y_joint
)
rf = RandomForestClassifier(
    n_estimators=300, max_depth=20, min_samples_leaf=1,
    max_features='sqrt', class_weight='balanced_subsample',
    n_jobs=-1, random_state=42
)
rf.fit(X_train, y_train)
pred_joint = joint_values[rf.predict(X_test)]
actual_joint = joint_values[y_test]
metrics = {}
for i, name in enumerate(TARGETS):
    metrics[name] = {
        'accuracy_random_holdout': round(float(accuracy_score(actual_joint[:, i], pred_joint[:, i])), 4),
        'macro_f1_random_holdout': round(float(f1_score(actual_joint[:, i], pred_joint[:, i], average='macro')), 4),
        'classes': sorted(np.unique(Y[:, i]).astype(int).tolist())
    }
rf.fit(X, y_joint)

# Model 2 is one multivariate Isolation Forest over synchronized 14-sensor snapshots.
# The 60 aligned points per cycle are selected from the original sensor recordings.
SERIES_DATA = np.load(ROOT / 'data/processed/hydraulic_series_60pt.npz', allow_pickle=False)
series = SERIES_DATA['series'].astype(np.float32)
sensor_values = series[:, :14, :].transpose(0, 2, 1).reshape(-1, 14)
time_position = np.tile(np.linspace(0.0, 1.0, 60, dtype=np.float32), len(series)).reshape(-1, 1)
snapshots = np.column_stack([sensor_values, time_position]).astype(np.float32)
iforest = Pipeline([
    ('scale', StandardScaler()),
    ('detector', IsolationForest(n_estimators=220, max_samples=512, contamination='auto', random_state=42, n_jobs=-1))
])
iforest.fit(snapshots)
rng = np.random.default_rng(42)
calibration = snapshots[rng.choice(len(snapshots), size=min(30000, len(snapshots)), replace=False)]
snapshot_score_reference = np.sort(iforest.decision_function(calibration).astype(np.float32))

channels = DATA['channels'].tolist()
means = np.column_stack([X[:, i*15] for i in range(14)])
reference = {
    ch: {'mean': float(np.mean(means[:, i])), 'std': float(max(np.std(means[:, i]), 1e-6)),
         'q01': float(np.quantile(means[:, i], .01)), 'q99': float(np.quantile(means[:, i], .99))}
    for i, ch in enumerate(channels[:14])
}
artifact = {
    'model_version': 'two-model-hydraulic-1.0', 'channels': channels,
    'component_targets': TARGETS, 'joint_component_values': joint_values,
    'machine_model': rf, 'sensor_snapshot_model': iforest,
    'snapshot_score_reference': snapshot_score_reference,
    'sensor_reference': reference, 'metrics': metrics,
    'training_cycles': int(len(X)), 'features': int(X.shape[1]),
    'joint_condition_classes': int(len(joint_values))
}
joblib.dump(artifact, ROOT / 'models/hydraulic_ai_models.joblib', compress=3)
report = {
    'dataset': 'UCI Condition Monitoring of Hydraulic Systems', 'cycles': int(len(X)), 'features': int(X.shape[1]),
    'ml_models': [
        {'name': 'Random Forest — joint component-condition classifier', 'purpose': 'One multiclass model predicts the four labelled component conditions together', 'joint_classes': int(len(joint_values)), 'metrics': metrics},
        {'name': 'Sensor-snapshot Isolation Forest', 'purpose': 'Detect unusual synchronized patterns across all 14 physical sensor channels', 'training_snapshots': int(len(snapshots)), 'features_per_snapshot': 15, 'validation_note': 'Unsupervised anomaly score; not a sensor-failure probability.'}
    ],
    'evaluation': 'Stratified random 80/20 holdout by joint component-condition state. This is an internal dataset benchmark, not external-machine validation.',
    'limitations': [
        'The dataset labels component condition, not individual sensor faults.',
        'Sensor-level what-if interpretation uses transparent cross-sensor, historical and temporal evidence.',
        'Maintenance priority is an evidence-based advisory index, not a trained probability of replacement.'
    ]
}
(ROOT / 'reports').mkdir(exist_ok=True)
(ROOT / 'reports/model_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
