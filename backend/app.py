from pathlib import Path
import json, sqlite3, uuid
from datetime import datetime, timezone
from contextlib import contextmanager
import numpy as np
import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[1]
DATA = np.load(ROOT / 'data/processed/hydraulic_features.npz', allow_pickle=False)
SERIES_DATA = np.load(ROOT / 'data/processed/hydraulic_series_60pt.npz', allow_pickle=False)
X = DATA['X'].astype(np.float32)
PROFILE = DATA['profile'].astype(int)
CHANNELS = DATA['channels'].tolist()
SERIES = SERIES_DATA['series'].astype(np.float32)  # cycle x channel x 60 authentic downsampled points
ART = joblib.load(ROOT / 'models/hydraulic_ai_models.joblib')
DB_PATH = ROOT / 'storage/assessment_history.sqlite3'

PHYSICAL = CHANNELS[:14]
UNITS = {
    'PS1':'bar','PS2':'bar','PS3':'bar','PS4':'bar','PS5':'bar','PS6':'bar',
    'EPS1':'W','FS1':'L/min','FS2':'L/min',
    'TS1':'°C','TS2':'°C','TS3':'°C','TS4':'°C','VS1':'mm/s'
}
FREQUENCIES = {'PS1':'100 Hz','PS2':'100 Hz','PS3':'100 Hz','PS4':'100 Hz','PS5':'100 Hz','PS6':'100 Hz','EPS1':'100 Hz','FS1':'10 Hz','FS2':'10 Hz','TS1':'1 Hz','TS2':'1 Hz','TS3':'1 Hz','TS4':'1 Hz','VS1':'1 Hz'}
LABELS = {
    'cooler_condition': {3:'Near total failure',20:'Reduced efficiency',100:'Full efficiency'},
    'valve_condition': {73:'Near total failure',80:'Severe lag',90:'Small lag',100:'Optimal switching'},
    'pump_leakage': {0:'No leakage',1:'Weak leakage',2:'Severe leakage'},
    'accumulator_pressure': {90:'Near total failure',100:'Severely reduced',115:'Slightly reduced',130:'Optimal pressure'}
}
TARGETS = list(ART['component_targets'])
MODEL_SCORE = np.sort(ART['snapshot_score_reference'])


# Conditional sensor relationships learned from authentic synchronized snapshots.
# For each channel, neighbouring historical operating points estimate what that
# sensor normally reads when the other 13 channels have the observed values.
_REL_SNAPSHOTS = SERIES[:, :14, :].transpose(0, 2, 1).reshape(-1, 14).astype(np.float32)
_REL_SCALE = np.maximum(np.std(_REL_SNAPSHOTS, axis=0), 1e-6)
_REL_TIME = np.tile(np.linspace(0.0, 1.0, 60, dtype=np.float32), len(SERIES))

def conditional_sensor_residuals(snapshot, time_index=30):
    values = np.asarray(snapshot, dtype=np.float32).reshape(14)
    query_time = max(0, min(59, int(time_index))) / 59.0
    residuals = {}
    k = 40
    for i, ch in enumerate(PHYSICAL):
        others = [j for j in range(14) if j != i]
        peer_delta = (_REL_SNAPSHOTS[:, others] - values[others]) / _REL_SCALE[others]
        distance = np.einsum('ij,ij->i', peer_delta, peer_delta)
        distance += ((_REL_TIME - query_time) * 2.0) ** 2
        nearest = np.argpartition(distance, min(k, len(distance)-1))[:k]
        neighbours = _REL_SNAPSHOTS[nearest, i].astype(np.float64)
        expected = float(np.median(neighbours))
        mad = float(np.median(np.abs(neighbours - expected))) * 1.4826
        sigma = max(mad, float(_REL_SCALE[i]) * 0.035, 1e-4)
        residual = float(values[i]) - expected
        residuals[ch] = {'expected': expected, 'observed': float(values[i]),
                         'residual': residual, 'conditional_z': residual / sigma,
                         'conditional_sigma': sigma}
    return residuals

app = Flask(__name__)
CORS(app)


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        con.execute('''CREATE TABLE IF NOT EXISTS assessments(
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, cycle_index INTEGER NOT NULL,
            mode TEXT NOT NULL, diagnosis TEXT NOT NULL, severity REAL NOT NULL,
            sensor_id TEXT, summary TEXT NOT NULL, result_json TEXT NOT NULL)''')
        con.execute('''CREATE TABLE IF NOT EXISTS sensor_events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, cycle_index INTEGER NOT NULL,
            sensor_id TEXT NOT NULL, event_type TEXT NOT NULL, severity REAL NOT NULL,
            source TEXT NOT NULL, assessment_id TEXT NOT NULL)''')
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def sensor_means(cycle):
    return {ch: float(X[cycle, i*15]) for i, ch in enumerate(CHANNELS[:14])}


def cycle_payload(cycle):
    means = sensor_means(cycle)
    rows = []
    for i, ch in enumerate(PHYSICAL):
        vals = SERIES[cycle, i, :].astype(float).tolist()
        ref=ART['sensor_reference'][ch]
        z=abs(means[ch]-ref['mean'])/max(ref['std'],1e-6)
        consistency=round(max(0.0,100.0-min(100.0,z*18.0)),1)
        rows.append({'id':ch,'type':sensor_type(ch),'value':round(float(vals[-1]),4),'mean':round(means[ch],4),
                     'unit':UNITS[ch],'frequency':FREQUENCIES[ch],'series': [round(v,4) for v in vals],
                     'min':round(float(np.min(vals)),4),'max':round(float(np.max(vals)),4),
                     'consistency_index':consistency,'status':'Review' if consistency<55 else 'Within reference' })
    return {'cycle_index':cycle,'duration_seconds':60,'source':'Authentic UCI recorded cycle','sensors':rows,
            'component_labels':{TARGETS[i]:int(PROFILE[cycle,i]) for i in range(4)},
            'stable_flag':int(PROFILE[cycle,4]),'derived':{
                ch:round(float(X[cycle, CHANNELS.index(ch)*15]),4) for ch in ['CE','CP','SE']}}


def sensor_type(ch):
    if ch.startswith('PS'): return 'Pressure'
    if ch.startswith('TS'): return 'Temperature'
    if ch.startswith('FS'): return 'Volume flow'
    if ch == 'EPS1': return 'Motor power'
    return 'Vibration'


def model_predictions(feature_row):
    model = ART['machine_model']
    joint_values = ART['joint_component_values']
    joint_id = int(model.predict(feature_row)[0])
    values = joint_values[joint_id]
    probabilities = model.predict_proba(feature_row)[0]
    out = {}
    for i, key in enumerate(TARGETS):
        class_scores = {}
        for class_id, probability in zip(model.classes_, probabilities):
            component_value = int(joint_values[int(class_id), i])
            class_scores[component_value] = class_scores.get(component_value, 0.0) + float(probability)
        cls = int(values[i])
        confidence = class_scores.get(cls, 0.0) * 100
        out[key] = {'value':cls,'label':LABELS[key].get(cls,str(cls)),
                    'class_support':round(confidence,1),
                    'class_scores':{str(k):round(v*100,1) for k,v in sorted(class_scores.items())}}
    return out


def anomaly_risk(sensor_snapshot, time_index=30):
    values = np.asarray(sensor_snapshot, dtype=np.float32).reshape(14)
    time_value = np.array([max(0, min(59, int(time_index))) / 59.0], dtype=np.float32)
    row = np.concatenate([values, time_value]).reshape(1, 15)
    score = float(ART['sensor_snapshot_model'].decision_function(row)[0])
    percentile = float(np.searchsorted(MODEL_SCORE, score, side='right') / len(MODEL_SCORE) * 100)
    return round(max(0.0, min(100.0, 100.0-percentile)),1), score


def component_health(predictions):
    p = predictions
    issues=[]
    if p['cooler_condition']['value'] < 100: issues.append('Cooler condition is below full efficiency')
    if p['valve_condition']['value'] < 100: issues.append('Valve switching performance is degraded')
    if p['pump_leakage']['value'] > 0: issues.append('Internal pump leakage is indicated')
    if p['accumulator_pressure']['value'] < 130: issues.append('Accumulator pressure is below its optimal label')
    return issues


def base_feature_with_overrides(cycle, overrides):
    row = X[cycle:cycle+1].copy()
    base = sensor_means(cycle)
    details=[]
    for ch, raw in overrides.items():
        if ch not in PHYSICAL: continue
        value = float(raw)
        i = CHANNELS.index(ch)
        start = i*15
        delta = value - base[ch]
        # A cycle-level process scenario shifts location features while preserving measured variation.
        row[0,start] = value
        row[0,start+2] += delta  # min
        row[0,start+3] += delta  # max
        row[0,start+4] += delta  # p10
        row[0,start+5] += delta  # median
        row[0,start+6] += delta  # p90
        row[0,start+7] += delta  # first
        row[0,start+8] += delta  # last
        for j in range(10,15): row[0,start+j] += delta
        ref = ART['sensor_reference'][ch]
        std = max(ref['std'], abs(base[ch])*0.015, 1e-6)
        z = abs(delta)/std
        details.append({'sensor_id':ch,'base_value':round(base[ch],4),'entered_value':round(value,4),
                        'delta':round(delta,4),'delta_percent':round((delta/max(abs(base[ch]),1e-6))*100,2),
                        'historical_z':round(z,2),'unit':UNITS[ch]})
    return row, details, base


def correlation_support(details):
    if len(details)<2: return {'pair_count':0,'alignment_percent':None,'note':'Only one sensor was changed; cross-sensor alignment cannot be assessed.'}
    # Correlations are learned from the authentic dataset's channel-cycle means.
    means=np.column_stack([X[:,i*15] for i in range(14)])
    corr=np.corrcoef(means,rowvar=False)
    indices=[PHYSICAL.index(d['sensor_id']) for d in details]
    agreements=[]; considered=0
    for a in range(len(details)):
        for b in range(a+1,len(details)):
            c=float(corr[indices[a],indices[b]])
            if abs(c)<0.25: continue
            da=details[a]['delta']; db=details[b]['delta']
            agreements.append(1 if da*db*c>0 else 0)
            considered+=1
    return {'pair_count':considered,'alignment_percent':round(float(np.mean(agreements))*100,1) if agreements else None,
            'note':'Alignment is estimated from historical channel-mean correlations in the authentic dataset; it is supporting evidence, not proof of causation.'}


def save_assessment(cycle, mode, diagnosis, severity, sensor_id, summary, result, event_details):
    assessment_id='AS-'+uuid.uuid4().hex[:8].upper()
    now=datetime.now(timezone.utc).isoformat(timespec='seconds')
    with connect() as con:
        con.execute('INSERT INTO assessments VALUES(?,?,?,?,?,?,?,?,?)',
                    (assessment_id,now,cycle,mode,diagnosis,float(severity),sensor_id,summary,json.dumps(result)))
        for d in event_details:
            con.execute('INSERT INTO sensor_events(created_at,cycle_index,sensor_id,event_type,severity,source,assessment_id) VALUES(?,?,?,?,?,?,?)',
                        (now,cycle,d['sensor_id'],diagnosis,float(d['historical_z']),mode,assessment_id))
    return assessment_id,now


@app.get('/api/health')
def health():
    with connect(): pass
    return jsonify({'status':'ok','models_loaded':2,'cycles':int(len(X)),'feature_count':int(X.shape[1]),'database':'ready'})

@app.get('/api/summary')
def summary():
    return jsonify({'dataset':'UCI Condition Monitoring of Hydraulic Systems','creator':'ZeMA gGmbH',
      'cycles':int(len(X)),'cycle_duration_seconds':60,'physical_sensor_count':14,'derived_channel_count':3,
      'channels':[{'id':ch,'type':sensor_type(ch),'unit':UNITS[ch],'frequency':FREQUENCIES[ch]} for ch in PHYSICAL],
      'derived_channels':['CE','CP','SE'],'models':json.loads((ROOT/'reports/model_report.json').read_text(encoding='utf-8'))['ml_models']})

@app.get('/api/cycle/<int:cycle>')
def get_cycle(cycle):
    if not 0<=cycle<len(X): return jsonify({'error':'Cycle index must be between 0 and 2204.'}),404
    return jsonify(cycle_payload(cycle))

@app.get('/api/cycle/<int:cycle>/assessment')
def get_cycle_assessment(cycle):
    if not 0<=cycle<len(X): return jsonify({'error':'Invalid cycle.'}),404
    predictions=model_predictions(X[cycle:cycle+1])
    risk,_=anomaly_risk(SERIES[cycle,:14,30],30)
    return jsonify({'cycle_index':cycle,'component_predictions':predictions,'snapshot_outlier_index':risk,
                    'component_findings':component_health(predictions),'stable_flag':int(PROFILE[cycle,4])})

@app.post('/api/analyze')
def analyze():
    body = request.get_json(silent=True) or {}
    cycle = int(body.get('cycle_index', 0))
    overrides = body.get('overrides', {})
    time_index = max(0, min(59, int(body.get('time_index', 0))))
    lookahead = max(5, min(30, int(body.get('lookahead_seconds', 30))))
    duration = max(1, min(30, int(body.get('duration_seconds', 1))))
    if not 0 <= cycle < len(X):
        return jsonify({'error': 'Invalid cycle index.'}), 400
    if not isinstance(overrides, dict) or not overrides:
        return jsonify({'error': 'Select at least one sensor and enter a reading.'}), 400
    if any(k not in PHYSICAL for k in overrides):
        return jsonify({'error': 'Unknown or non-physical sensor.'}), 400
    try:
        numeric = {k: float(v) for k, v in overrides.items()}
        if not all(np.isfinite(v) for v in numeric.values()):
            raise ValueError('Non-finite value')
    except (TypeError, ValueError):
        return jsonify({'error': 'Sensor values must be finite numbers.'}), 400

    original = SERIES[cycle, :14, time_index].astype(np.float64).copy()
    altered = original.copy()
    details = []
    for ch, value in numeric.items():
        i = PHYSICAL.index(ch)
        base = float(original[i])
        ref = ART['sensor_reference'][ch]
        sigma = max(float(np.std(SERIES[cycle, i, :])), float(ref['std']) * .03, 1e-6)
        delta = value - base
        details.append({'sensor_id': ch, 'base_value': round(base, 4),
                        'entered_value': round(value, 4), 'delta': round(delta, 4),
                        'delta_percent': round(delta / max(abs(base), 1e-6) * 100, 2),
                        'historical_z': round(abs(delta) / sigma, 2), 'unit': UNITS[ch]})
        altered[i] = value

    base_residuals = conditional_sensor_residuals(original, time_index)
    altered_residuals = conditional_sensor_residuals(altered, time_index)
    residual_rows = []
    for ch in PHYSICAL:
        b = base_residuals[ch]
        a = altered_residuals[ch]
        residual_rows.append({'sensor_id': ch, 'expected_from_other_sensors': round(a['expected'], 4),
                              'entered_or_observed_value': round(a['observed'], 4),
                              'conditional_residual': round(a['residual'], 4),
                              'conditional_z': round(a['conditional_z'], 2),
                              'baseline_conditional_z': round(b['conditional_z'], 2),
                              'residual_change_z': round(abs(a['conditional_z']) - abs(b['conditional_z']), 2),
                              'unit': UNITS[ch]})
    residual_rows.sort(key=lambda r: abs(r['conditional_z']), reverse=True)
    changed_residuals = [r for r in residual_rows if r['sensor_id'] in numeric]
    dominant = max(changed_residuals, key=lambda r: r['residual_change_z'])
    changed_outlier_count = sum(1 for r in changed_residuals if abs(r['conditional_z']) >= 2.5 and r['residual_change_z'] >= 1.5)
    dominant_isolated = (changed_outlier_count == 1 and abs(dominant['conditional_z']) >= 2.5
                         and dominant['residual_change_z'] >= 1.5)

    # Hold the what-if values for the chosen duration, then inspect the next
    # authentic recorded 30-second window. The source dataset is never modified.
    scenario_series = SERIES[cycle, :14, :].astype(np.float64).copy()
    hold_end = min(60, time_index + duration)
    for ch, value in numeric.items():
        scenario_series[PHYSICAL.index(ch), time_index:hold_end] = value
    follow_start = hold_end
    end_index = min(59, follow_start + lookahead - 1)
    future = SERIES[cycle, :14, follow_start:end_index + 1].astype(np.float64)
    temporal = []
    for ch, value in numeric.items():
        i = PHYSICAL.index(ch)
        local = SERIES[cycle, i, max(0, time_index - 5):time_index + 1].astype(np.float64)
        baseline_level = float(np.median(local))
        local_sigma = max(float(np.std(local)), float(np.std(SERIES[cycle, i, :])) * .15,
                          float(ART['sensor_reference'][ch]['std']) * .02, 1e-6)
        follow = future[i] if future.size else np.array([SERIES[cycle, i, min(59, time_index)]])
        tail = follow[-min(5, len(follow)):]
        tail_median = float(np.median(tail))
        returned = abs(tail_median - baseline_level) <= max(2.5 * local_sigma, abs(baseline_level) * .03)
        temporal.append({'sensor_id': ch, 'baseline_level': round(baseline_level, 4),
                         'followup_median': round(tail_median, 4), 'returned_near_baseline': bool(returned),
                         'followup_seconds': int(len(follow)), 'unit': UNITS[ch]})

    risk, if_score = anomaly_risk(altered, time_index)
    base_risk, _ = anomaly_risk(original, time_index)
    during_risks = [anomaly_risk(scenario_series[:, t], t)[0]
                    for t in range(time_index, hold_end)]
    baseline_during_risks = [anomaly_risk(SERIES[cycle, :14, t], t)[0]
                             for t in range(time_index, hold_end)]
    during_median_risk = float(np.median(during_risks)) if during_risks else risk
    baseline_during_median_risk = float(np.median(baseline_during_risks)) if baseline_during_risks else base_risk
    during_risk_increase = during_median_risk - baseline_during_median_risk
    future_risks = [anomaly_risk(SERIES[cycle, :14, t], t)[0]
                    for t in range(follow_start, end_index + 1)]
    future_median_risk = float(np.median(future_risks)) if future_risks else base_risk
    returned_count = sum(1 for item in temporal if item['returned_near_baseline'])
    all_returned = returned_count == len(temporal)
    relationship_inconsistent = sum(1 for r in changed_residuals if abs(r['conditional_z']) >= 2.5 and r['residual_change_z'] >= 1.5) >= 2
    changed_magnitude = max((abs(d['delta']) / max(float(np.std(SERIES[cycle, PHYSICAL.index(d['sensor_id']), :])), 1e-6)
                             for d in details), default=0.0)
    persistent_pattern = (not all_returned) and (during_risk_increase >= 15 or changed_magnitude >= 2.0)

    if dominant_isolated and all_returned:
        diagnosis = 'likely_sensor_measurement_anomaly'
        title = f"Likely {dominant['sensor_id']} measurement anomaly"
        severity = min(100.0, 38 + abs(dominant['conditional_z']) * 8)
        interpretation = (f"{dominant['sensor_id']} is the strongest mismatch against the other sensor readings, "
                          f"and its authentic follow-up trajectory returns near its prior level. This supports "
                          "a transient measurement issue; it does not prove sensor failure.")
        event_details = [{'sensor_id': dominant['sensor_id'], 'historical_z': max(abs(dominant['conditional_z']), 2.0)}]
    elif all_returned and len(numeric) >= 2 and (during_risk_increase >= 15 or changed_magnitude >= 2.0 or (relationship_inconsistent and changed_magnitude >= 1.5)):
        diagnosis = 'temporary_process_disturbance'
        title = f'Temporary process disturbance — readings recover after {hold_end - time_index} sec'
        severity = min(75.0, 22 + risk * .25 + changed_magnitude * 3)
        interpretation = ("Several readings changed, but the cross-sensor pattern does not identify a single "
                          "dominant sensor mismatch and the recorded follow-up returns near baseline. Treat this "
                          "as a temporary process disturbance, not a confirmed machine fault.")
        event_details = []
    elif persistent_pattern and relationship_inconsistent:
        diagnosis = 'persistent_operating_envelope_deviation'
        title = 'Persistent operating-envelope deviation — investigate'
        severity = min(100.0, 48 + risk * .25 + changed_magnitude * 2)
        interpretation = ("The combined sensor pattern remains unusual in the recorded follow-up and multiple "
                          "channels disagree with learned cross-sensor relationships. Inspect process conditions "
                          "and component evidence; this is not proof of a specific failed component.")
        event_details = [{'sensor_id': r['sensor_id'], 'historical_z': max(abs(r['conditional_z']), 2.0)}
                         for r in changed_residuals if abs(r['conditional_z']) >= 2.5 and r['residual_change_z'] >= 1.5]
    elif dominant_isolated:
        diagnosis = 'sensor_reading_requires_observation'
        title = f"{dominant['sensor_id']} reading is inconsistent — observe"
        severity = min(85.0, 30 + abs(dominant['conditional_z']) * 7)
        interpretation = ("One sensor disagrees with the other channels, but the follow-up does not yet establish "
                          "a clear return to baseline. Continue observing before deciding whether this is a sensor issue.")
        event_details = [{'sensor_id': dominant['sensor_id'], 'historical_z': max(abs(dominant['conditional_z']), 2.0)}]
    elif (relationship_inconsistent and changed_magnitude >= 1.5) or (risk - base_risk) >= 15:
        diagnosis = 'inconclusive_multisensor_deviation'
        title = 'Unusual multi-sensor pattern — cause inconclusive'
        severity = min(85.0, 28 + risk * .3 + changed_magnitude * 2)
        interpretation = ("The readings do not fit the learned cross-sensor pattern, but the evidence does not "
                          "reliably isolate a sensor fault or confirm a process fault. Review the trend and operating context.")
        event_details = []
    elif changed_magnitude >= 2.0:
        diagnosis = 'process_change_needs_observation'
        title = 'Process change — continue observing'
        severity = min(70.0, 20 + risk * .3)
        interpretation = "The combined snapshot differs from the learned reference. More follow-up is needed before assigning a cause."
        event_details = []
    else:
        diagnosis = 'within_learned_relationships'
        title = 'Readings are consistent with learned relationships'
        severity = min(30.0, risk * .3)
        interpretation = "The changed sensor combination remains reasonably consistent with learned relationships. No strong fault conclusion is supported."
        event_details = []

    # Component condition is shown separately from the what-if verdict. The RF
    # predicts the original recorded cycle's labelled condition; the point/short
    # duration override is not falsely treated as a full-cycle component change.
    predictions = model_predictions(X[cycle:cycle + 1])
    recorded_component_labels = {
        key: {'value': int(PROFILE[cycle, i]), 'label': LABELS[key].get(int(PROFILE[cycle, i]), str(int(PROFILE[cycle, i])))}
        for i, key in enumerate(TARGETS)
    }
    process_details = {
        'relationship_residuals': residual_rows,
        'dominant_mismatch_sensor': dominant['sensor_id'],
        'dominant_mismatch_conditional_z': dominant['conditional_z'],
        'temporal_followup': temporal,
        'scenario_duration_seconds': int(hold_end - time_index),
        'scenario_outlier_index_during_hold': round(during_median_risk, 1),
        'baseline_outlier_index_during_hold': round(baseline_during_median_risk, 1),
        'outlier_index_increase_during_hold': round(during_risk_increase, 1),
        'followup_window_seconds': int(future.shape[1]),
        'followup_median_outlier_index': round(future_median_risk, 1),
        'returned_sensor_count': returned_count,
        'changed_sensor_count': len(numeric),
        'changed_relationship_outlier_count': int(changed_outlier_count),
        'interpretation': interpretation,
        'what_if_note': 'Entered values are held for the selected what-if duration. After that, the next recorded data points are unchanged authentic source data.'
    }
    result = {'assessment_id': None, 'cycle_index': cycle, 'mode': 'unified', 'diagnosis': diagnosis,
              'title': title, 'severity_index': round(float(severity), 1),
              'sensor_snapshot_outlier_index': round(float(risk), 1),
              'baseline_snapshot_outlier_index': round(float(base_risk), 1),
              'snapshot_index_change': round(float(risk - base_risk), 1),
              'isolation_forest_raw_score': round(float(if_score), 5),
              'changed_sensors': details, 'component_predictions': predictions,
              'recorded_component_labels': recorded_component_labels,
              'component_findings': component_health(predictions), 'process_evidence': process_details,
              'source': 'Authentic UCI cycle with separately labelled duration-based what-if overlay',
              'disclaimer': 'Advisory prototype result. A statistical anomaly is not a confirmed machine fault, a verified sensor-failure probability, or a safety decision.'}
    summary_text = interpretation
    primary_sensor = dominant['sensor_id'] if diagnosis == 'likely_sensor_measurement_anomaly' else None
    assessment_id, created = save_assessment(cycle, 'unified', diagnosis, severity, primary_sensor,
                                              summary_text, result, event_details)
    result['assessment_id'] = assessment_id
    result['created_at'] = created
    return jsonify(result)

@app.get('/api/history')
def history():
    with connect() as con:
        rows=con.execute('SELECT id,created_at,cycle_index,mode,diagnosis,severity,sensor_id,summary FROM assessments ORDER BY created_at DESC LIMIT 30').fetchall()
    return jsonify({'items':[dict(r) for r in rows]})

@app.get('/api/maintenance')
def maintenance():
    items=[]
    with connect() as con:
        for ch in PHYSICAL:
            events=con.execute('SELECT COUNT(*),MAX(created_at),AVG(severity) FROM sensor_events WHERE sensor_id=?',(ch,)).fetchone()
            count=int(events[0] or 0); avg=float(events[2] or 0)
            # Transparent advisory index: recurrence + severity. Not a trained replacement probability.
            score=min(100, count*12 + avg*0.35)
            if count>=5 or score>=75: status='Inspection priority'
            elif count>=2 or score>=35: status='Monitor closely'
            elif count==1: status='Review event'
            else: status='No recorded events'
            items.append({'sensor_id':ch,'type':sensor_type(ch),'unit':UNITS[ch],'event_count':count,
                          'last_event':events[1],'average_event_severity':round(avg,1),'maintenance_priority':round(score,1),
                          'status':status,'recommendation':('Arrange inspection and verify calibration, wiring and mounting.' if count>=3 else 'Continue monitoring; verify calibration if the pattern repeats.' if count else 'No what-if anomaly events recorded in this local session.')})
    return jsonify({'items':items,'note':'Maintenance priority is a transparent recurrence-based advisory index supported by anomaly analysis. It is not a trained probability that a sensor must be replaced.'})

@app.get('/api/model-report')
def model_report():
    return jsonify(json.loads((ROOT/'reports/model_report.json').read_text(encoding='utf-8')))

if __name__=='__main__':
    with connect(): pass
    app.run(host='127.0.0.1',port=5001,debug=False,threaded=True)
