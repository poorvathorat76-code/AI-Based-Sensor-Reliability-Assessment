from pathlib import Path
import unittest
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

class ModelArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features = np.load(ROOT / 'data/processed/hydraulic_features.npz', allow_pickle=False)
        cls.series = np.load(ROOT / 'data/processed/hydraulic_series_60pt.npz', allow_pickle=False)['series']
        cls.artifact = joblib.load(ROOT / 'models/hydraulic_ai_models.joblib')

    def test_dataset_dimensions(self):
        self.assertEqual(self.features['X'].shape, (2205, 255))
        self.assertEqual(self.series.shape, (2205, 17, 60))

    def test_exactly_two_project_models(self):
        self.assertEqual(type(self.artifact['machine_model']).__name__, 'RandomForestClassifier')
        self.assertEqual(type(self.artifact['sensor_snapshot_model'].named_steps['detector']).__name__, 'IsolationForest')

    def test_component_prediction(self):
        prediction = self.artifact['machine_model'].predict(self.features['X'][:1])
        self.assertEqual(prediction.shape, (1,))
        self.assertEqual(self.artifact['joint_component_values'][int(prediction[0])].shape, (4,))

    def test_sensor_snapshot_prediction(self):
        snapshot = self.series[0, :14, 30]
        row = np.concatenate([snapshot, np.array([30/59], dtype=np.float32)]).reshape(1, 15)
        score = self.artifact['sensor_snapshot_model'].decision_function(row)
        self.assertEqual(score.shape, (1,))
        self.assertTrue(np.isfinite(score[0]))

if __name__ == '__main__':
    unittest.main()
