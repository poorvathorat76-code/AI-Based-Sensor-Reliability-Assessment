from pathlib import Path
import unittest
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

class DataIntegrityTests(unittest.TestCase):
    def test_original_archive_contains_raw_channels(self):
        archive = ROOT / 'data/raw/condition-monitoring-hydraulic-systems.zip'
        self.assertTrue(archive.exists())
        with zipfile.ZipFile(archive) as z:
            names = set(z.namelist())
            for name in ['profile.txt','PS1.txt','PS6.txt','EPS1.txt','FS1.txt','FS2.txt','TS1.txt','TS4.txt','VS1.txt','description.txt','documentation.txt']:
                self.assertIn(name, names)

    def test_derived_channels_are_not_counted_as_physical(self):
        data = np.load(ROOT / 'data/processed/hydraulic_features.npz', allow_pickle=False)
        channels = data['channels'].tolist()
        self.assertEqual(len(channels[:14]), 14)
        self.assertEqual(channels[14:], ['CE','CP','SE'])

if __name__ == '__main__':
    unittest.main()
