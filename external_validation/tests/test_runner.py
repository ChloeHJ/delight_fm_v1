import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
from delight_external.common import load_config
from delight_external.runner import fitting_step, plan, run_all

ROOT = Path(__file__).resolve().parents[1]


class RunnerTests(unittest.TestCase):
    def test_default_step_order(self):
        cfg = load_config(ROOT / 'config/external_datasets.json')
        with patch('delight_external.runner.fitting_step', return_value=['fit-merged']):
            steps = plan(cfg, 2048, 16, 100, 'cuda')
        self.assertEqual([s[0] for s in steps], ['audit','prepare','tokenize','fit-merged','predict','evaluate','collect'])

    def test_lineage_only_skips_fit(self):
        self.assertIsNone(fitting_step({'tasks': {'t': {'model': 'epi-ileum-age'}}}))

    def test_interrupted_fit_selects_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(_base=tmp, models={'delight-fm-age':'model'},
                       tasks={'t':{'model':'delight-fm-age'}}, merged_fit={})
            self.assertEqual(fitting_step(cfg), ['fit-merged'])
            (Path(tmp)/'model/trainer/checkpoint-2000').mkdir(parents=True)
            self.assertEqual(fitting_step(cfg), ['fit-merged','--resume'])

    def test_completed_fit_verified_and_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'model'; dest.mkdir()
            cfg = dict(_base=tmp, models={'delight-fm-age':'model'},
                       tasks={'t':{'model':'delight-fm-age'}}, merged_fit={'seed':73})
            (dest/'fit_complete.json').write_text(json.dumps(dict(model_files={'weight':'sha'},training_settings={'seed':73})))
            with patch('delight_external.models.model_files', return_value={'weight':'sha'}):
                self.assertIsNone(fitting_step(cfg))
            with patch('delight_external.models.model_files', return_value={'weight':'changed'}):
                with self.assertRaises(ValueError):
                    fitting_step(cfg)

    def test_failure_stops_later_stages_and_records_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp)/'config.json'; cfg_path.write_text('{}')
            cfg = dict(_base=tmp, _path=str(cfg_path), output='results')
            child = Mock(stdout=iter(['stage failed\n']))
            child.wait.return_value = 2
            child.poll.return_value = 2
            with patch('delight_external.runner.plan', return_value=[['audit'], ['collect']]), \
                 patch('delight_external.runner.subprocess.Popen', return_value=child) as popen:
                with self.assertRaises(subprocess.CalledProcessError):
                    run_all(cfg)
            self.assertEqual(popen.call_count, 1)
            status = json.loads((Path(tmp)/'results/run_status.json').read_text())
            self.assertEqual(status['state'], 'failed')
            self.assertEqual(len(status['steps']), 1)
            self.assertIn('stage failed', Path(status['steps'][0]['log']).read_text())


if __name__ == '__main__':
    unittest.main()
