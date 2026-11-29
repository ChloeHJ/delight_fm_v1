import argparse
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
def load_script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class SubmissionTests(unittest.TestCase):
    def test_resource_limits_and_arrays(self):
        module=load_script('submit_workflow')
        cfg={'datasets':dict.fromkeys(['a','b','c','d','e']),
             'tasks':{str(i):{'model':'delight-fm-age'} for i in range(11)}}
        args=argparse.Namespace(config=str(ROOT/'config/external_datasets.json'),gpu_partition='gpu-ada',
            cpu_partition=None,chunk_size=2048,batch_size=16,bootstrap=2000)
        jobs=module.build_jobs(cfg,ROOT,args)
        self.assertEqual([j[0] for j in jobs],['audit','prepare','tokenize','fit','predict','evaluate','collect'])
        expected_cpu_times={'audit':'00:30:00','prepare':'12:00:00','tokenize':'12:00:00',
                            'evaluate':'04:00:00','collect':'00:30:00'}
        for stage,command,tail in jobs:
            if stage in ['fit','predict']:
                self.assertIn('--time=1-00:00:00',command)
                self.assertIn('--gpus=1',command)
            else:
                self.assertIn('--time='+expected_cpu_times[stage],command)
                self.assertNotIn('--mem=48G',command)
                self.assertNotIn('--gpus=1',command)
        self.assertIn('--cpus-per-task=1',jobs[0][1])
        self.assertIn('--mem=8G',jobs[0][1])
        self.assertIn('--cpus-per-task=1',jobs[-1][1])
        self.assertIn('--mem=4G',jobs[-1][1])
        self.assertIn('--array=0-10',jobs[4][1])
        self.assertIn('--array=0-4',jobs[1][1])
        for _, command, _ in jobs:
            for argument in command:
                if argument.startswith('--array='):
                    self.assertNotIn('%', argument)

    def test_calli_release_configuration(self):
        import json
        cfg=json.loads((ROOT/'config/external_datasets.json').read_text())
        self.assertEqual(list(cfg['datasets']), ['calli'])
        self.assertEqual(len(cfg['tasks']), 5)
        self.assertEqual(cfg['datasets']['calli']['value_maps']['lineage']['Stroma'],'stromal')
        self.assertEqual(cfg['tasks']['calli_ileum__epi-ileum-age']['lineage'],'epithelium_ileum')
        self.assertEqual(cfg['tasks']['calli_colon__epi-colon-age']['lineage'],'epithelium_colon')
        self.assertNotIn('merged_fit', cfg)
        self.assertEqual(cfg['models']['delight-fm-age'],'models/delight-fm-age')

    def test_per_array_task_dispatch(self):
        module=load_script('run_stage')
        cfg={'datasets':{'a':{},'b':{}},'tasks':{'t1':{},'t2':{}}}
        self.assertEqual(module.stage_command(cfg,'prepare',1),['prepare','--dataset','b','--chunk-size','2048'])
        self.assertEqual(module.stage_command(cfg,'predict',1),['predict','--task','t2','--batch-size','16'])
        self.assertEqual(module.stage_command(cfg,'evaluate',0),['evaluate','--task','t1','--bootstrap','2000'])


if __name__=='__main__':unittest.main()
