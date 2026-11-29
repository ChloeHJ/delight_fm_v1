#!/usr/bin/env python
"""Dispatch one configured dataset/task per Slurm array element."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from delight_external.common import load_config


def stage_command(cfg, stage, index, chunk_size=2048, batch_size=16, bootstrap=2000):
    if stage == 'fit':
        from delight_external.runner import fitting_step
        return fitting_step(cfg)
    if stage == 'prepare':
        name = list(cfg['datasets'])[index]
        return ['prepare','--dataset',name,'--chunk-size',str(chunk_size)]
    if stage in ['tokenize','predict','evaluate']:
        name = list(cfg['tasks'])[index]
        cmd = [stage,'--task',name]
        if stage=='predict':cmd += ['--batch-size',str(batch_size)]
        if stage=='evaluate':cmd += ['--bootstrap',str(bootstrap)]
        return cmd
    if stage in ['audit','collect']:
        return [stage]
    raise ValueError('Unknown stage: '+stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--stage',required=True)
    p.add_argument('--chunk-size',type=int,default=2048)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--bootstrap',type=int,default=2000)
    args=p.parse_args()
    cfg=load_config(args.config)
    command=stage_command(cfg,args.stage,int(os.environ.get('SLURM_ARRAY_TASK_ID','0')),
                          args.chunk_size,args.batch_size,args.bootstrap)
    if command is None:
        print('Verified merged age model already exists; skipping fitting.',flush=True)
        return
    print('Running:',command,flush=True)
    subprocess.run([sys.executable,'-m','delight_external','--config',cfg['_path'],*command],check=True)


if __name__=='__main__':main()
