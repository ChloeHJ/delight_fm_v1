#!/usr/bin/env python
"""Submit a dependency-linked external-validation workflow with stage-specific CPU requests and 24-hour GPU jobs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess


# Initial scheduling estimates, not measured full-analysis runtimes.
# Stage: (Slurm time limit, CPUs per task, memory).
RESOURCES = {
    'audit': ('00:30:00', 1, '8G'),
    'prepare': ('12:00:00', 4, '32G'),
    'tokenize': ('12:00:00', 4, '16G'),
    'fit': ('1-00:00:00', 4, '48G'),
    'predict': ('1-00:00:00', 4, '48G'),
    'evaluate': ('04:00:00', 4, '32G'),
    'collect': ('00:30:00', 1, '4G'),
}


def build_jobs(cfg, base, args):
    config = Path(args.config).resolve()
    logs = base / 'logs'
    template = Path(__file__).resolve().with_name('stage.slurm')
    common = ['sbatch', '--parsable', '--ntasks=1', '--chdir='+str(base),
              '--output='+str(logs/'%x.%A_%a.out'), '--error='+str(logs/'%x.%A_%a.err')]
    stages = [('audit', None, False), ('prepare', len(cfg['datasets']), False),
              ('tokenize', len(cfg['tasks']), False)]
    if any(t['model']=='delight-fm-age' for t in cfg['tasks'].values()):
        stages.append(('fit', None, True))
    stages += [('predict', len(cfg['tasks']), True), ('evaluate', len(cfg['tasks']), False),
               ('collect', None, False)]
    jobs = []
    for stage, count, gpu in stages:
        time_limit, cpus, memory = RESOURCES[stage]
        command = common + ['--job-name=external-'+stage, '--time='+time_limit,
                            '--cpus-per-task='+str(cpus), '--mem='+memory]
        partition = args.gpu_partition if gpu else args.cpu_partition
        if partition:
            command += ['--partition='+partition]
        if gpu:
            command += ['--gpus=1']
        if count is not None:
            command += [f'--array=0-{count-1}']
        jobs.append((stage, command, [str(template), str(config), stage,
            '--chunk-size', str(args.chunk_size), '--batch-size', str(args.batch_size),
            '--bootstrap', str(args.bootstrap)]))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='config/external_datasets.json')
    p.add_argument('--gpu-partition', default='gpu-ada')
    p.add_argument('--cpu-partition', default=None, help='Omit to use scheduler default')
    for flag, default in [('chunk-size',2048),
                          ('batch-size',16), ('bootstrap',2000)]:
        p.add_argument('--'+flag, type=int, default=default)
    p.add_argument('--plan', action='store_true', help='Show jobs without submitting')
    args = p.parse_args()
    for key in ['chunk_size','batch_size','bootstrap']:
        if getattr(args,key)<1:
            p.error(key+' must be positive')
    config = Path(args.config).resolve()
    cfg = json.loads(config.read_text())
    base = config.parent.parent
    if not cfg['datasets'] or not cfg['tasks']:
        p.error('Configuration must have at least one dataset and task')
    jobs = build_jobs(cfg, base, args)
    if args.plan:
        for i, (stage, command, tail) in enumerate(jobs):
            dependency = [] if i == 0 else ['--dependency=afterok:PREVIOUS_JOB']
            print(stage+': '+json.dumps(command+dependency+tail))
        print('CPU requests vary by stage (30 minutes to 12 hours). GPU jobs: 24 hours. Arrays have no concurrency cap; Slurm account limits apply. Nothing submitted.')
        return
    (base/'logs').mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    manifest = base/'logs'/('submission.'+stamp+'.json')
    record = dict(config=str(config), state='submitting', jobs=[])
    def save():
        tmp = manifest.with_suffix('.tmp')
        tmp.write_text(json.dumps(record,indent=2)+'\n')
        os.replace(tmp,manifest)
    save()
    previous = None
    try:
        for stage, command, tail in jobs:
            if previous:
                command = command+['--dependency=afterok:'+previous]
            command += tail
            result = subprocess.run(command, check=True, text=True, capture_output=True)
            job_id = result.stdout.strip().split(';')[0]
            if not job_id.isdigit():
                raise ValueError('Unexpected sbatch job ID: '+result.stdout)
            record['jobs'].append(dict(stage=stage,job_id=job_id,command=command))
            previous = job_id
            save()
            print(f'{stage}: job {job_id}',flush=True)
    except Exception as error:
        record['state']='submission_failed';record['error']=str(error);save()
        if isinstance(error, subprocess.CalledProcessError):
            print(error.stderr,flush=True)
        raise
    record['state']='submitted';save()
    print('Submission record:',manifest)
    print('Do not submit a second overlapping workflow against the same output directory.')


if __name__=='__main__':
    main()
