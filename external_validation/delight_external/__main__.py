import argparse
import json
from .common import load_config, resolve, output, dump, file_stamp


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def main():
    parser = argparse.ArgumentParser(description='External H5AD age prediction using released DELIGHT-FM resources')
    parser.add_argument('--config', default='config/external_datasets.json')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    sub.add_parser('audit')
    sub.add_parser('collect')
    p = sub.add_parser('run-all', help='Run all configured stages sequentially with logs and automatic reuse')
    p.add_argument('--chunk-size', type=positive_int, default=2048)
    p.add_argument('--batch-size', type=positive_int, default=16)
    p.add_argument('--bootstrap', type=positive_int, default=2000)
    p.add_argument('--device', default='cuda')
    p.add_argument('--plan', action='store_true', help='Print stage order without executing any analysis')
    p = sub.add_parser('prepare'); p.add_argument('--dataset'); p.add_argument('--chunk-size', type=positive_int, default=2048)
    for command in ('tokenize', 'predict', 'evaluate'):
        p = sub.add_parser(command); p.add_argument('--task')
        if command == 'predict':
            p.add_argument('--batch-size', type=positive_int, default=16); p.add_argument('--device', default='cuda')
        if command == 'evaluate':
            p.add_argument('--bootstrap', type=positive_int, default=2000)
    p = sub.add_parser('fit-merged'); p.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == 'run-all':
        from .runner import run_all
        run_all(cfg, args.chunk_size, args.batch_size, args.bootstrap, args.device, args.plan)
    elif args.command == 'list':
        for i, (name, task) in enumerate(cfg['tasks'].items()):
            print(i, name, task['dataset'], task['model'], task.get('lineage', 'ALL'), sep='\t')
    elif args.command == 'audit':
        import anndata as ad
        from .data import metadata
        report = {}
        for name, spec in cfg['datasets'].items():
            path = resolve(cfg, spec['path'])
            a = ad.read_h5ad(path, backed='r')
            try:
                obs = metadata(a.obs, spec)
                report[name] = dict(input=file_stamp(path), n_cells=a.n_obs, n_genes=a.n_vars,
                    n_donors=int(obs.donor_id.nunique()), n_samples=int(obs.sample_id.nunique()),
                    disease_counts=obs.disease.value_counts().to_dict(),
                    lineage_counts=obs.lineage.value_counts().to_dict(),
                    actual_pcw_range=[float(obs.true_pcw.min()), float(obs.true_pcw.max())] if obs.true_pcw.notna().any() else None,
                    missing_actual_age=int(obs.true_pcw.isna().sum()), expression=spec['expression'])
            finally:
                a.file.close()
        dump(output(cfg) / 'input_audit.json', report)
        print(json.dumps(report, indent=2))
    elif args.command == 'collect':
        from .evaluate import collect
        collect(cfg)
    elif args.command == 'prepare':
        from .data import prepare
        names = [args.dataset] if args.dataset else list(cfg['datasets'])
        for name in names:
            prepare(cfg, name, args.chunk_size)
    elif args.command == 'fit-merged':
        from .models import fit_merged
        fit_merged(cfg, args.resume)
    else:
        from .pipeline import tokenize_task, predict_task
        from .evaluate import evaluate_task
        names = [args.task] if args.task else list(cfg['tasks'])
        for task in names:
            if args.command == 'tokenize':
                tokenize_task(cfg, task)
            elif args.command == 'predict':
                predict_task(cfg, task, args.batch_size, args.device)
            else:
                evaluate_task(cfg, task, args.bootstrap)


if __name__ == '__main__':
    main()
