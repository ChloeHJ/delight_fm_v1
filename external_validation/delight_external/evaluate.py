"""Descriptive cell metrics, sample/disease units, and donor-aware comparisons."""
import itertools
import json
import numpy as np
import pandas as pd
from scipy import stats
from .common import output, dump, verify_complete


def metrics(frame, true='true_log2_pcw', pred='pred_log2_pcw'):
    a = frame[[true, pred]].dropna()
    x, y = a[true].to_numpy(), a[pred].to_numpy()
    d = y - x
    record = dict(n=len(a), bias=float(d.mean()) if len(d) else np.nan,
                  mae=float(np.abs(d).mean()) if len(d) else np.nan,
                  rmse=float(np.sqrt(np.mean(d*d))) if len(d) else np.nan,
                  pearson=np.nan, spearman=np.nan, r2=np.nan)
    if len(x) > 1 and np.ptp(x) > 0:
        record['r2'] = float(1 - (d*d).sum() / ((x-x.mean())**2).sum())
        if np.ptp(y) > 0:
            record['pearson'] = float(stats.pearsonr(x, y).statistic)
            record['spearman'] = float(stats.spearmanr(x, y).statistic)
    return record


def add_derived(frame):
    frame['pred_pcw'] = np.exp2(frame.pred_log2_pcw)
    frame['pred_age_years'] = (frame.pred_pcw - 40.) / 52.
    frame['residual_log2_pcw'] = frame.pred_log2_pcw - frame.true_log2_pcw
    frame['residual_age_years'] = frame.pred_age_years - frame.true_age_years
    frame['absolute_error_log2_pcw'] = frame.residual_log2_pcw.abs()
    frame['absolute_error_age_years'] = frame.residual_age_years.abs()
    return frame


def sample_summary(cells):
    keys = ['dataset', 'task', 'model', 'donor_id', 'sample_id', 'disease', 'health_group', 'location']
    result = add_derived(cells.groupby(keys, dropna=False, observed=True).agg(
        n_cells=('pred_log2_pcw', 'size'), pred_log2_pcw=('pred_log2_pcw', 'mean'),
        median_pred_log2_pcw=('pred_log2_pcw', 'median'),
        mean_cell_pred_pcw=('pred_pcw', 'mean'),
        true_log2_pcw=('true_log2_pcw', 'mean'), true_pcw=('true_pcw', 'mean'),
        true_age_years=('true_age_years', 'mean'), min_true_pcw=('true_pcw', 'min'),
        max_true_pcw=('true_pcw', 'max')).reset_index())
    result['sample_disease_id'] = [json.dumps([d, s, c], separators=(',', ':'))
                                   for d, s, c in zip(result.donor_id, result.sample_id, result.disease)]
    return result


def donor_summary(samples, location=True):
    keys = ['dataset', 'task', 'model', 'donor_id', 'disease', 'health_group']
    if location:
        keys.append('location')
    # Equal weighting of sample/disease/location units within a biological donor.
    return add_derived(samples.groupby(keys, observed=True, dropna=False).agg(
        n_cells=('n_cells', 'sum'), n_sample_units=('sample_id', 'size'),
        pred_log2_pcw=('pred_log2_pcw', 'mean'), true_log2_pcw=('true_log2_pcw', 'mean'),
        true_pcw=('true_pcw', 'mean'), true_age_years=('true_age_years', 'mean'),
        min_true_pcw=('min_true_pcw', 'min'), max_true_pcw=('max_true_pcw', 'max')).reset_index())


def adjusted_effect(frame, control, disease):
    a = frame[frame.disease.isin([control, disease])].dropna(subset=['residual_log2_pcw', 'true_log2_pcw'])
    x = np.column_stack([np.ones(len(a)), a.disease.eq(disease).astype(float), a.true_log2_pcw])
    if len(a) <= 3 or np.linalg.matrix_rank(x) < 3 or a.donor_id.nunique() < 4:
        return dict(age_adjusted_effect=np.nan, age_adjusted_cluster_se=np.nan, age_adjusted_p=np.nan)
    y = a.residual_log2_pcw.to_numpy()
    inv = np.linalg.pinv(x.T @ x)
    beta = inv @ x.T @ y
    residual = y - x @ beta
    meat = np.zeros((3, 3))
    donors = a.donor_id.to_numpy()
    for donor in np.unique(donors):
        mask = donors == donor
        score = x[mask].T @ residual[mask]
        meat += np.outer(score, score)
    g, n = a.donor_id.nunique(), len(a)
    cov = inv @ meat @ inv * (g/(g-1)) * ((n-1)/(n-3))
    se = float(np.sqrt(max(cov[1, 1], 0)))
    return dict(age_adjusted_effect=float(beta[1]), age_adjusted_cluster_se=se,
                age_adjusted_p=float(2 * stats.t.sf(abs(beta[1]/se), g-1)) if se > 0 else np.nan)


def compare_donors(donors, controls, bootstrap=2000, seed=42):
    records, paired_rows = [], []
    rng = np.random.default_rng(seed)
    labels = sorted(donors.disease.unique())
    for control, disease in itertools.product(controls, labels):
        if disease in controls or control not in labels:
            continue
        a = donors[donors.disease.eq(control)].set_index('donor_id')
        b = donors[donors.disease.eq(disease)].set_index('donor_id')
        shared = a.index.intersection(b.index)
        record = dict(control=control, disease=disease, n_control_donors=len(a), n_disease_donors=len(b),
                      n_paired_donors=len(shared))
        for column in ['residual_log2_pcw', 'residual_age_years', 'absolute_error_log2_pcw', 'absolute_error_age_years']:
            av, bv = a[column].dropna(), b[column].dropna()
            record['control_mean_' + column] = av.mean()
            record['disease_mean_' + column] = bv.mean()
            record['difference_' + column] = bv.mean() - av.mean()
            # One bootstrap multiplicity per biological donor, shared across both groups.
            union = av.index.union(bv.index)
            draws = []
            for _ in range(bootstrap):
                weights = pd.Series(rng.multinomial(len(union), np.repeat(1/len(union), len(union))), index=union) if len(union) else pd.Series(dtype=float)
                wa, wb = weights.reindex(av.index), weights.reindex(bv.index)
                if wa.sum() and wb.sum():
                    draws.append(np.average(bv, weights=wb) - np.average(av, weights=wa))
            bounds = np.quantile(draws, [.025, .975]) if draws else [np.nan, np.nan]
            record['ci_low_' + column], record['ci_high_' + column] = bounds
        delta = (b.loc[shared, 'residual_log2_pcw'] - a.loc[shared, 'residual_log2_pcw']).dropna()
        record['paired_mean_delta_log2_pcw'] = delta.mean()
        record['paired_wilcoxon_p'] = (float(stats.wilcoxon(delta).pvalue) if len(delta) >= 2 and np.any(delta != 0) else np.nan)
        for donor in delta.index:
            paired_rows.append(dict(donor_id=donor, control=control, disease=disease,
                                    delta_log2_pcw=delta.loc[donor]))
        record.update(adjusted_effect(donors, control, disease))
        records.append(record)
    result = pd.DataFrame(records)
    if len(result):
        # Benjamini-Hochberg correction within this task and tissue stratum.
        for column in ['age_adjusted_p', 'paired_wilcoxon_p']:
            valid = result[column].dropna().sort_values()
            q = valid.to_numpy() * len(valid) / np.arange(1, len(valid)+1)
            result.loc[valid.index, column + '_bh'] = np.minimum(1, np.minimum.accumulate(q[::-1])[::-1])
    return result, pd.DataFrame(paired_rows)


def plots(cells, donors, dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    groups = list(donors.groupby('disease', observed=True))
    for disease, d in groups:
        axes[0].scatter(d.true_log2_pcw, d.pred_log2_pcw, label=disease, alpha=.8, s=25)
    limits = [min(donors.true_log2_pcw.min(), donors.pred_log2_pcw.min()),
              max(donors.true_log2_pcw.max(), donors.pred_log2_pcw.max())]
    if np.isfinite(limits).all():
        axes[0].plot(limits, limits, color='grey', linestyle='--')
    axes[0].set(xlabel='Actual log2(PCW)', ylabel='Donor predicted log2(PCW)')
    axes[0].legend()
    rng = np.random.default_rng(42)
    for i, (label, d) in enumerate(groups):
        v = d.residual_log2_pcw.dropna()
        if len(v):
            axes[1].boxplot([v], positions=[i], widths=.5, showfliers=False)
            axes[1].scatter(i+rng.uniform(-.1, .1, len(v)), v, s=18)
    axes[1].set_xticks(range(len(groups)), [g[0] for g in groups], rotation=30)
    axes[1].axhline(0, color='grey', linestyle='--')
    axes[1].set_ylabel('Predicted − actual log2(PCW)')
    fig.tight_layout(); fig.savefig(dest / 'donor_age_and_residuals.png', dpi=180)
    fig.savefig(dest / 'donor_age_and_residuals.pdf'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    valid = cells.dropna(subset=['true_log2_pcw', 'pred_log2_pcw'])
    if len(valid):
        image = ax.hexbin(valid.true_log2_pcw, valid.pred_log2_pcw, gridsize=60, mincnt=1, bins='log')
        fig.colorbar(image, ax=ax, label='Cell count (log scale)')
    ax.set(xlabel='Actual log2(PCW)', ylabel='Cell predicted log2(PCW)')
    fig.tight_layout(); fig.savefig(dest / 'cell_age_hexbin.png', dpi=180); plt.close(fig)


def evaluate_task(cfg, task, bootstrap=2000):
    spec = cfg['tasks'][task]
    source = output(cfg) / 'predictions' / task
    if not (source / 'complete.json').exists():
        raise ValueError(f'Prediction is not complete: {task}')
    verify_complete(source)
    manifest = json.loads((source / 'manifest.json').read_text())
    if not manifest['parts']:
        raise ValueError('No predicted cells for ' + task)
    cells = pd.concat([pd.read_parquet(source / p) for p in manifest['parts']])
    if not cells.index.is_unique:
        raise ValueError('Duplicated prediction cell IDs')
    dest = output(cfg) / 'evaluation' / task
    dest.mkdir(parents=True, exist_ok=True)
    samples = sample_summary(cells.reset_index())
    donors = donor_summary(samples)
    samples.to_csv(dest / 'sample_disease_predictions.csv', index=False)
    donors.to_csv(dest / 'donor_disease_location_predictions.csv', index=False)
    global_donors = donor_summary(samples, location=False)
    global_donors.to_csv(dest / 'donor_disease_predictions.csv', index=False)
    metric_rows = []
    for level, frame in [('cell', cells), ('sample_disease', samples), ('donor_disease', global_donors)]:
        for disease, sub in [('ALL', frame)] + list(frame.groupby('disease', observed=True)):
            for scale, t, p in [('log2_pcw', 'true_log2_pcw', 'pred_log2_pcw'),
                                ('age_years', 'true_age_years', 'pred_age_years')]:
                metric_rows.append(dict(level=level, disease=disease, scale=scale, **metrics(sub, t, p)))
    pd.DataFrame(metric_rows).to_csv(dest / 'metrics.csv', index=False)
    controls = cfg['datasets'][spec['dataset']]['control_labels']
    comparisons, pairs = [], []
    strata = [('ALL', global_donors)] + list(donors.groupby('location', observed=True))
    for location, sub in strata:
        comp, paired = compare_donors(sub, controls, bootstrap)
        comp['location'] = location; paired['location'] = location
        comparisons.append(comp); pairs.append(paired)
    pd.concat(comparisons, ignore_index=True).to_csv(dest / 'disease_comparisons.csv', index=False)
    pd.concat(pairs, ignore_index=True).to_csv(dest / 'paired_donor_differences.csv', index=False)
    # Composition-aware descriptive summaries; cells are never used as independent hypothesis-test units.
    cells.groupby(['disease', 'location', 'lineage', 'cell_type'], observed=True, dropna=False).agg(
        n_cells=('pred_log2_pcw', 'size'), n_donors=('donor_id', 'nunique'),
        mean_residual_log2_pcw=('residual_log2_pcw', 'mean'),
        median_residual_log2_pcw=('residual_log2_pcw', 'median')).to_csv(dest / 'cell_type_residuals.csv')
    plots(cells, global_donors, dest)
    dump(dest / 'report.json', dict(task=task, n_cells=len(cells), n_sample_disease_location_units=len(samples),
        n_biological_donors=int(cells.donor_id.nunique()), bootstrap_replicates=bootstrap,
        missing_actual_age_cells=int(cells.true_pcw.isna().sum()),
        mixed_age_sample_units=int((samples.max_true_pcw - samples.min_true_pcw > .01).sum()),
        notes=['Residual = predicted minus actual; positive means older predicted age.',
               'Cell metrics are descriptive. CIs resample biological donors, jointly across disease groups.',
               'Sample unit = donor ID + sample ID + disease + location.',
               'Donor predictions average sample-unit mean log2 predictions with equal sample weights.',
               'Converted donor PCW = 2**mean_log2_prediction; mean_cell_pred_pcw is separately reported.',
               'Age adjustment uses residual ~ disease + actual log2(PCW), with donor-clustered SE.',
               'Donor bootstrap and paired tests describe association; tissue composition and age overlap matter.',
               'Actual-age interpretation follows the configured dataset metadata and units.']))
    print('Evaluated:', task, flush=True)


def collect(cfg):
    """Combine small summaries after all requested tasks have been evaluated."""
    summaries = {}
    for task, spec in cfg['tasks'].items():
        source = output(cfg) / 'evaluation' / task
        if not (source / 'report.json').exists():
            raise FileNotFoundError(f'Evaluate {task} before collecting the full analysis')
        for name in ['metrics', 'sample_disease_predictions', 'donor_disease_predictions',
                     'donor_disease_location_predictions', 'disease_comparisons', 'paired_donor_differences']:
            try:
                frame = pd.read_csv(source / (name + '.csv'), dtype={'donor_id': str, 'sample_id': str})
            except pd.errors.EmptyDataError:
                continue
            for key, value in [('task', task), ('dataset', spec['dataset']), ('model', spec['model']),
                               ('model_cell_scope', spec.get('lineage', 'all_input_cells'))]:
                frame[key] = value
            summaries.setdefault(name, []).append(frame)
    dest = output(cfg) / 'combined'
    dest.mkdir(parents=True, exist_ok=True)
    for name, frames in summaries.items():
        pd.concat(frames, ignore_index=True).to_csv(dest / (name + '.csv'), index=False)
    print('Combined result tables:', dest, flush=True)
