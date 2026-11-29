"""Dataset-independent metadata mapping and bounded-memory RNA preparation."""
from pathlib import Path
import json
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from .common import resolve, output, signature, file_stamp, code_hashes, dump, check_complete, complete


def metadata(obs, spec):
    result = obs.copy()
    if not result.index.is_unique:
        raise ValueError('Cell IDs must be unique within an input H5AD')
    result.index = result.index.astype(str)
    result.index.name = 'cell_id'
    for dest, source in spec['columns'].items():
        result[dest] = obs[source].astype(str).to_numpy()
        if obs[source].isna().any():
            raise ValueError(f'Missing values in metadata column {source}')
    for key, value in spec.get('constants', {}).items():
        result[key] = value
    for dest, mapping in spec.get('value_maps', {}).items():
        source = result[dest].astype(str)
        result[dest] = source.map(mapping).fillna('unassigned')
    if 'lineage' not in result:
        result['lineage'] = 'unassigned'
    if 'lineage_map' in spec:
        result['lineage'] = result['cell_type'].map(spec['lineage_map']).fillna('unassigned')
    group_map = spec.get('group_map', {})
    result['health_group'] = result['disease'].map(group_map).fillna('unknown')
    # Preserve original annotations; canonical columns are added, never inferred from age.
    age = spec.get('age')
    result['true_pcw'] = np.nan
    result['age_label_source'] = 'unavailable'
    result['age_was_overridden'] = False
    if age:
        values = pd.to_numeric(obs[age['column']], errors='coerce').astype(float).copy()
        values[values < 0] = np.nan  # Includes R integer NA sentinel.
        for donor, value in age.get('donor_overrides', {}).items():
            mask = result['donor_id'].eq(donor)
            values.loc[mask] = float(value)
            result.loc[mask, 'age_was_overridden'] = True
        unit = age['unit']
        if unit == 'years':
            pcw = values * age.get('weeks_per_year', 52.0) + age.get('birth_offset_pcw', 40.0)
        elif unit == 'pcw':
            pcw = values
        elif unit == 'gestational_weeks':
            pcw = values - age.get('gestational_offset', 2.0)
        else:
            raise ValueError('age.unit must be years, pcw, or gestational_weeks')
        result['true_pcw'] = pcw.to_numpy()
        result['age_label_source'] = age.get('description', age['column'])
    result.loc[result.true_pcw <= 0, 'true_pcw'] = np.nan
    result['true_log2_pcw'] = np.log2(result.true_pcw)
    # A shared chronological conversion; negative NEC values are retained as developmental age.
    result['true_age_years'] = (result.true_pcw - 40.0) / 52.0
    return result


def normalized(matrix, genes, kind, target_sum):
    """Collapse exact duplicate genes, preserving molecule mass before ranking."""
    x = sparse.csr_matrix(matrix, dtype=np.float64)
    x.sum_duplicates()
    if not np.isfinite(x.data).all() or (x.data < 0).any():
        raise ValueError('Expression must be finite and nonnegative')
    if kind not in ('counts', 'log1p'):
        raise ValueError('expression.kind must explicitly be counts or log1p')
    if kind == 'counts' and not np.allclose(x.data, np.rint(x.data), atol=1e-6, rtol=0):
        raise ValueError('Declared counts contain noninteger values; inspect input/layer')
    names = pd.Index([str(g).split('.')[0] if str(g).startswith('ENSG') else str(g) for g in genes])
    unique = names.drop_duplicates()
    if not names.is_unique:
        if kind == 'log1p':
            x.data = np.expm1(x.data)
        mapping = sparse.csr_matrix((np.ones(len(names)), (np.arange(len(names)), unique.get_indexer(names))),
                                    shape=(len(names), len(unique)))
        x = (x @ mapping).tocsr()
        if kind == 'log1p':
            x.data = np.log1p(x.data)
    if kind == 'counts':
        totals = np.asarray(x.sum(axis=1)).ravel()
        factors = np.divide(target_sum, totals, out=np.zeros_like(totals), where=totals > 0)
        x = sparse.diags(factors) @ x
        x.data = np.log1p(x.data)
    x = x.astype(np.float32).tocsr()
    x.eliminate_zeros()
    x.sort_indices()
    return x, unique


def prepare(cfg, name, chunk_size=2048):
    spec = cfg['datasets'][name]
    path = resolve(cfg, spec['path'])
    dest = output(cfg) / 'prepared' / name
    binding = signature(dict(spec=spec, input=file_stamp(path), chunk_size=chunk_size, code=code_hashes()))
    if check_complete(dest, binding):
        print('Prepared already:', name, flush=True)
        return
    # An interrupted prepare is rerun into the same deterministic part names.
    dest.mkdir(parents=True, exist_ok=True)
    source = ad.read_h5ad(path, backed='r')
    try:
        meta = metadata(source.obs, spec)
        relevant = {task: entry for task, entry in cfg.get('tasks', {}).items() if entry['dataset'] == name}
        routing = meta[['donor_id', 'sample_id', 'disease', 'location', 'cell_type', 'lineage']].copy()
        routing['lineage_assignment_status'] = np.where(meta.lineage.eq('unassigned'), 'unassigned', 'assigned')
        reasons = meta.cell_type.map(spec.get('unassigned_lineage_reasons', {}))
        routing['lineage_assignment_reason'] = np.where(meta.lineage.eq('unassigned'),
            reasons.fillna('No explicit lineage mapping; retained in the prepared dataset'), 'Assigned by configured annotation mapping')
        routes = {lineage: json.dumps([task for task, entry in relevant.items()
            if not entry.get('lineage') or entry['lineage'] == lineage]) for lineage in meta.lineage.unique()}
        routing['prediction_tasks'] = meta.lineage.map(routes)
        routing['has_prediction_task'] = routing.prediction_tasks.ne('[]')
        routing.to_csv(dest / 'cell_routing.csv.gz')
        meta['lineage_assignment_status'] = routing.lineage_assignment_status
        meta['lineage_assignment_reason'] = routing.lineage_assignment_reason
        dump(dest / 'processing_audit.json', dict(n_input_cells=source.n_obs, n_prepared_cells=source.n_obs,
            n_cells_removed_during_preparation=0, n_cells_without_any_prediction_task=int((~routing.has_prediction_task).sum()),
            lineage_counts=meta.lineage.value_counts().to_dict(),
            cell_filters_applied=[], qc_note='No mitochondrial, doublet, disease, site, age, or minimum-gene cell filtering',
            expression_source=spec['expression'].get('source', 'X'), input_expression_kind=spec['expression']['kind'],
            normalize_and_log1p=spec['expression']['kind'] == 'counts',
            target_sum=spec['expression'].get('target_sum', 10000.0),
            duplicate_genes='Sum counts, or sum expm1 values before restoring log1p',
            unknown_genes='Omitted during model-specific tokenization; coverage recorded',
            tokenization='Positive mapped expression only; frozen reference z scoring; clipping to +/-5; top 2048',
            prediction_exclusions='Model-specific cells with zero positive mapped genes; see tokens/TASK/excluded_cells.csv',
            age_handling=spec.get('age'), unassigned_lineage_reasons=spec.get('unassigned_lineage_reasons', {})))
        meta.to_csv(dest / 'metadata.csv.gz')
        meta.groupby(['disease', 'health_group', 'location', 'lineage'], dropna=False, observed=True).size().rename('n_cells').to_csv(dest / 'composition.csv')
        meta.groupby(['donor_id', 'sample_id', 'disease', 'location'], observed=True, dropna=False).agg(
            n_cells=('true_pcw', 'size'), min_pcw=('true_pcw', 'min'), max_pcw=('true_pcw', 'max')).to_csv(dest / 'sample_metadata.csv')
        exp = spec['expression']
        layer = exp.get('source', 'X')
        if layer == 'raw':
            if source.raw is None:
                raise ValueError(f'{name} has no .raw')
            matrix, genes = source.raw.X, source.raw.var_names
        elif layer == 'X':
            matrix, genes = source.X, source.var_names
        else:
            # Backed AnnData eagerly loads layers; prefer X/raw for very large objects.
            matrix, genes = source.layers[layer], source.var_names
        parts = []
        for start in range(0, source.n_obs, chunk_size):
            end = min(start + chunk_size, source.n_obs)
            x, names = normalized(matrix[start:end], genes, exp['kind'], exp.get('target_sum', 10000.0))
            obj = ad.AnnData(x, obs=meta.iloc[start:end].copy(), var=pd.DataFrame(index=names))
            obj.uns['external_preparation'] = dict(source=str(path), expression_source=layer,
                input_kind=exp['kind'], target_sum=exp.get('target_sum', 10000.0), output_kind='log1p')
            part = f'parts/part-{start:09d}.h5ad'
            (dest / 'parts').mkdir(exist_ok=True)
            obj.write_h5ad(dest / part, compression='gzip')
            parts.append(part)
            if start % (chunk_size * 20) == 0:
                print(f'Prepare {name}: {end}/{source.n_obs}', flush=True)
        objects = export_objects(dest, parts, meta, spec.get('export_lineage_objects', []))
        dump(dest / 'manifest.json', dict(dataset=name, source=file_stamp(path), n_cells=source.n_obs,
             parts=parts, lineage_objects=objects, expression=exp, missing_age=int(meta.true_pcw.isna().sum()),
             lineage_counts=meta.lineage.value_counts().to_dict(), dataset_spec=spec))
        complete(dest, binding, dataset=name, n_cells=source.n_obs)
    finally:
        source.file.close()


def export_objects(dest, parts, metadata, lineages):
    """Write full lineage H5ADs by appending CSR chunks, bounding expression memory."""
    import h5py
    if not lineages:
        return []
    first = ad.read_h5ad(dest / parts[0], backed='r')
    var = first.var.copy()
    first.file.close()
    folder = dest / 'objects'
    folder.mkdir(exist_ok=True)
    handles, offsets, objects = {}, {}, []
    try:
        for lineage in lineages:
            obs = metadata.loc[metadata.lineage.eq(lineage)].copy()
            if obs.empty:
                continue
            target = folder / (lineage + '.partial.h5ad')
            ad.AnnData(obs=obs, var=var).write_h5ad(target)
            handle = h5py.File(target, 'a')
            if 'X' in handle:
                del handle['X']
            group = handle.create_group('X')
            group.attrs['encoding-type'] = 'csr_matrix'
            group.attrs['encoding-version'] = '0.1.0'
            group.attrs['shape'] = np.array([len(obs), len(var)], dtype=np.int64)
            for field, dtype in [('data', 'float32'), ('indices', 'int32'), ('indptr', 'int64')]:
                group.create_dataset(field, shape=(1 if field == 'indptr' else 0,),
                                     maxshape=(None,), dtype=dtype, chunks=True, compression='gzip')
            group['indptr'][0] = 0
            handles[lineage] = handle
            offsets[lineage] = dict(rows=0, nnz=0)
        for i, part in enumerate(parts):
            a = ad.read_h5ad(dest / part)
            for lineage, handle in handles.items():
                keep = a.obs.lineage.eq(lineage).to_numpy()
                if not keep.any():
                    continue
                x = sparse.csr_matrix(a.X[keep])
                x.sum_duplicates(); x.sort_indices()
                group, state = handle['X'], offsets[lineage]
                for field, values in [('data', x.data), ('indices', x.indices),
                                      ('indptr', x.indptr[1:] + state['nnz'])]:
                    array = group[field]
                    previous = len(array)
                    array.resize((previous + len(values),))
                    array[previous:] = values
                state['rows'] += x.shape[0]
                state['nnz'] += x.nnz
            if i % 20 == 0:
                print(f'Export lineage objects {dest.name}: {i+1}/{len(parts)} parts', flush=True)
        for lineage, handle in handles.items():
            if offsets[lineage]['rows'] != handle['X'].attrs['shape'][0]:
                raise ValueError('Lineage export row-count mismatch: ' + lineage)
            handle.close()
            (folder / (lineage + '.partial.h5ad')).replace(folder / (lineage + '.h5ad'))
            objects.append('objects/' + lineage + '.h5ad')
    finally:
        for handle in handles.values():
            handle.close()
    return objects
