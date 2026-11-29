"""Vectorized implementation of the released GeneProcessor ranking contract."""
import json
import numpy as np
import pandas as pd
from scipy import sparse


class Tokenizer:
    def __init__(self, repo):
        self.stats = pd.read_csv(repo / 'resources/gene_statistics.csv', keep_default_na=False)
        self.config = json.loads((repo / 'resources/preprocessor_config.json').read_text())
        if self.config['ranking_backend'] not in ('scalar_quicksort', 'numpy_cpu_dispatch'):
            raise ValueError('Unsupported ranking backend')
        self.matches = None

    def tokenize(self, adata):
        if not adata.var_names.is_unique:
            raise ValueError('Duplicate input genes must be collapsed during preparation')
        lookup = {str(g): i for i, g in enumerate(adata.var_names)}
        matches = [(i, lookup.get(str(r.ensembl_id), lookup.get(str(r.gene))))
                   for i, r in self.stats.iterrows() if str(r.token) != '']
        matches = [(i, j) for i, j in matches if j is not None]
        if not matches:
            raise ValueError('No genes match the model statistics')
        stats = self.stats.iloc[[i for i, _ in matches]]
        self.matches = dict(input_genes=adata.n_vars, matched_features=len(matches),
                            reference_features=int((self.stats.token.astype(str) != '').sum()))
        x = sparse.csr_matrix(adata.X[:, [j for _, j in matches]])
        x.sum_duplicates(); x.sort_indices()
        means = stats.mean_log_normalized.to_numpy(dtype=np.float32).astype(np.float64)
        sds = np.maximum(stats.sd_log_normalized.to_numpy(dtype=np.float32), np.float32(1e-4)).astype(np.float64)
        tokens = stats.token.astype(int).to_numpy()
        masks = stats.auxiliary_gene_mask.astype(int).to_numpy()
        rows, excluded = [], []
        self.qc = []
        for i, cell in enumerate(adata.obs_names):
            start, end = x.indptr[i:i+2]
            ix, values = x.indices[start:end], x.data[start:end].astype(np.float32)
            ix, values = ix[values > 0], values[values > 0]
            if not len(ix):
                excluded.append(dict(cell_id=str(cell), reason='no_positive_mapped_expression'))
                self.qc.append(dict(cell_id=str(cell), n_positive_mapped_genes=0, n_tokens=0, n_truncated=0, n_clipped=0, excluded=True))
                continue
            raw_z = (values.astype(np.float64) - means[ix]) / sds[ix]
            z = np.clip(raw_z, -5., 5.)
            if self.config['ranking_backend'] == 'scalar_quicksort':
                keys = z.astype(np.dtype([('value', '<f8')]))
                order = np.argsort(keys, kind='quicksort', order='value')[::-1]
            else:
                order = np.argsort(z, kind='quicksort')[::-1]
            order = order[:self.config['max_length']]
            self.qc.append(dict(cell_id=str(cell), n_positive_mapped_genes=len(ix), n_tokens=len(order),
                                n_truncated=len(ix)-len(order), n_clipped=int((np.abs(raw_z)>5).sum()), excluded=False))
            rows.append(dict(cell_id=str(cell), input_ids=tokens[ix[order]].tolist(),
                             expression_values=z[order].tolist(), auxiliary_gene_mask=masks[ix[order]].tolist(),
                             length=len(order)))
        return rows, excluded
