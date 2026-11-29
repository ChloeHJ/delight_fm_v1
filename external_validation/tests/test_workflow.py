import importlib.util
import os
import json
from pathlib import Path
import sys
import tempfile
import unittest
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from delight_external.data import metadata, normalized, prepare
from delight_external.tokenize import Tokenizer
from delight_external.evaluate import sample_summary, donor_summary, compare_donors, evaluate_task
from delight_external.common import load_config, output, dump, signature, complete
from delight_external.pipeline import tokenize_task

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get('DELIGHT_MODEL_DIR', ROOT/'models'))


class WorkflowTests(unittest.TestCase):
    def test_metadata_and_missing_age(self):
        spec = load_config(ROOT/'config/external_datasets.json')['datasets']['calli']
        obs = pd.DataFrame(dict(Patient=['p1', 'p2'], sample_id=['s1','s2'],
            Disease=['Healthy','CD'], Site=['Terminal_Ileum','Rectum'],
            final_analysis=['a','b'], bucket=['Epithelium_ileum','Stroma'],
            Age=[17, -2147483648]), index=['c1','c2'])
        result = metadata(obs, spec)
        self.assertEqual(result.loc['c1','true_pcw'], 17*52+40)
        self.assertTrue(np.isnan(result.loc['c2','true_pcw']))
        self.assertEqual(result.lineage.tolist(), ['epithelium_ileum','stromal'])
        self.assertEqual(result.donor_id.tolist(), ['p1','p2'])

    def test_normalization_duplicate_genes(self):
        x, genes = normalized(sparse.csr_matrix([[1., 2., 1.], [0., 0., 0.]]), ['A', 'A', 'B'], 'counts', 10000.)
        np.testing.assert_allclose(np.expm1(x.toarray()[0]), [7500, 2500], rtol=1e-6)
        self.assertEqual(genes.tolist(), ['A', 'B'])
        self.assertEqual(x[1].nnz, 0)
        log = sparse.csr_matrix(np.log1p([[2., 3., 5.]]))
        y, _ = normalized(log, ['A', 'A', 'B'], 'log1p', 10000.)
        np.testing.assert_allclose(y.toarray(), np.log1p([[5., 5.]]), rtol=1e-6)
        with self.assertRaises(ValueError):
            normalized(log, ['A','B','C'], 'counts', 10000.)

    @unittest.skipUnless((MODELS/'epi-ileum-age/resources/gene_statistics.csv').exists(), 'Download model assets or set DELIGHT_MODEL_DIR')
    def test_exact_released_tokenizer(self):
        # Compare both positive/negative z scores, clipped ties, sparse storage and real symbol/ID mapping.
        for name in ['delight-fm', 'epi-ileum-age', 'epi-colon-age', 'immune-age', 'stromal-age']:
            repo = MODELS / name
            spec = importlib.util.spec_from_file_location('reference_release_utils', repo/'release_utils.py')
            ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
            fast = Tokenizer(repo)
            stats = fast.stats[fast.stats.token.astype(str).ne('')].iloc[:150]
            genes = [str(r.ensembl_id) if i % 2 else str(r.gene) for i, r in enumerate(stats.itertuples())]
            if len(set(genes)) != len(genes):
                genes = stats.ensembl_id.astype(str).tolist()
            rng = np.random.default_rng(42)
            x = rng.uniform(.1, 15, (4, len(genes))).astype(np.float32)
            x[rng.random(x.shape) < .4] = 0
            a = ad.AnnData(sparse.csr_matrix(x), var=pd.DataFrame(index=genes), obs=pd.DataFrame(index=['a','b','c','d']))
            got, excluded = fast.tokenize(a)
            expected = ref.GeneProcessor(repo).tokenize(a)
            self.assertFalse(excluded)
            self.assertEqual(got, expected, name)

    def test_sample_disease_units_and_equal_sample_donors(self):
        cells = pd.DataFrame(dict(dataset=['d']*4, task=['t']*4, model=['m']*4,
            donor_id=['p']*4, sample_id=['s1','s1','s2','s1'], disease=['Normal','Normal','Normal','Polyp'],
            health_group=['healthy']*4, location=['COLON']*4, pred_log2_pcw=[2.,2.,4.,5.],
            pred_pcw=[4.,4.,16.,32.], true_log2_pcw=[3.]*4, true_pcw=[8.]*4, true_age_years=[(8.-40)/52]*4))
        samples = sample_summary(cells)
        self.assertEqual(len(samples), 3)
        donors = donor_summary(samples, location=False)
        self.assertEqual(donors.loc[donors.disease.eq('Normal'), 'pred_log2_pcw'].iloc[0], 3.)
        comp, paired = compare_donors(donors, ['Normal'], bootstrap=20)
        self.assertEqual(comp.n_paired_donors.iloc[0], 1)
        self.assertEqual(paired.delta_log2_pcw.iloc[0], 2.)

    @unittest.skipUnless((MODELS/'epi-ileum-age/resources/gene_statistics.csv').exists(), 'Download model assets or set DELIGHT_MODEL_DIR')
    def test_tiny_prepare_tokenize_evaluate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stats = pd.read_csv(MODELS/'epi-ileum-age/resources/gene_statistics.csv', keep_default_na=False)
            genes = stats.loc[stats.token.astype(str).ne(''), 'gene'].iloc[:20].tolist()
            obs = pd.DataFrame(dict(patient=['p1','p1','p2','p2'], sample=['s1','s1','s2','s2'],
                diagnosis=['Healthy','Healthy','NEC','NEC'], cell_type=['epithelial']*4, tissue=['ILEUM']*4,
                pcw=[30.,30.,35.,35.]), index=['c1','c2','c3','c4'])
            a = ad.AnnData(sparse.csr_matrix(np.ones((4,20))), obs=obs, var=pd.DataFrame(index=genes))
            a.write_h5ad(root/'input.h5ad')
            cfg = dict(_base=str(root), output='results', models={'epi-ileum-age':str(MODELS/'epi-ileum-age')},
                datasets={'tiny':dict(path='input.h5ad', columns=dict(donor_id='patient',sample_id='sample',disease='diagnosis',cell_type='cell_type',location='tissue'),
                    expression=dict(source='X',kind='counts'), age=dict(column='pcw',unit='pcw'),
                    group_map={'Healthy':'healthy','NEC':'disease'}, control_labels=['Healthy'],
                    constants={'lineage':'epithelium'},export_lineage_objects=['epithelium'])},
                tasks={'tiny':dict(dataset='tiny', model='epi-ileum-age')})
            prepare(cfg, 'tiny', chunk_size=2)
            exported = ad.read_h5ad(output(cfg)/'prepared/tiny/objects/epithelium.h5ad')
            self.assertEqual(exported.n_obs, 4)
            np.testing.assert_allclose(exported.X.toarray(), np.log1p(np.full((4,20), 500.)), rtol=1e-6)
            routing = pd.read_csv(output(cfg)/'prepared/tiny/cell_routing.csv.gz')
            self.assertTrue(routing.has_prediction_task.all())
            tokenize_task(cfg, 'tiny')
            qc = pd.read_csv(output(cfg)/'tokens/tiny/tokenization_qc.csv.gz')
            self.assertEqual(len(qc), 4)
            self.assertFalse(qc.excluded.any())
            # Inject known outputs to exercise reporting without requiring a GPU or trained inference.
            dest = output(cfg)/'predictions/tiny'; dest.mkdir(parents=True)
            frame = metadata(obs,cfg['datasets']['tiny'])
            frame['pred_log2_pcw'] = frame.true_log2_pcw + .5
            frame['pred_pcw'] = np.exp2(frame.pred_log2_pcw)
            frame['pred_age_years'] = (frame.pred_pcw-40)/52
            frame['residual_log2_pcw'] = .5
            frame['dataset']='tiny'; frame['task']='tiny'; frame['model']='epi-ileum-age'
            frame.to_parquet(dest/'part.parquet')
            dump(dest/'manifest.json',dict(parts=['part.parquet']))
            complete(dest, signature('test'))
            evaluate_task(cfg,'tiny',bootstrap=20)
            report = json.loads((output(cfg)/'evaluation/tiny/report.json').read_text())
            self.assertEqual(report['n_cells'],4)
            self.assertEqual(report['n_biological_donors'],2)
            values=pd.read_csv(output(cfg)/'evaluation/tiny/metrics.csv')
            self.assertAlmostEqual(values.loc[(values.level=='cell') & (values.scale=='log2_pcw') & (values.disease=='ALL'),'mae'].iloc[0],.5)


if __name__ == '__main__':
    unittest.main()
