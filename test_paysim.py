"""Run with python -m unittest -v. Set PAY_SIM_SPARK_TEST=1 for local Spark."""

import csv
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from build_demo import build
from portable import FEATURES, FORMAT, TYPES, predict, vector
from sample import generate
from subset import FIELDS, sample_archive
from train import prepare, run, weights


class PaySimTests(unittest.TestCase):
    def test_archive_sampling_is_reproducible_and_excludes_account_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source.zip'
            target = Path(tmp) / 'sample.csv'
            with ZipFile(source, 'w') as archive:
                header = ','.join((*FIELDS, 'nameDest')) + '\n'
                archive.writestr('data.csv', header + '1,TRANSFER,5,10,20,0,account\n' * 100)
            self.assertEqual(sample_archive(source, target, fraction=0.5), (100, 50))
            with self.assertRaises(FileExistsError):
                sample_archive(source, target)
            other = Path(tmp) / 'other.csv'
            sample_archive(source, other, fraction=0.5)
            self.assertEqual(target.read_bytes(), other.read_bytes())
            self.assertNotIn(b'account', target.read_bytes())
            self.assertNotIn(b'nameDest', target.read_bytes())

    def test_refuse_invalid_models(self):
        bad_split = {'index': -1, 'threshold': 1.0, 'left': 2.0, 'right': -1.0}
        for trees, weights in [([], []), ([1], []), ([math.nan], [1]), ([1], [math.inf]), ([bad_split], [1])]:
            model = {'format': FORMAT, 'features': FEATURES, 'weights': weights, 'trees': trees}
            with self.subTest(model=model), self.assertRaises(ValueError):
                predict(model, 'TRANSFER', 5, 10, 7)

    def test_weighted_classes_have_identical_total_weight(self):
        normal, fraud = weights(990, 10)
        self.assertAlmostEqual(990 * normal, 10 * fraud)
        self.assertAlmostEqual(990 * normal + 10 * fraud, 1000)
        for counts in [(0, 1), (1, 0), (1, -1)]:
            with self.assertRaises(ValueError):
                weights(*counts)

    def test_transaction_type_and_balance_boundary(self):
        for kind in TYPES:
            row = vector(kind, 100, 100, 25)
            self.assertEqual(len(row), len(FEATURES))
            self.assertEqual(sum(row[4:]), 1)
            self.assertEqual(row[FEATURES.index('is_' + kind)], 1)
            self.assertEqual(row[3], 0)
        self.assertEqual(vector('CASH_OUT', 101, 100, 25)[3], 1)
        self.assertTrue(set(FEATURES).isdisjoint(
            {'isFraud', 'isFlaggedFraud', 'newbalanceOrig', 'newbalanceDest', 'nameOrig', 'nameDest'}))

    def test_invalid_inputs(self):
        for amount in [-1, math.inf, math.nan]:
            with self.assertRaises(ValueError):
                vector('DEBIT', amount, 1, 1)
        with self.assertRaises(ValueError):
            vector('UNKNOWN', 5, 2, 1)

    def test_ensemble_threshold_and_score(self):
        split = {'index': 0, 'threshold': 20.0, 'left': -1.0, 'right': 1.0}
        model = {'format': FORMAT, 'features': FEATURES, 'weights': [1, 0.1], 'trees': [split, 2.0]}
        left = predict(model, 'DEBIT', 20, 10, 5)
        right = predict(model, 'DEBIT', 21, 10, 5)
        self.assertEqual(left['margin'], -0.8)
        self.assertEqual(left['prediction'], 0)
        self.assertEqual(right['prediction'], 1)
        self.assertAlmostEqual(right['score'], 1 / (1 + math.exp(-2.4)))
        with self.assertRaises(ValueError):
            predict(dict(model, features=FEATURES[::-1]), 'DEBIT', 1, 1, 1)

    def test_browser_export_is_self_contained(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = {'format': FORMAT, 'features': FEATURES, 'weights': [1, 0.1], 'trees': [1, -1]}
            windows = {k: {'normal': 10, 'fraud': 1} for k in ('train', 'validation', 'test')}
            metrics = {'selected': {'depth': 2}, 'windows': windows}
            (root / 'model.json').write_text(json.dumps(model), encoding='utf8')
            (root / 'metrics.json').write_text(json.dumps(metrics), encoding='utf8')
            target = root / 'demo.html'
            build(root, target)
            html = target.read_text(encoding='utf8')
            self.assertNotIn('/* PAYLOAD */ null', html)
            self.assertIn('"counts":[[10,1],[10,1],[10,1]]', html)
            self.assertNotIn('<script src=', html)
            with self.assertRaises(FileExistsError):
                build(root, target)
            metrics['selected']['depth'] = 4
            (root / 'metrics.json').write_text(json.dumps(metrics), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'quick'):
                build(root, root / 'another.html')

    def test_deterministic_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'sample.csv'
            generate(file)
            original = file.read_bytes()
            generate(file)
            self.assertEqual(file.read_bytes(), original)
            with file.open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 800)
            self.assertEqual(sum(int(r['isFraud']) for r in rows), 48)
            self.assertEqual(len({r['step'] for r in rows}), 40)


@unittest.skipUnless(os.getenv('PAY_SIM_SPARK_TEST') == '1', 'Opt-in Spark integration test')
class SparkIntegration(unittest.TestCase):
    def test_pipeline(self):
        from pyspark.sql import SparkSession, functions as F

        spark = SparkSession.builder.master('local[1]').appName('PaySimTest').getOrCreate()
        self.addCleanup(spark.stop)
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'sample.csv', Path(tmp) / 'run'
            generate(source)
            frame = spark.read.option('header', True).csv(source.as_uri())
            with self.assertRaisesRegex(ValueError, 'Missing PaySim'):
                prepare(frame.drop('isFraud'))
            with self.assertRaisesRegex(ValueError, 'Invalid transaction'):
                prepare(frame.withColumn('amount', F.lit('malformed')))
            summary = run(spark, source.as_uri(), output, quick=True)
            self.assertEqual(summary['time_boundaries'], [29, 35])
            sizes = [sum(group.values()) for group in summary['windows'].values()]
            self.assertEqual(sizes, [560, 120, 120])
            self.assertTrue(0 <= summary['test_aupr'] <= 1)
            self.assertEqual(summary['portable_checks'], 32)
            self.assertEqual(summary, json.loads((output / 'metrics.json').read_text(encoding='utf-8')))
            model = json.loads((output / 'model.json').read_text(encoding='utf-8'))
            self.assertEqual(len(model['trees']), 2)
            with self.assertRaises(FileExistsError):
                run(spark, source.as_uri(), output, quick=True)


if __name__ == '__main__':
    unittest.main()
