# PaySim fraud detection with PySpark

Train a weighted gradient-boosted tree classifier on simulated mobile money transactions. The pipeline keeps later transactions separate for model selection and evaluation. It exports a small JSON ensemble that can score new transactions with standard Python.

## Current evaluation · December 31, 2026

The existing two-tree, depth-two ensemble was evaluated on **all 93,637 transactions in the original temporal test window**. At its existing 0.5 threshold it found 1,388 fraud-labeled transactions, missed none and raised **18,295 false alarms**: **7.05% precision**, 100% recall and **0.2477 average precision**. These results show the false-alarm burden of the model.

The model was trained on the existing 1% label-blind sample of 63,195 rows; this evaluation did not retrain or retune it. The larger test window includes the historical 924 test rows. **Full-data training and the nine-configuration validation search remain incomplete.**

[Evaluation details and limitations](reports/current-evaluation/EVALUATION.md) · [Aggregate metrics](reports/current-evaluation/evaluation.json)

## Run a local example

Use Python 3.12, Java 21 and PySpark 4.0.1. Set `JAVA_HOME` to the Java installation directory and run these commands from the project root in a virtual environment. Spark starts a local JVM and needs access to loopback sockets. On a laptop, set the two-thread configuration in [Tests](#tests) before starting Python.

~~~sh
python -m pip install -r requirements.txt
python sample.py
python train.py data/synthetic.csv --quick --output runs/smoke
python portable.py runs/smoke/model.json TRANSFER 640 563 251
~~~

The generator writes 800 deterministic transactions across 40 hourly steps, including 48 labeled examples of fraud. Quick mode trains two depth-two trees. The sample checks the pipeline and has no bearing on real-world model performance. Each training run requires a fresh output directory.

The scoring command accepts the model path, transaction type, amount, initial sender balance and initial recipient balance, in that order. It returns a raw margin, a class-1 score and a binary prediction. Class weighting changes the interpretation of scores. Treat them as rankings unless calibrated on representative data.

## Train on PaySim

Get the [PaySim dataset on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) and place its CSV under the ignored data directory. The source data and generated models stay outside version control.

~~~sh
python train.py data/PS_20174392719_1491204439457_log.csv --output runs/full
~~~

| Column | Use |
| --- | --- |
| step | Positive integer time index for chronological splitting |
| type | One of CASH_IN, CASH_OUT, DEBIT, PAYMENT and TRANSFER |
| amount | Transaction amount |
| oldbalanceOrg, oldbalanceDest | Balances before the transaction |
| isFraud | Binary target, 0 or 1 |

The input check requires finite, nonnegative amounts and balances. The model uses the three numerical inputs, a flag for any amount above the sender balance, and five indicators for the transaction type. It leaves out account identifiers, balances after the transaction and the existing fraud flag.

### Reproduce a small run on the Kaggle archive

For a lower-memory experiment, put the original ZIP archive in `data/`. The sampler streams its single CSV in source order and independently selects each row with probability 0.01 using seed 42. It keeps just the six columns above, never consults the label when sampling and refuses to replace an existing file.

~~~sh
python subset.py data/paysim1.zip data/baseline.csv
python train.py data/baseline.csv --quick --output runs/paysim-sample
python portable.py runs/paysim-sample/model.json TRANSFER 640 563 251
~~~

The reference archive yielded 63,195 of 6,362,620 rows, including 82 positive labels. The chronological holdout contains only nine positives. Use this run to check the pipeline and export format. The expanded temporal evaluation above covers 93,637 transactions and documents the substantial false-alarm burden; full-data training remains incomplete.

### Historical sample-run reference results

| Window | Steps | Transactions | Positive labels | PR-AUC |
| --- | --- | ---: | ---: | ---: |
| Training | 1–509 | 60,259 | 65 | — |
| Validation | 510–618 | 2,012 | 8 | 0.0774 |
| Test | 619–726 | 924 | 9 | 0.1505 |

[Recorded metrics](reports/metrics.json) cover the two-tree run on the sampled archive. The exporter matched Spark on 32 held-out transactions. The standalone scorer produced finite scores for all 924 test transactions. The full nine-configuration search and full-data training on all 6.36 million transactions remain incomplete. The expanded inference evaluation linked above does not complete those training steps.

### Trace a prediction in the browser

Build a single HTML page from either quick-mode run. Use a new filename each time.

```sh
python build_demo.py runs/paysim-sample runs/paysim-sample/index.html
```

Open the resulting HTML file in a browser. Change the payment type or balances to inspect each decision path, the weighted leaf values and the score. The page works offline. It embeds the trained trees and aggregate counts, so only share it if you intend to share that model. The checked-in `demo.html` is a template.

## Evaluation and export

1. Split the time span at 70% and 85%. All transactions from a given step stay together. Each window must contain both classes, and the input must include at least seven distinct steps.
2. Balance the total weight of each class using the training window alone. Fit candidate models with 10, 20 or 30 iterations and depths 4, 5 or 6.
3. Choose the candidate with the highest validation area under the precision–recall curve. Evaluate only the selected model on the final test window. The metrics.json file records window counts, cutoffs, validation scores and the held-out score.
4. Export tree thresholds, leaf values and weights to model.json. The exporter reads the numerical tree nodes from the Spark JVM and checks the serialized model against up to 32 held-out Spark predictions before saving. It compares raw margins, class-1 scores and labels. The scorer requires no Java, Spark or Hadoop installation.

The exporter targets classic PySpark 4.0.1 with continuous splits and uses its JVM tree interface. Rerun the integration test before upgrading Spark. The JSON file is intended for portable.py and uses a separate format from Spark ML persistence.

## Tests

Run the fast tests without Spark or external data.

~~~sh
python -m unittest -v test_paysim.PaySimTests
~~~

For a full smoke test including schema validation, training, holdout scoring, JSON export and overwrite protection, set PAY_SIM_SPARK_TEST to 1 in your shell. For example, in PowerShell run the following commands.

~~~powershell
$env:PAY_SIM_SPARK_TEST = '1'
python -m unittest -v
~~~

For a low-resource local run, set PYSPARK_SUBMIT_ARGS before starting Python. The configuration below requests two local threads and two shuffle partitions for training. The integration test uses one local thread.

~~~powershell
$env:PYSPARK_SUBMIT_ARGS = '--master local[2] --conf spark.ui.enabled=false --conf spark.sql.shuffle.partitions=2 --conf spark.driver.memory=1g pyspark-shell'
~~~

On Windows, Spark launch scripts can fail when the temporary directory contains spaces. If this happens, point `TEMP` and `TMP` at a writable directory with no spaces in its path for the current shell, then rerun the command.

This is an educational experiment on simulated data. A production decision system would require independent validation, calibrated thresholds and monitoring for changes in transaction patterns.
