"""Train and select a weighted PySpark GBT using transaction-time features."""
import argparse
import json
from itertools import product
from pathlib import Path

from math import isclose

from portable import FEATURES, TYPES, export_model, predict


def weights(negative, positive):
    if min(negative, positive) <= 0:
        raise ValueError("Both classes must occur in every time window")
    return [(negative + positive) / (2 * count) for count in (negative, positive)]


def prepare(frame):
    from pyspark.sql import functions as F

    fields = ["step", "amount", "oldbalanceOrg", "oldbalanceDest", "isFraud"]
    required = set(fields + ["type"])
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing PaySim columns: {sorted(missing)}")
    selected = frame.select("type", *(F.col(k).try_cast("double").alias(k) for k in fields))
    valid = F.col("type").isin(*TYPES) & F.col("isFraud").isin(0, 1)
    for field in fields:
        v = F.col(field)
        valid = valid & v.isNotNull() & ~F.isnan(v) & (F.abs(v) < float("inf"))
    valid = (valid & (F.col("step") >= 1) & (F.col("step") == F.floor("step"))
             & (F.col("amount") >= 0) & (F.col("oldbalanceOrg") >= 0)
             & (F.col("oldbalanceDest") >= 0))
    if selected.where(~F.coalesce(valid, F.lit(False))).limit(1).count():
        raise ValueError("Invalid transaction type, step, fraud label, amount or balance")
    for name in TYPES:
        selected = selected.withColumn(f"is_{name}", (F.col("type") == name).cast("double"))
    return selected.withColumn("over_balance", (F.col("amount") > F.col("oldbalanceOrg")).cast("double"))


def run(spark, csv_file, output, quick=False):
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import GBTClassifier
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.ml.feature import VectorAssembler
    from pyspark.sql import functions as F

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    raw = spark.read.option("header", True).option("mode", "FAILFAST").csv(str(csv_file))
    data = prepare(raw).cache()
    try:
        low, high, steps = data.agg(F.min("step"), F.max("step"), F.countDistinct("step")).first()
        if steps < 7:
            raise ValueError("Provide at least seven time steps")
        first, second = [low + (high - low + 1) * q for q in (0.70, 0.85)]
        step = F.col("step")
        frames = {"train": data.filter(step < first),
                  "validation": data.filter((step >= first) & (step < second)),
                  "test": data.filter(step >= second)}
        stats = {}
        for key, frame in frames.items():
            counts = {int(r.isFraud): r['count'] for r in frame.groupBy("isFraud").count().collect()}
            if set(counts) != {0, 1}:
                raise ValueError(f"Both fraud and normal rows needed in {key}")
            stats[key] = {"normal": counts[0], "fraud": counts[1]}
        normal, fraud = weights(stats["train"]["normal"], stats["train"]["fraud"])
        training = frames["train"].withColumn(
            "weight", F.when(F.col("isFraud") == 1, fraud).otherwise(normal))
        assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
        metric = BinaryClassificationEvaluator(labelCol="isFraud", metricName="areaUnderPR")
        grid = [(2, 2)] if quick else product([10, 20, 30], [4, 5, 6])
        best, selected, records = None, None, []
        for count, depth in grid:
            tree = GBTClassifier(labelCol="isFraud", weightCol="weight",
                                 maxIter=count, maxDepth=depth, seed=42)
            pipeline = Pipeline(stages=[assembler, tree]).fit(training)
            score = metric.evaluate(pipeline.transform(frames["validation"]))
            candidate = dict(iterations=count, depth=depth, validation_aupr=score)
            records.append(candidate)
            if selected is None or score > selected["validation_aupr"]:
                selected, best = candidate, pipeline
        predictions = best.transform(frames["test"])
        test_aupr = metric.evaluate(predictions)
        model_json = json.dumps(export_model(best.stages[-1]), indent=2, allow_nan=False)
        portable = json.loads(model_json)
        check_rows = predictions.select("type", "amount", "oldbalanceOrg", "oldbalanceDest",
                                        "rawPrediction", "probability", "prediction").take(32)
        for row in check_rows:
            got = predict(portable, row.type, row.amount, row.oldbalanceOrg, row.oldbalanceDest)
            if (not isclose(got["margin"], row.rawPrediction[1], abs_tol=1e-10)
                    or not isclose(got["score"], row.probability[1], abs_tol=1e-10)
                    or got["prediction"] != row.prediction):
                raise RuntimeError("Portable model disagrees with Spark on the held-out sample")
        summary = dict(windows=stats, time_boundaries=[first, second],
                       candidates=records, selected=selected, test_aupr=test_aupr,
                       portable_checks=len(check_rows))
        output.mkdir(parents=True, exist_ok=False)
        (output / "model.json").write_text(model_json + "\n", encoding="utf-8")
        (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        return summary
    finally:
        data.unpersist()


if __name__ == "__main__":
    from pyspark.sql import SparkSession

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--output", default="runs/paysim")
    parser.add_argument("--quick", action="store_true", help="Two trees at depth two")
    args = parser.parse_args()
    session = SparkSession.builder.appName("PaySimFraud").getOrCreate()
    try:
        print(json.dumps(run(session, args.csv, args.output, args.quick), indent=2))
    finally:
        session.stop()
