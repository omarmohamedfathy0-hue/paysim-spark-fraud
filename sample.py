"""Make a tiny deterministic dataset for a wiring test. No real transactions."""
import csv
from pathlib import Path
from random import Random
from train import TYPES


def generate(path):
    rng = Random(42)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'type', 'amount', 'oldbalanceOrg', 'oldbalanceDest', 'isFraud'])
        for step in range(1, 41):
            for i in range(20):
                amount = round(rng.uniform(1, 1000), 2)
                label = int(i == 0 or (i == 1 and step % 5 == 0))
                kind = rng.choice(['TRANSFER', 'CASH_OUT'] if label else TYPES)
                writer.writerow([step, kind, amount, rng.randint(0, 1300), rng.randint(1, 700), label])


if __name__ == '__main__':
    generate('data/synthetic.csv')
