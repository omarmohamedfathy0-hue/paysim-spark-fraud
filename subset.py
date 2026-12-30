"""Stream a reproducible label-blind sample from the original PaySim archive."""

import argparse
import csv
import io
from pathlib import Path
from random import Random
from zipfile import ZipFile

FIELDS = ('step', 'type', 'amount', 'oldbalanceOrg', 'oldbalanceDest', 'isFraud')


def sample_archive(archive, target, fraction=0.01, seed=42):
    if not 0 < fraction <= 1:
        raise ValueError('Choose a sample fraction in (0, 1]')
    target = Path(target)
    rng = Random(seed)
    count = selected = 0
    with ZipFile(archive) as source:
        members = [file for file in source.infolist() if file.filename.lower().endswith('.csv')]
        if len(members) != 1:
            raise ValueError('Expected exactly one CSV inside the PaySim archive')
        with source.open(members[0]) as binary, io.TextIOWrapper(binary, encoding='utf-8-sig', newline='') as stream:
            rows = csv.reader(stream)
            header = next(rows, [])
            if any(header.count(field) != 1 for field in FIELDS):
                raise ValueError('Every required PaySim column must occur exactly once')
            order = [header.index(field) for field in FIELDS]
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('x', encoding='utf-8', newline='') as output:
                writer = csv.writer(output)
                writer.writerow(FIELDS)
                for row in rows:
                    count += 1
                    if rng.random() < fraction:
                        writer.writerow([row[i] for i in order])
                        selected += 1
    return count, selected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--fraction', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    count, selected = sample_archive(args.archive, args.target, args.fraction, args.seed)
    print(f'Selected {selected:,} of {count:,} transactions')
