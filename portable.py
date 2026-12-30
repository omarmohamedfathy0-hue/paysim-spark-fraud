"""Export a numerical PySpark GBT and score one transaction without a JVM."""

import argparse
import json
import math
from pathlib import Path

TYPES = ('CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER')
FEATURES = ['amount', 'oldbalanceOrg', 'oldbalanceDest', 'over_balance',
            *[f'is_{name}' for name in TYPES]]
FORMAT = 'paysim-gbt-v1'


def export_node(node):
    """Walk the Spark 4.0.1 JVM tree without parsing rounded debug strings."""
    if node.getClass().getSimpleName() == 'LeafNode':
        return float(node.prediction())
    split = node.split()
    if split.getClass().getSimpleName() != 'ContinuousSplit':
        raise ValueError('The portable scorer requires continuous splits')
    return {'index': split.featureIndex(), 'threshold': split.threshold(),
            'left': export_node(node.leftChild()), 'right': export_node(node.rightChild())}


def export_model(classifier):
    trees = [export_node(t._java_obj.rootNode()) for t in classifier.trees]
    weights = [float(w) for w in classifier.treeWeights]
    if len(trees) != len(weights) or not trees:
        raise ValueError('Invalid tree ensemble')
    return {'format': FORMAT, 'features': FEATURES, 'weights': weights, 'trees': trees}


def vector(kind, amount, origin, destination):
    numeric = [float(x) for x in (amount, origin, destination)]
    if kind not in TYPES or any(not math.isfinite(x) or x < 0 for x in numeric):
        raise ValueError('Use a known type and nonnegative, finite amounts and balances')
    return numeric + [float(numeric[0] > numeric[1]), *[float(kind == k) for k in TYPES]]


def predict(model, kind, amount, origin, destination):
    if not isinstance(model, dict) or model.get('format') != FORMAT or model.get('features') != FEATURES:
        raise ValueError('Incompatible model format or feature order')
    trees, weights = model.get('trees'), model.get('weights')
    if not isinstance(trees, list) or not trees or not isinstance(weights, list) or len(trees) != len(weights):
        raise ValueError('Expected one weight per tree and at least one tree')
    values = vector(kind, amount, origin, destination)
    margin = 0.0
    for node, weight in zip(trees, weights, strict=True):
        while isinstance(node, dict):
            index = node.get('index')
            threshold = node.get('threshold')
            if (type(index) is not int or not 0 <= index < len(values)
                    or type(threshold) not in (int, float) or not math.isfinite(threshold)
                    or 'left' not in node or 'right' not in node):
                raise ValueError('Invalid tree split')
            node = node['left'] if values[index] <= threshold else node['right']
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in (node, weight)):
            raise ValueError('Expected finite numeric leaves and weights')
        margin += node * weight
    if not math.isfinite(margin):
        raise ValueError('Non-finite ensemble margin')
    # Spark GBTClassifier uses logistic loss with twice the raw margin.
    e = math.exp(-2 * abs(margin))
    probability = 1 / (1 + e) if margin >= 0 else e / (1 + e)
    return {'margin': margin, 'score': probability, 'prediction': int(margin > 0)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('kind', choices=TYPES)
    parser.add_argument('amount', type=float)
    parser.add_argument('oldbalanceOrg', type=float)
    parser.add_argument('oldbalanceDest', type=float)
    args = parser.parse_args()
    ensemble = json.loads(args.model.read_text(encoding='utf-8'))
    print(json.dumps(predict(ensemble, args.kind, args.amount, args.oldbalanceOrg, args.oldbalanceDest)))
