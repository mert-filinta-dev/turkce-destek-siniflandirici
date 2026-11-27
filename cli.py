"""Command line interface.

    python cli.py train                 # train on data/messages.csv, save model.json
    python cli.py evaluate              # stratified train/test split, accuracy + confusion matrix
    python cli.py predict "mesaj..."    # category, probabilities and urgency
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

from src import NaiveBayesClassifier, urgency

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "messages.csv"
MODEL = ROOT / "model.json"


def load_data(path: Path = DATA) -> tuple[list[str], list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["label"] for r in rows]


def stratified_split(texts, labels, test_ratio=0.2, seed=42):
    by_label = defaultdict(list)
    for t, l in zip(texts, labels):
        by_label[l].append(t)
    rng = random.Random(seed)
    train, test = [], []
    for label, items in sorted(by_label.items()):
        items = items[:]
        rng.shuffle(items)
        n_test = max(1, round(len(items) * test_ratio))
        test += [(t, label) for t in items[:n_test]]
        train += [(t, label) for t in items[n_test:]]
    return train, test


def cmd_train(_args) -> None:
    texts, labels = load_data()
    NaiveBayesClassifier().fit(texts, labels).save(MODEL)
    print(f"Trained on {len(texts)} messages, {len(set(labels))} categories -> {MODEL.name}")


def cmd_evaluate(args) -> None:
    texts, labels = load_data()
    train, test = stratified_split(texts, labels, args.test_ratio, args.seed)
    model = NaiveBayesClassifier().fit([t for t, _ in train], [l for _, l in train])
    classes = sorted(set(labels))
    confusion = {a: {p: 0 for p in classes} for a in classes}
    correct = 0
    for text, actual in test:
        pred = model.predict(text)
        confusion[actual][pred] += 1
        correct += pred == actual
    print(f"Train: {len(train)}  Test: {len(test)}  Accuracy: {correct / len(test):.1%}\n")
    width = max(len(c) for c in classes) + 2
    print("actual \\ predicted".ljust(width) + "".join(c[:8].rjust(10) for c in classes))
    for a in classes:
        print(a.ljust(width) + "".join(str(confusion[a][p]).rjust(10) for p in classes))


def cmd_predict(args) -> None:
    if not MODEL.exists():
        sys.exit("No model.json yet. Run: python cli.py train")
    model = NaiveBayesClassifier.load(MODEL)
    text = " ".join(args.text)
    probs = model.predict_proba(text)
    category = next(iter(probs))
    print(f"Category: {category}")
    print(f"Urgency:  {urgency(text, category)}")
    for label, p in list(probs.items())[:3]:
        print(f"  {label:<16} {p:.1%}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Turkish support message classifier")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train").set_defaults(func=cmd_train)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--test-ratio", type=float, default=0.2)
    ev.add_argument("--seed", type=int, default=42)
    ev.set_defaults(func=cmd_evaluate)
    pr = sub.add_parser("predict")
    pr.add_argument("text", nargs="+")
    pr.set_defaults(func=cmd_predict)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
