import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)

from src.predictor import Predictor


def main():
    test = pd.read_csv("data/prepared/test.csv")

    predictor = Predictor()

    start = time.time()
    probabilities = predictor.predict_proba(test["text"].tolist())

    latency = (time.time() - start) * 1000 / len(test)

    predictions = [
        predictor.labels[index]
        for index in probabilities.argmax(axis=1)
    ]

    metrics = {
        "accuracy": float(accuracy_score(test["label"], predictions)),
        "macro_f1": float(
            f1_score(test["label"], predictions, average="macro")
        ),
        "ms_per_ticket": float(latency),
        "n_test": len(test),
    }

    Path("metrics").mkdir(exist_ok=True)

    with open("metrics/eval.json", "w") as file:
        json.dump(metrics, file, indent=2)

    report = classification_report(
        test["label"],
        predictions,
        digits=3,
        zero_division=0,
    )

    Path("metrics/per_queue.txt").write_text(report)

    print("EVALUATION RESULTS")
    print(json.dumps(metrics, indent=2))
    print("\nPER-QUEUE PERFORMANCE")
    print(report)


if __name__ == "__main__":
    main()
