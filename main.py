"""Train and use a PubMedQA decision classifier.

The local CSV is used by default, so this script can run without network access.
Use ``--download`` to refresh the dataset from Hugging Face.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


LABELS = ("yes", "no", "maybe")
DEFAULT_DATA = Path(__file__).with_name("medical_dataset.csv")
DEFAULT_MODEL = Path(__file__).with_name("models") / "medical_qa_pipeline.joblib"


def context_to_text(value: Any) -> str:
    """Convert PubMedQA context values into text for the vectorizer."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(str(item) for item in value)
    if isinstance(value, dict):
        return " ".join(str(item) for item in value.values())
    return str(value)


def load_data(path: Path, download: bool = False) -> pd.DataFrame:
    """Load and validate the question/decision dataset."""
    if path.exists() and not download:
        df = pd.read_csv(path)
    else:
        dataset = load_dataset("pubmed_qa", "pqa_labeled")
        dataset_df = pd.DataFrame(dataset["train"])
        columns = ["question", "final_decision"]
        if "context" in dataset_df.columns:
            columns.insert(1, "context")
        df = dataset_df[columns]
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"Dataset saved to {path}")

    required = {"question", "final_decision"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    has_context = "context" in df.columns
    columns = ["question", "context", "final_decision"] if has_context else ["question", "final_decision"]
    df = df[columns].dropna(subset=["question", "final_decision"]).copy()
    df["question"] = df["question"].astype(str).str.strip()
    df["final_decision"] = df["final_decision"].astype(str).str.strip().str.lower()
    if has_context:
        df["context"] = df["context"].map(context_to_text).str.strip()
        df["input_text"] = df["question"] + "\nContext: " + df["context"]
    else:
        print("Warning: context column is missing; training will use questions only.")
        df["input_text"] = df["question"]
    df = df[df["question"].ne("")]

    invalid = sorted(set(df["final_decision"]) - set(LABELS))
    if invalid:
        raise ValueError(f"Unexpected labels: {invalid}. Expected: {list(LABELS)}")
    if df.empty:
        raise ValueError("Dataset contains no usable rows")
    return df


def build_pipeline(random_state: int) -> Pipeline:
    """Create the TF-IDF + MLP pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=10000,
                    sublinear_tf=True,
                ),
            ),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    max_iter=300,
                    random_state=random_state,
                ),
            ),
        ]
    )


def train_and_evaluate(df: pd.DataFrame, model_path: Path, random_state: int) -> Pipeline:
    """Train the classifier, print metrics, and save the complete pipeline."""
    x_train, x_test, y_train, y_test = train_test_split(
        df["input_text"],
        df["final_decision"],
        test_size=0.2,
        random_state=random_state,
        stratify=df["final_decision"],
    )

    pipeline = build_pipeline(random_state)
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, labels=LABELS, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; yes, no, maybe):")
    print(confusion_matrix(y_test, predictions, labels=LABELS))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")
    return pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="CSV dataset path")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Saved model path")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Refresh the CSV from Hugging Face instead of using the local file",
    )
    parser.add_argument("--question", help="Classify one new medical question")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    df = load_data(args.data, download=args.download)
    pipeline = train_and_evaluate(df, args.model, args.random_state)

    if args.question:
        decision = pipeline.predict([args.question])[0]
        probabilities = pipeline.predict_proba([args.question])[0]
        print(f"Predicted decision: {decision} (confidence: {probabilities.max():.3f})")


if __name__ == "__main__":
    main()
