"""Pairwise comparison using the same out-of-fold predictions for each model."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             precision_recall_curve, auc)
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from ASR import build_dataset
from baseline.model import prepare_test_features, train_logreg_model
from get_features import normalize
from model import classifier


def original(train, valid):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)
    vectorizer.fit(train.text)
    matrix, _ = prepare_test_features(train, vectorizer)
    test, _ = prepare_test_features(valid, vectorizer)
    return train_logreg_model(matrix, train["class"]).predict_proba(test)[:, 1]


def metrics(y, scores):
    pred = scores >= 0.5
    precision, recall, _ = precision_recall_curve(y, scores)
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                roc_auc=roc_auc_score(y, scores), pr_auc=auc(recall, precision),
                ap=average_precision_score(y, scores))


def evaluate(data):
    y = data["class"].to_numpy()
    # This representation is used solely to keep similar calls in one fold.
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(4, 4),
                              preprocessor=normalize).fit_transform(data.text)
    count, groups = connected_components((vectors @ vectors.T) >= 0.85, directed=False)
    print(f"{len(data)} calls, {count} groups")
    rows = []
    for seed in (42, 43, 44):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        scores = {"original": np.zeros(len(y)), "updated": np.zeros(len(y))}
        for train_idx, valid_idx in folds.split(data, y, groups):
            train, valid = data.iloc[train_idx], data.iloc[valid_idx]
            scores["original"][valid_idx] = original(train, valid)
            fitted = classifier().fit(train.text, train["class"])
            scores["updated"][valid_idx] = fitted.predict_proba(valid.text)[:, 1]
        for name, values in scores.items():
            rows.append(dict(model=name, seed=seed, **metrics(y, values)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    with threadpool_limits(limits=1):
        results = evaluate(build_dataset(root / "Fraud", root / "Not_Fraud"))
    print(results.to_string(index=False))
    print(results.drop(columns="seed").groupby("model").mean())
    results.to_csv(root / "metrics.csv", index=False, float_format="%.8f")
