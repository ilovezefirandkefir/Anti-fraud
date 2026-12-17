from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from get_features import normalize, numeric_features


def classifier():
    words = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)
    chars = TfidfVectorizer(preprocessor=normalize, analyzer="char_wb",
                            ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    stats = make_pipeline(FunctionTransformer(numeric_features), StandardScaler())
    features = FeatureUnion(
        [("words", words), ("chars", chars), ("stats", stats)],
        transformer_weights={"words": 1.0, "chars": 1.0, "stats": 0.25},
    )
    return make_pipeline(features, LogisticRegression(C=4, max_iter=2000,
                                                       class_weight="balanced", random_state=42))


def explain(fitted, texts):
    """Top positive contributions to the log-odds of fraud, after scaling."""
    import numpy as np
    from get_features import signals

    features, regression = fitted.steps[0][1], fitted.steps[1][1]
    words, chars, _ = features.transformer_list
    names = [*words[1].get_feature_names_out(),
             *("fragment:" + token for token in chars[1].get_feature_names_out()),
             "length", "vocabulary_ratio", "mean_word_length", *signals("").keys()]
    matrix = features.transform(texts)
    contributions = matrix.multiply(regression.coef_[0]).tocsr()
    for row in contributions:
        ordered = np.argsort(-row.data)
        yield " | ".join(
            f"{names[row.indices[i]]} (+{row.data[i]:.3f})"
            for i in ordered[:5] if row.data[i] > 0
        )
