from scipy.sparse import csr_matrix, hstack
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from .get_features import extract_trigger_features, extract_text_stat_features


def prepare_train_test_features(dataset, text_col, label_col):
    train_df, test_df = train_test_split(dataset, test_size=0.2, random_state=42, stratify=dataset[label_col])

    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df = extract_text_stat_features(train_df, text_col=text_col)
    test_df = extract_text_stat_features(test_df, text_col=text_col)

    train_df = extract_trigger_features(train_df)
    test_df = extract_trigger_features(test_df)

    manual_features = [
        "text_len_words",
        "avg_word_len",
        "unique_word_count",
        "bank_count",
        "bank_ratio",
        "access_count",
        "access_ratio",
        "pressure_count",
        "pressure_ratio",
        "threat_count",
        "threat_ratio",
        "authority_count",
        "authority_ratio",
    ]

    X_train_manual = csr_matrix(train_df[manual_features].values)
    X_test_manual = csr_matrix(test_df[manual_features].values)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)

    X_train_tfidf = vectorizer.fit_transform(train_df[text_col])
    X_test_tfidf = vectorizer.transform(test_df[text_col])

    X_train = hstack([X_train_tfidf, X_train_manual]).tocsr()
    X_test = hstack([X_test_tfidf, X_test_manual]).tocsr()

    y_train = train_df[label_col].values
    y_test = test_df[label_col].values

    return X_train, X_test, y_train, y_test, train_df, test_df, vectorizer

def prepare_test_features(dataset, vectorizer, text_col="text"):
    manual_features = [
        "text_len_words",
        "avg_word_len",
        "unique_word_count",
        "bank_count",
        "bank_ratio",
        "access_count",
        "access_ratio",
        "pressure_count",
        "pressure_ratio",
        "threat_count",
        "threat_ratio",
        "authority_count",
        "authority_ratio",
    ]
    
    dataset = dataset.copy()

    dataset = extract_text_stat_features(dataset, text_col=text_col)

    dataset = extract_trigger_features(dataset)

    X_manual = csr_matrix(dataset[manual_features].values)

    X_tfidf = vectorizer.transform(dataset[text_col])

    X = hstack([X_tfidf, X_manual]).tocsr()

    return X, dataset

def train_logreg_model(X_train, y_train):
    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

def train_random_forest_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

