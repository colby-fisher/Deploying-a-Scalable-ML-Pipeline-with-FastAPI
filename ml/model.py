import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from ml.data import process_data


def train_model(X_train, y_train):
    """Train and return a random forest classifier."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """Calculate precision, recall, and F1-score."""
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    fbeta = fbeta_score(y, preds, beta=1, zero_division=0)

    return precision, recall, fbeta


def inference(model, X):
    """Generate predictions using a trained model."""
    return model.predict(X)


def save_model(model, path):
    """Serialize a trained model or encoder to disk."""
    with open(path, "wb") as file:
        pickle.dump(model, file)


def load_model(path):
    """Load a serialized model or encoder from disk."""
    with open(path, "rb") as file:
        return pickle.load(file)


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features,
    label, encoder, lb, model
):
    """Evaluate model performance on a categorical data slice."""
    subset = data.loc[data[column_name] == slice_value]

    if subset.empty:
        raise ValueError("The selected categorical slice is empty.")

    X_slice, y_slice, _, _ = process_data(
        subset,
        categorical_features=categorical_features,
        label=label,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    preds = inference(model, X_slice)

    return compute_model_metrics(y_slice, preds)
