import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


@pytest.fixture(scope="module")
def sample_data():
    """Create a small dataset for reproducible testing."""
    return pd.DataFrame({
        "age": [20, 25, 30, 45, 50, 55, 35, 60],
        "hours-per-week": [20, 30, 35, 45, 50, 60, 40, 55],
        "workclass": [
            "Private", "Private", "Private", "Private",
            "Self-emp-inc", "Self-emp-inc",
            "Self-emp-inc", "Self-emp-inc",
        ],
        "salary": [
            "<=50K", "<=50K", "<=50K", ">50K",
            ">50K", ">50K", "<=50K", ">50K",
        ],
    })


@pytest.fixture(scope="module")
def processed_data(sample_data):
    """Fit preprocessing objects on the sample dataset."""
    return process_data(
        sample_data,
        categorical_features=["workclass"],
        label="salary",
        training=True,
    )


@pytest.fixture(scope="module")
def trained_model(processed_data):
    """Train a model once for use across multiple tests."""
    X, y, _, _ = processed_data
    return train_model(X, y)


def test_process_data(processed_data):
    """Verify encoded feature dimensions and binary labels."""
    X, y, encoder, lb = processed_data

    assert X.shape == (8, 4)
    assert y.shape == (8,)
    assert set(np.unique(y)) == {0, 1}
    assert encoder is not None
    assert lb is not None


def test_preprocessing_consistency(sample_data, processed_data):
    """Verify inference uses the same fitted preprocessing."""
    X_train, y_train, encoder, lb = processed_data

    X_test, y_test, _, _ = process_data(
        sample_data,
        categorical_features=["workclass"],
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )

    np.testing.assert_array_equal(X_train, X_test)
    np.testing.assert_array_equal(y_train, y_test)


def test_train_model(trained_model):
    """Verify the classifier is fitted successfully."""
    assert isinstance(trained_model, RandomForestClassifier)
    check_is_fitted(trained_model)
    assert trained_model.n_estimators == 100
    assert trained_model.random_state == 42


def test_inference(trained_model, processed_data):
    """Verify prediction dimensions and valid output labels."""
    X, y, _, _ = processed_data
    predictions = inference(trained_model, X)

    assert predictions.shape == y.shape
    assert set(np.unique(predictions)).issubset({0, 1})


def test_compute_model_metrics():
    """Verify metrics against known classification results."""
    y = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 1])

    precision, recall, f1 = compute_model_metrics(
        y, predictions
    )

    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(1.0)
    assert f1 == pytest.approx(0.8)


def test_save_and_load_model(
    trained_model, processed_data, tmp_path
):
    """Verify serialization preserves model predictions."""
    X, _, _, _ = processed_data
    path = tmp_path / "test_model.pkl"

    save_model(trained_model, path)
    assert path.exists()

    restored_model = load_model(path)

    np.testing.assert_array_equal(
        inference(trained_model, X),
        inference(restored_model, X),
    )


def test_categorical_slice(
    sample_data, processed_data, trained_model
):
    """Verify slice metrics match direct subset evaluation."""
    _, _, encoder, lb = processed_data

    metrics = performance_on_categorical_slice(
        sample_data,
        "workclass",
        "Private",
        ["workclass"],
        "salary",
        encoder,
        lb,
        trained_model,
    )

    subset = sample_data.loc[
        sample_data["workclass"] == "Private"
    ]

    X, y, _, _ = process_data(
        subset,
        categorical_features=["workclass"],
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )

    expected = compute_model_metrics(
        y, inference(trained_model, X)
    )

    assert metrics == pytest.approx(expected)


def test_empty_categorical_slice(
    sample_data, processed_data, trained_model
):
    """Verify empty categorical slices are rejected."""
    _, _, encoder, lb = processed_data

    with pytest.raises(ValueError, match="empty"):
        performance_on_categorical_slice(
            sample_data,
            "workclass",
            "Nonexistent",
            ["workclass"],
            "salary",
            encoder,
            lb,
            trained_model,
        )
