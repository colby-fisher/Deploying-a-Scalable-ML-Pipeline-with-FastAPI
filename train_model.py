from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


PROJECT_PATH = Path(__file__).resolve().parent

# DO NOT MODIFY
cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def main():
    # Load and clean the census dataset.
    data_path = PROJECT_PATH / "data" / "census.csv"
    data = pd.read_csv(data_path)

    original_count = len(data)
    data = data.drop_duplicates().reset_index(drop=True)

    print("=== DATA PREPARATION ===")
    print(f"Original records: {original_count:,}")
    print(f"Cleaned records: {len(data):,}")
    print(f"Duplicates removed: {original_count - len(data):,}")

    # Create a reproducible stratified train/test split.
    train, test = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["salary"],
    )

    print(f"Training records: {len(train):,}")
    print(f"Testing records: {len(test):,}")

    # Fit preprocessing objects on training data only.
    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=cat_features,
        label="salary",
        training=True,
    )

    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=cat_features,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )

    print(f"Training feature shape: {X_train.shape}")
    print(f"Testing feature shape: {X_test.shape}")

    # Train the classifier.
    print("\n=== MODEL TRAINING ===")
    model = train_model(X_train, y_train)
    print("Model training complete.")

    # Save the model and preprocessing artifacts.
    model_dir = PROJECT_PATH / "model"
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / "model.pkl"
    encoder_path = model_dir / "encoder.pkl"
    lb_path = model_dir / "lb.pkl"

    save_model(model, model_path)
    save_model(encoder, encoder_path)
    save_model(lb, lb_path)

    print("Model and preprocessing artifacts saved.")

    # Reload saved artifacts.
    model = load_model(model_path)
    encoder = load_model(encoder_path)
    lb = load_model(lb_path)

    # Evaluate the model on unseen test data.
    preds = inference(model, X_test)
    p, r, fb = compute_model_metrics(y_test, preds)

    print("\n=== TEST SET PERFORMANCE ===")
    print(f"Precision: {p:.4f}")
    print(f"Recall: {r:.4f}")
    print(f"F1-score: {fb:.4f}")

    # Evaluate every observed categorical slice.
    print("\n=== CATEGORICAL SLICE ANALYSIS ===")

    slice_path = PROJECT_PATH / "slice_output.txt"
    slice_count = 0

    with open(slice_path, "w") as file:
        for col in cat_features:
            for slicevalue in sorted(test[col].unique()):
                count = test[test[col] == slicevalue].shape[0]

                p, r, fb = performance_on_categorical_slice(
                    test,
                    col,
                    slicevalue,
                    cat_features,
                    "salary",
                    encoder,
                    lb,
                    model,
                )

                print(
                    f"{col}: {slicevalue}, Count: {count:,}",
                    file=file,
                )
                print(
                    f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {fb:.4f}",
                    file=file,
                )
                print(file=file)

                slice_count += 1

    print(f"Categorical slices evaluated: {slice_count}")
    print(f"Slice results saved to: {slice_path}")
    print("\nTraining pipeline completed successfully.")


if __name__ == "__main__":
    main()
