import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

import mlflow
import mlflow.sklearn

DATA_PATH = os.path.join("data", "winequality-red.csv")
EXPERIMENT_NAME = "wine-quality"
REGISTERED_MODEL_NAME = "WineQualityClassifier"

def main():
    # Load data
    df = pd.read_csv(DATA_PATH, sep=";")

    df = pd.read_csv(DATA_PATH, sep=";")
    df.columns = df.columns.str.replace(" ", "_")

    # Basic analysis (EDA)
    print("Dataset shape:", df.shape)
    print("Missing values:", df.isna().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Quality distribution:\n", df["quality"].value_counts().sort_index())

    # Binary target: <=5 -> 0, >5 -> 1
    df["target"] = (df["quality"] > 5).astype(int)

    X = df.drop(columns=["quality", "target"])
    y = df["target"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Model pipeline
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000))
        ]
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run():
        # Log dataset info
        mlflow.log_param("rows", df.shape[0])
        mlflow.log_param("features", X.shape[1])
        mlflow.log_param("missing_values", int(df.isna().sum().sum()))
        mlflow.log_param("duplicates", int(df.duplicated().sum()))

        class_counts = y.value_counts().to_dict()
        mlflow.log_param("class_0_count", int(class_counts.get(0, 0)))
        mlflow.log_param("class_1_count", int(class_counts.get(1, 0)))

        # Log model params
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("max_iter", 2000)

        # Train model
        pipeline.fit(X_train, y_train)

        # Evaluate model
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1", f1)

        # Log and register model
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME
        )

        print(f"Accuracy: {acc:.4f}")
        print(f"F1-score: {f1:.4f}")

if __name__ == "__main__":
    main()
