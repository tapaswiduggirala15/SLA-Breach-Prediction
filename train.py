import os
import json
import warnings
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from src.features import add_features, RAW_FEATURES, MODEL_FEATURES

SEED = 21
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("feature_store", exist_ok=True)

def split_version(frame):
    train, temp = train_test_split(
        frame, test_size=0.40, random_state=SEED,
        stratify=frame["sla_breach"]
    )
    val, test = train_test_split(
        temp, test_size=0.50, random_state=SEED,
        stratify=temp["sla_breach"]
    )
    return train.copy(), val.copy(), test.copy()

def make_pipeline(estimator):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, MODEL_FEATURES)
    ])
    return Pipeline([
        ("feature_engineering", FunctionTransformer(add_features, validate=False)),
        ("preprocessing", prep),
        ("model", estimator)
    ])

def metrics(y_true, pred):
    return {
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist()
    }

def main():
    v1 = pd.read_csv("data/V1.csv")
    v2 = pd.read_csv("data/V2.csv")

    # Reusable feature-store artifact (features only; target is not an input).
    feature_frames = []
    for version, frame in [("V1", v1), ("V2", v2)]:
        engineered = add_features(frame[RAW_FEATURES])
        engineered.insert(0, "record_id", frame["record_id"].values)
        engineered["dataset_version"] = version
        engineered["sla_breach"] = frame["sla_breach"].values
        feature_frames.append(engineered)
    pd.concat(feature_frames, ignore_index=True).to_csv(
        "feature_store/features.csv", index=False
    )

    splits = {}
    for version, frame in [("V1", v1), ("V2", v2)]:
        splits[version] = split_version(frame)

    train = pd.concat([splits["V1"][0], splits["V2"][0]], ignore_index=True)
    val = pd.concat([splits["V1"][1], splits["V2"][1]], ignore_index=True)

    X_train = train[RAW_FEATURES]
    y_train = train["sla_breach"]
    X_val = val[RAW_FEATURES]
    y_val = val["sla_breach"]

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }

    mlflow.set_experiment("SLA-Breach-Prediction")
    validation_rows = []
    fitted = {}

    for name, estimator in candidates.items():
        pipe = make_pipeline(clone(estimator))
        with mlflow.start_run(run_name=name):
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_val)
            result = metrics(y_val, pred)
            mlflow.log_param("algorithm", name)
            mlflow.log_param("training_data", "V1+V2")
            mlflow.log_param("random_state_split", SEED)
            mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, float)})
            mlflow.sklearn.log_model(
    pipe,
    artifact_path="model",
    skops_trusted_types=[
        "numpy.dtype",
        "src.features.add_features",
        "sklearn.tree._tree.Tree"
    ],
    pip_requirements=[]
)
        validation_rows.append({"model": name, **{k:v for k,v in result.items() if isinstance(v,float)}})

    # Tune Random Forest using training data only; validation is used to compare it.
    search = GridSearchCV(
        make_pipeline(RandomForestClassifier(random_state=42, class_weight="balanced")),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10, None]
        },
        scoring="f1_macro", cv=3, n_jobs=-1
    )
    with mlflow.start_run(run_name="Tuned Random Forest"):
        search.fit(X_train, y_train)
        tuned_pred = search.best_estimator_.predict(X_val)
        tuned_metrics = metrics(y_val, tuned_pred)
        mlflow.log_params(search.best_params_)
        mlflow.log_param("algorithm", "Tuned Random Forest")
        mlflow.log_metrics({k:v for k,v in tuned_metrics.items() if isinstance(v,float)})
        mlflow.sklearn.log_model(
            search.best_estimator_, artifact_path="model",
            registered_model_name="SLA-Breach-Best-Model"
        )

    validation_rows.append({
        "model": "Tuned Random Forest",
        **{k:v for k,v in tuned_metrics.items() if isinstance(v,float)}
    })
    validation = pd.DataFrame(validation_rows)
    validation.to_csv("reports/validation_comparison.csv", index=False)

    # Select using validation macro-F1 only.
    choices = {**fitted, "Tuned Random Forest": search.best_estimator_}
    best_name = validation.sort_values("macro_f1", ascending=False).iloc[0]["model"]
    best_model = choices[best_name]
    # Register the model that was actually selected using validation Macro F1.
    with mlflow.start_run(run_name="Selected Best Model"):
        mlflow.log_param("selected_model", best_name)
        mlflow.log_param("selection_metric", "validation_macro_f1")
        selected_score = float(validation.loc[
            validation["model"] == best_name, "macro_f1"
        ].iloc[0])
        mlflow.log_metric("validation_macro_f1", selected_score)
        joblib.dump(best_model, "models/final_model.pkl")
        joblib.dump(fitted["Logistic Regression"], "models/logistic_baseline.pkl")

    # Evaluate only after model selection on the locked test splits.
    test_rows = []
    all_actual, all_pred = [], []
    for version in ["V1", "V2"]:
        test = splits[version][2]
        X_test = test[RAW_FEATURES]
        y_tesmlflow.sklearn.log_modelt = test["sla_breach"]
        pred = best_model.predict(X_test)
        base_pred = fitted["Logistic Regression"].predict(X_test)
        result = metrics(y_test, pred)
        baseline = metrics(y_test, base_pred)
        test_rows.append({"version": version, "model": best_name, **result})
        test_rows.append({"version": version, "model": "Logistic Regression baseline", **baseline})
        all_actual.extend(y_test.tolist())
        all_pred.extend(pred.tolist())

    test_rows.append({
        "version": "POOLED", "model": best_name,
        **metrics(all_actual, all_pred)
    })
    pd.DataFrame(test_rows).to_json(
        "reports/test_metrics.json", orient="records", indent=2
    )

    with open("reports/selected_model.json", "w") as f:
        json.dump({
            "selected_model": best_name,
            "selection_metric": "validation_macro_f1",
            "validation_macro_f1": float(validation.loc[
                validation["model"] == best_name, "macro_f1"
            ].iloc[0])
        }, f, indent=2)

    print("Validation comparison:")
    print(validation.to_string(index=False))
    print("Selected:", best_name)
    print("Locked test results saved in reports/test_metrics.json")
    print("Final pipeline saved in models/final_model.pkl")

if __name__ == "__main__":
    main()
