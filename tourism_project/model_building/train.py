from pathlib import Path
import warnings

import joblib
import mlflow
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
from xgboost import XGBClassifier


warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment"
MODEL_PATH = DEPLOYMENT_DIR / "best_model.pkl"

TARGET_COLUMN = "ProdTaken"
RANDOM_STATE = 42
MLFLOW_EXPERIMENT_NAME = "Tourism_Package_Prediction"

TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test.csv"
MLFLOW_DB_PATH = PROJECT_ROOT / "data" / "mlflow.db"


# --------------------------------------------------
# 2. Load training and testing datasets
# --------------------------------------------------

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Testing data not found: {TEST_PATH}")

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

X_train = train_data.drop(columns=[TARGET_COLUMN])
y_train = train_data[TARGET_COLUMN]

X_test = test_data.drop(columns=[TARGET_COLUMN])
y_test = test_data[TARGET_COLUMN]

print("DATASETS LOADED SUCCESSFULLY")
print("-" * 50)
print("Training dataset shape:", train_data.shape)
print("Testing dataset shape:", test_data.shape)


# --------------------------------------------------
# 3. Define preprocessing
# --------------------------------------------------

categorical_features = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation"
]

numerical_features = [
    column for column in X_train.columns
    if column not in categorical_features
]

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)


# --------------------------------------------------
# 4. Define candidate models and parameter grids
# --------------------------------------------------

decision_tree = DecisionTreeClassifier(
    random_state=RANDOM_STATE
)

decision_tree_params = {
    "classifier__max_depth": [3, 5, 10, None],
    "classifier__min_samples_split": [2, 10],
    "classifier__min_samples_leaf": [1, 5]
}


bagging = BaggingClassifier(
    estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
    random_state=RANDOM_STATE,
    n_jobs=-1
)

bagging_params = {
    "classifier__n_estimators": [50, 100],
    "classifier__max_samples": [0.8, 1.0],
    "classifier__max_features": [0.8, 1.0]
}


random_forest = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=-1
)

random_forest_params = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_leaf": [1, 3]
}


adaboost = AdaBoostClassifier(
    random_state=RANDOM_STATE
)

adaboost_params = {
    "classifier__n_estimators": [50, 100],
    "classifier__learning_rate": [0.05, 0.1, 1.0]
}


gradient_boosting = GradientBoostingClassifier(
    random_state=RANDOM_STATE
)

gradient_boosting_params = {
    "classifier__n_estimators": [100, 200],
    "classifier__learning_rate": [0.05, 0.1],
    "classifier__max_depth": [2, 3]
}


xgboost_model = XGBClassifier(
    random_state=RANDOM_STATE,
    eval_metric="logloss",
    n_jobs=-1
)

xgboost_params = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [3, 5],
    "classifier__learning_rate": [0.05, 0.1],
    "classifier__subsample": [0.8, 1.0]
}


model_configurations = {
    "Decision Tree": (decision_tree, decision_tree_params),
    "Bagging": (bagging, bagging_params),
    "Random Forest": (random_forest, random_forest_params),
    "AdaBoost": (adaboost, adaboost_params),
    "Gradient Boosting": (gradient_boosting, gradient_boosting_params),
    "XGBoost": (xgboost_model, xgboost_params)
}


# --------------------------------------------------
# 5. Configure MLflow experiment tracking
# --------------------------------------------------

mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH}")
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

print("\nMLflow experiment configured.")
print("Experiment:", MLFLOW_EXPERIMENT_NAME)


# --------------------------------------------------
# 6. Model training and hyperparameter tuning
# --------------------------------------------------

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

experiment_results = []
best_estimators = {}

for model_name, (model, param_grid) in model_configurations.items():

    print(f"\nStarting experiment: {model_name}")
    print("-" * 55)

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    grid_search = GridSearchCV(
        estimator=model_pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv_strategy,
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )

    with mlflow.start_run(run_name=model_name):

        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_f1 = grid_search.best_score_

        mlflow.log_param("model_name", model_name)
        mlflow.log_params(best_params)
        mlflow.log_metric("best_cv_f1_score", best_f1)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("scoring_metric", "f1")

        best_estimators[model_name] = best_model

        experiment_results.append({
            "Model": model_name,
            "Best CV F1 Score": best_f1,
            "Best Parameters": best_params
        })

        print(f"Best F1-score: {best_f1:.4f}")
        print("Best parameters:", best_params)

# Validate completion of all six model experiments

if len(experiment_results) != 6:
    raise RuntimeError(
        f"Expected 6 model experiments, completed {len(experiment_results)}."
    )

print("\nAll six model experiments completed successfully.")

# --------------------------------------------------
# 7. Select the best-performing model
# --------------------------------------------------

experiment_results_df = pd.DataFrame(experiment_results)

experiment_results_df = experiment_results_df.sort_values(
    by="Best CV F1 Score",
    ascending=False
).reset_index(drop=True)

selected_model = experiment_results_df.iloc[0]["Model"]
best_model = best_estimators[selected_model]

best_cv_f1 = experiment_results_df.iloc[0]["Best CV F1 Score"]
best_params = experiment_results_df.iloc[0]["Best Parameters"]

print("\nMODEL EXPERIMENTATION RESULTS")
print("-" * 55)
print(experiment_results_df[["Model", "Best CV F1 Score"]])

print("\nSelected model:", selected_model)
print(f"Best cross-validation F1-score: {best_cv_f1:.4f}")


# --------------------------------------------------
# 8. Evaluate the selected model on test data
# --------------------------------------------------

y_test_pred = best_model.predict(X_test)
y_test_prob = best_model.predict_proba(X_test)[:, 1]

test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred, zero_division=0)
test_recall = recall_score(y_test, y_test_pred, zero_division=0)
test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
test_roc_auc = roc_auc_score(y_test, y_test_prob)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_test_pred,
    labels=[0, 1]
).ravel()

print("\nFINAL MODEL TEST EVALUATION")
print("-" * 50)
print(f"Selected model: {selected_model}")
print(f"Accuracy : {test_accuracy:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall   : {test_recall:.4f}")
print(f"F1-score : {test_f1:.4f}")
print(f"ROC-AUC  : {test_roc_auc:.4f}")

print("\nConfusion Matrix:")
print(f"True Negatives : {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives : {tp}")


# --------------------------------------------------
# 9. Log final model evaluation in MLflow
# --------------------------------------------------

with mlflow.start_run(
    run_name=f"{selected_model}_Final_Test_Evaluation"
):

    mlflow.log_param("selected_model", selected_model)
    mlflow.log_param("selection_metric", "f1")
    mlflow.log_param("evaluation_dataset", "Test")
    mlflow.log_params(best_params)

    mlflow.log_metric("best_cv_f1_score", best_cv_f1)
    mlflow.log_metric("test_accuracy", test_accuracy)
    mlflow.log_metric("test_precision", test_precision)
    mlflow.log_metric("test_recall", test_recall)
    mlflow.log_metric("test_f1_score", test_f1)
    mlflow.log_metric("test_roc_auc", test_roc_auc)

    mlflow.log_metric("true_negatives", int(tn))
    mlflow.log_metric("false_positives", int(fp))
    mlflow.log_metric("false_negatives", int(fn))
    mlflow.log_metric("true_positives", int(tp))

print("\nFinal model evaluation logged successfully in MLflow.")


# --------------------------------------------------
# 10. Save the selected model
# --------------------------------------------------

DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, MODEL_PATH)

print("\nMODEL SAVED SUCCESSFULLY")
print("-" * 50)
print("Selected model:", selected_model)
print("Model path:", MODEL_PATH)
print(f"Model size: {MODEL_PATH.stat().st_size / (1024 * 1024):.2f} MB")
