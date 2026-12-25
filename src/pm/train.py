"""Compare models, tune the alert threshold, evaluate once on a held-out test set."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from pm.features import MODEL_PATH, ROOT, add_features, load_data

SEED = 42


def candidates() -> dict:
    prep = lambda: FunctionTransformer(add_features)
    return {
        "logistic_regression": make_pipeline(
            prep(), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000)),
        "random_forest": make_pipeline(
            prep(), RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2, random_state=SEED)),
        "gradient_boosting": make_pipeline(
            prep(), HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=200, random_state=SEED)),
    }


def main() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models = candidates()
    scores = {name: float(cross_val_score(m, X_train, y_train, cv=cv,
                                          scoring="average_precision").mean())
              for name, m in models.items()}
    best = max(scores, key=scores.get)
    model = models[best]

    # Threshold comes from out-of-fold predictions, never from the test set.
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, oof)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    threshold = float(thresholds[f1.argmax()])

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = proba >= threshold
    metrics = {
        "best_model": best,
        "cv_pr_auc": scores,
        "threshold": threshold,
        "test": {
            "pr_auc": float(average_precision_score(y_test, proba)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "precision": float(precision_score(y_test, pred)),
            "recall": float(recall_score(y_test, pred)),
            "f1": float(f1_score(y_test, pred)),
        },
    }

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))

    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["OK", "Failure"])
    plt.savefig(reports / "confusion_matrix.png", bbox_inches="tight")
    PrecisionRecallDisplay.from_predictions(y_test, proba, name=best)
    plt.savefig(reports / "precision_recall.png", bbox_inches="tight")

    imp = permutation_importance(model, X_test, y_test, scoring="average_precision",
                                 n_repeats=10, random_state=SEED)
    order = imp.importances_mean.argsort()
    plt.figure()
    plt.barh(X.columns[order], imp.importances_mean[order])
    plt.xlabel("Drop in PR-AUC when shuffled")
    plt.title("Permutation feature importance")
    plt.savefig(reports / "feature_importance.png", bbox_inches="tight")
    plt.close("all")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, MODEL_PATH)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
