"""Compares classifiers and saves the best one."""
import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import DATA, history
from features import FEATURES, HORIZON, LABELS, MINUTE, Clipper, add_features, add_labels

MODELS = {
    "baseline": DummyClassifier(strategy="most_frequent"),
    "decision_tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=200, class_weight="balanced", random_state=1),
    "random_forest": RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=100,
                                            class_weight="balanced", n_jobs=-1, random_state=1),
    "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "lightgbm": LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=15, min_child_samples=500,
                               class_weight="balanced", random_state=1, verbose=-1),
}


def build(name):
    return make_pipeline(Clipper(), StandardScaler(), MODELS[name])


def split_by_time(data):
    """70% train, 15% validation, 15% test, oldest first. The small gaps stop
    a label from one part peeking into the next part."""
    first, second = data["open_time"].quantile([0.70, 0.85])
    gap = HORIZON * MINUTE
    train = data[data.open_time < first - gap]
    valid = data[(data.open_time >= first) & (data.open_time < second - gap)]
    test = data[data.open_time >= second]
    return train, valid, test


def main():
    data = pd.concat(add_labels(add_features(df)) for df in history().values())
    data = data.dropna(subset=FEATURES + ["label"])
    train, valid, test = split_by_time(data)
    print(f"train {len(train):,}  validation {len(valid):,}  test {len(test):,}")

    rows, fitted = [], {}
    for name in MODELS:
        fitted[name] = build(name).fit(train[FEATURES].values, train["label"])
        row = {"model": name}
        for part, frame in (("validation", valid), ("test", test)):
            predicted = fitted[name].predict(frame[FEATURES].values)
            row[f"{part}_f1"] = round(f1_score(frame["label"], predicted, average="macro"), 3)
            row[f"{part}_accuracy"] = round(accuracy_score(frame["label"], predicted), 3)
        rows.append(row)
        print(row)

    results = pd.DataFrame(rows)
    results.to_csv(DATA / "results.csv", index=False)
    # The winner is chosen on validation. The test column only reports how it really does.
    best = results[results.model != "baseline"].sort_values("validation_f1").iloc[-1]["model"]
    matrix = pd.DataFrame(confusion_matrix(test["label"], fitted[best].predict(test[FEATURES].values), labels=LABELS),
                          index=[f"really {c}" for c in LABELS], columns=[f"said {c}" for c in LABELS])
    matrix.to_csv(DATA / "confusion_matrix.csv")

    forest = fitted["random_forest"][-1]
    importance = pd.Series(forest.feature_importances_, index=FEATURES).sort_values(ascending=False).round(3)
    importance.to_csv(DATA / "feature_importance.csv", header=["importance"])

    joblib.dump({"model": fitted[best], "name": best, "mean": train[FEATURES].mean(), "std": train[FEATURES].std(),
                 "importance": importance}, DATA / "model.joblib")
    print(f"\nBest model: {best}\n\n{matrix}\n\nMost useful features:\n{importance.head(6)}")


if __name__ == "__main__":
    main()
