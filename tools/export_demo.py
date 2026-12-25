"""Copy the sample tables into the web demo and record what Python makes of them.

    python tools/export_demo.py

Writes docs/data/housing.csv and churn.csv (the same files as in data/), split.json with the
rows Python held out, and tests/web/expected.json, which the browser's models are compared with.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from gboost import GradientBoosting, accuracy, r2, read_csv, rmse, roc_auc

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "housing": ("housing", {"loss": "squared"}, None),
    "churn": ("churn", {"loss": "logloss"}, None),
    "churn-stopped": ("churn", {"loss": "logloss", "early_stopping_rounds": 20, "n_estimators": 2000}, None),
    "churn-overgrown": ("churn", {"loss": "logloss", "max_depth": 6, "min_samples_leaf": 2, "reg_lambda": 0.0}, "importance"),
    "housing-coarse": ("housing", {"loss": "squared", "max_bins": 8, "learning_rate": 0.3, "n_estimators": 40}, None),
}


def outline(node) -> list:
    """A tree as nested lists: feature, threshold, left, right, or a leaf's value and size."""
    if node.is_leaf:
        return [node.value, node.samples]
    return [node.feature, node.threshold, outline(node.left), outline(node.right)]


def main() -> None:
    target = ROOT / "docs" / "data"
    target.mkdir(parents=True, exist_ok=True)
    tables, splits, expected = {}, {}, {}
    for name in ("housing", "churn"):
        shutil.copyfile(ROOT / "data" / f"{name}.csv", target / f"{name}.csv")
        tables[name] = read_csv(ROOT / "data" / f"{name}.csv")
        order = np.random.default_rng(0).permutation(len(tables[name]))
        splits[name] = sorted(int(i) for i in order[int(len(order) * 0.7):])
    (target / "split.json").write_text(json.dumps(splits, separators=(",", ":")) + "\n", encoding="utf-8")

    for key, (name, extra, want) in RUNS.items():
        table, out = tables[name], np.array(splits[name])
        kept = np.setdiff1d(np.arange(len(table)), out)
        settings = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "min_samples_leaf": 20, "reg_lambda": 1.0, **extra}
        model = GradientBoosting(**settings).fit(table.x[kept], table.y[kept], eval_set=(table.x[out], table.y[out]))
        guess = model.predict(table.x[out])
        scores = [rmse(table.y[out], guess), r2(table.y[out], guess)] if extra["loss"] == "squared" else [accuracy(table.y[out], guess), roc_auc(table.y[out], guess)]
        expected[key] = {
            "settings": settings, "base": model.base_score, "trees": model.n_trees, "leaves": model.total_leaves, "best": model.history.best_round,
            "first": outline(model.trees[0].root), "fifth": outline(model.trees[4].root), "scores": scores,
            "train": model.history.train[::20], "held": model.history.validation[::20], "guesses": guess[::45].tolist(), "gain": model.gain_importance().tolist(),
        }
        if want:
            expected[key]["shuffled"] = model.permutation_importance(table.x[out], table.y[out], repeats=20).tolist()

    path = ROOT / "tests" / "web" / "expected.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(expected, indent=1) + "\n", encoding="utf-8")
    print(f"wrote 3 files to {target.relative_to(ROOT)} and {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
