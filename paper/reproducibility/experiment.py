"""Reproducible synthetic pilot for an attention + XGBoost document recommender."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    auc,
    log_loss,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from scipy.stats import t as student_t

SEED = 23
REPEAT_SEEDS = tuple(range(23, 33))
N_INTERACTIONS = 12000
N_USERS = 100
N_DOCUMENTS = 120
N_TOPICS = 8
N_PAGES = 5
N_PAGE_FEATURES = 4
ATTENTION_EPOCHS = 35
BOOSTING_ROUNDS = 80
OUTPUT_DIR = Path("results")

PAGE_FEATURE_NAMES = (
    "semantic_match",
    "lexical_match",
    "page_salience",
    "novelty",
)
CONTEXT_FEATURE_NAMES = (
    "prior_pair_affinity",
    "prior_feedback_count",
    "document_freshness",
    "document_quality",
)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def make_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Create chronological interactions with feedback available only after each event."""
    rng = np.random.default_rng(SEED)
    user_profiles = rng.normal(size=(N_USERS, N_TOPICS))
    user_profiles /= np.linalg.norm(user_profiles, axis=1, keepdims=True)

    document_pages = rng.normal(size=(N_DOCUMENTS, N_PAGES, N_TOPICS))
    document_pages /= np.linalg.norm(document_pages, axis=2, keepdims=True)
    document_quality = rng.beta(5, 2, size=N_DOCUMENTS)
    document_freshness = rng.uniform(size=N_DOCUMENTS)

    user_ids = rng.integers(N_USERS, size=N_INTERACTIONS)
    doc_ids = rng.integers(N_DOCUMENTS, size=N_INTERACTIONS)
    page_features = np.empty((N_INTERACTIONS, N_PAGES, N_PAGE_FEATURES), dtype=np.float32)
    context = np.empty((N_INTERACTIONS, len(CONTEXT_FEATURE_NAMES)), dtype=np.float32)
    affinity = np.empty(N_INTERACTIONS, dtype=np.float32)
    feedback = np.empty(N_INTERACTIONS, dtype=np.int32)
    prior_sum = np.zeros((N_USERS, N_DOCUMENTS), dtype=np.float64)
    prior_count = np.zeros((N_USERS, N_DOCUMENTS), dtype=np.int32)

    page_salience = rng.dirichlet(np.ones(N_PAGES), size=N_INTERACTIONS)
    for row, (user_id, doc_id) in enumerate(zip(user_ids, doc_ids)):
        matches = document_pages[doc_id] @ user_profiles[user_id]
        semantic = np.clip(0.52 + 0.30 * matches + rng.normal(0, 0.055, N_PAGES), 0.02, 0.98)
        lexical = np.clip(semantic + rng.normal(0, 0.13, N_PAGES), 0.02, 0.98)
        salience = page_salience[row]
        novelty = np.clip(rng.beta(3, 3, size=N_PAGES), 0.02, 0.98)
        page_features[row] = np.column_stack((semantic, lexical, salience, novelty))

        prior_n = int(prior_count[user_id, doc_id])
        prior_affinity = (
            float(prior_sum[user_id, doc_id] / prior_n) if prior_n else 0.5
        )
        context[row] = (
            prior_affinity,
            min(prior_n, 10) / 10.0,
            document_freshness[doc_id],
            document_quality[doc_id],
        )

        page_score = 0.57 * semantic + 0.26 * lexical + 0.17 * salience
        latent_score = float(np.sum(page_score * salience))
        p_relevant = float(
            sigmoid(
                np.asarray(
                    7.0
                    * (
                        latent_score
                        + 0.14 * (document_quality[doc_id] - 0.65)
                        + 0.10 * (document_freshness[doc_id] - 0.5)
                        + 0.10 * (prior_affinity - 0.5)
                        - 0.53
                    )
                )
            )
        )
        affinity[row] = np.clip(p_relevant + rng.normal(0, 0.035), 0.001, 0.999)
        feedback[row] = int(rng.random() < p_relevant)

        # The next interaction sees this human-like rating; the current one cannot.
        prior_sum[user_id, doc_id] += feedback[row]
        prior_count[user_id, doc_id] += 1

    feature_names = [
        f"page_{page + 1}_{name}"
        for page in range(N_PAGES)
        for name in PAGE_FEATURE_NAMES
    ] + list(CONTEXT_FEATURE_NAMES)
    base_features = np.column_stack((page_features.reshape(N_INTERACTIONS, -1), context))
    return page_features, context, affinity, feedback, feature_names, base_features


class RoundTimer(xgb.callback.TrainingCallback):
    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.last = self.started
        self.seconds: list[float] = []

    def after_iteration(self, model: xgb.Booster, epoch: int, evals_log: dict[str, Any]) -> bool:
        now = time.perf_counter()
        self.seconds.append(now - self.last)
        self.last = now
        return False


def fit_booster(
    train_x: np.ndarray,
    train_y: np.ndarray,
    valid_x: np.ndarray,
    valid_y: np.ndarray,
    feature_names: list[str],
    objective: str,
) -> tuple[xgb.Booster, dict[str, Any], list[float], int]:
    dtrain = xgb.DMatrix(train_x, label=train_y, feature_names=feature_names)
    dvalid = xgb.DMatrix(valid_x, label=valid_y, feature_names=feature_names)
    evals_result: dict[str, Any] = {}
    timer = RoundTimer()
    booster = xgb.train(
        {
            "objective": objective,
            "eval_metric": "logloss" if objective == "binary:logistic" else "rmse",
            "max_depth": 4,
            "eta": 0.06,
            "subsample": 0.85,
            "colsample_bytree": 0.9,
            "seed": SEED,
            "nthread": 4,
            "tree_method": "hist",
        },
        dtrain,
        num_boost_round=BOOSTING_ROUNDS,
        evals=[(dtrain, "train"), (dvalid, "validation")],
        evals_result=evals_result,
        callbacks=[timer, xgb.callback.EarlyStopping(rounds=12, save_best=True)],
        verbose_eval=False,
    )
    return booster, evals_result, timer.seconds, int(booster.best_iteration) + 1


def bootstrap_interval(
    truth: np.ndarray, prediction: np.ndarray, metric: str, seed: int = SEED
) -> list[float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(400):
        indices = rng.integers(0, len(truth), len(truth))
        y = truth[indices]
        p = prediction[indices]
        if metric == "rmse":
            values.append(math.sqrt(mean_squared_error(y, p)))
        elif metric == "r2":
            values.append(r2_score(y, p))
        elif metric == "logloss":
            values.append(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]))
        elif metric == "auc" and len(np.unique(y)) == 2:
            fpr, tpr, _ = roc_curve(y, p)
            values.append(auc(fpr, tpr))
    if not values:
        return [float("nan"), float("nan")]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def classification_metrics(truth: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    fpr, tpr, _ = roc_curve(truth, probability)
    precision, recall, _ = precision_recall_curve(truth, probability)
    roc_auc = float(auc(fpr, tpr))
    return {
        "log_loss": float(log_loss(truth, np.clip(probability, 1e-7, 1 - 1e-7))),
        "roc_auc": roc_auc,
        "pr_auc": float(auc(recall, precision)),
        "mean_predictability_probability": float(probability.mean()),
        "mean_observed_positive_rate": float(truth.mean()),
        "log_loss_95pct_bootstrap_ci": bootstrap_interval(truth, probability, "logloss"),
        "roc_auc_95pct_bootstrap_ci": bootstrap_interval(truth, probability, "auc"),
    }


def regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    rmse = math.sqrt(mean_squared_error(truth, prediction))
    r2 = float(r2_score(truth, prediction))
    return {
        "rmse": float(rmse),
        "r2": r2,
        "rmse_95pct_bootstrap_ci": bootstrap_interval(truth, prediction, "rmse"),
        "r2_95pct_bootstrap_ci": bootstrap_interval(truth, prediction, "r2"),
    }


def paired_bootstrap_delta(
    truth: np.ndarray,
    baseline_prediction: np.ndarray,
    hybrid_prediction: np.ndarray,
    metric: str,
    seed: int,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Bootstrap hybrid-minus-baseline metric differences on identical test rows."""
    rng = np.random.default_rng(seed)

    def calculate(y: np.ndarray, baseline: np.ndarray, hybrid: np.ndarray) -> float:
        if metric == "r2":
            return float(r2_score(y, hybrid) - r2_score(y, baseline))
        if metric == "rmse":
            return float(
                math.sqrt(mean_squared_error(y, hybrid))
                - math.sqrt(mean_squared_error(y, baseline))
            )
        if metric == "roc_auc":
            return float(
                roc_auc_score(y, hybrid) - roc_auc_score(y, baseline)
            )
        if metric == "log_loss":
            return float(
                log_loss(y, np.clip(hybrid, 1e-7, 1 - 1e-7), labels=[0, 1])
                - log_loss(y, np.clip(baseline, 1e-7, 1 - 1e-7), labels=[0, 1])
            )
        raise ValueError(f"Unsupported paired metric: {metric}")

    point_delta = calculate(truth, baseline_prediction, hybrid_prediction)
    samples = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(truth), len(truth))
        sampled_truth = truth[indices]
        if metric == "roc_auc" and len(np.unique(sampled_truth)) < 2:
            continue
        samples.append(
            calculate(
                sampled_truth,
                baseline_prediction[indices],
                hybrid_prediction[indices],
            )
        )
    interval = np.percentile(samples, [2.5, 97.5])
    return {
        "hybrid_minus_xgboost": point_delta,
        "paired_bootstrap_95pct_ci": [float(interval[0]), float(interval[1])],
        "bootstrap_resamples": len(samples),
        "favors_hybrid": point_delta > 0 if metric in ("r2", "roc_auc") else point_delta < 0,
    }


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(
    test_affinity: np.ndarray,
    test_feedback: np.ndarray,
    outputs: dict[str, dict[str, Any]],
    attention_history: list[dict[str, float]],
    histories: dict[str, dict[str, Any]],
) -> None:
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot([row["epoch"] for row in attention_history], [row["train_loss"] for row in attention_history], label="Train")
    axis.plot([row["epoch"] for row in attention_history], [row["validation_loss"] for row in attention_history], label="Validation")
    axis.set(title="Attention layer binary cross-entropy", xlabel="Epoch", ylabel="Log loss")
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "attention_loss.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for model_name, history in histories.items():
        for task_name, axis in (("classification", axes[0]), ("regression", axes[1])):
            curves = history[task_name]
            metric = next(iter(curves["train"].values()))
            validation_metric = next(iter(curves["validation"].values()))
            rounds = range(1, len(metric) + 1)
            axis.plot(rounds, metric, label=f"{model_name} train")
            axis.plot(rounds, validation_metric, "--", label=f"{model_name} validation")
    axes[0].set(title="XGBoost binary log loss", xlabel="Boosting round", ylabel="Log loss")
    axes[1].set(title="XGBoost affinity RMSE", xlabel="Boosting round", ylabel="RMSE")
    axes[0].legend(fontsize="small")
    axes[1].legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "xgboost_training_validation_losses.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, result in outputs.items():
        axes[0].scatter(test_affinity, result["regression_prediction"], s=8, alpha=0.25, label=name)
        residuals = test_affinity - result["regression_prediction"]
        axes[1].hist(residuals, bins=35, alpha=0.5, label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="black", linewidth=1)
    axes[0].set(title="True vs predicted affinity", xlabel="Synthetic target affinity", ylabel="Predicted affinity")
    axes[0].legend()
    axes[1].set(title="Affinity residual distribution", xlabel="True - predicted", ylabel="Count")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "affinity_predictions_and_residuals.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, result in outputs.items():
        fpr, tpr, _ = roc_curve(test_feedback, result["classification_probability"])
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        axes[1].hist(result["classification_probability"], bins=25, alpha=0.5, label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="black", linewidth=1)
    axes[0].set(title="ROC: simulated human feedback", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend()
    axes[1].set(title="Predicted relevance probability", xlabel="Probability", ylabel="Count")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_and_probability_distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, result in outputs.items():
        probability = np.clip(result["classification_probability"], 1e-7, 1 - 1e-7)
        row_log_loss = -(
            test_feedback * np.log(probability)
            + (1 - test_feedback) * np.log(1 - probability)
        )
        squared_error = (test_affinity - result["regression_prediction"]) ** 2
        axes[0].hist(row_log_loss, bins=35, alpha=0.5, label=name)
        axes[1].hist(squared_error, bins=35, alpha=0.5, label=name)
    axes[0].set(title="Per-interaction binary log loss", xlabel="Log loss", ylabel="Count")
    axes[1].set(title="Per-interaction squared affinity error", xlabel="Squared error", ylabel="Count")
    axes[0].legend(fontsize="small")
    axes[1].legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "loss_distributions.png", dpi=150)
    plt.close(fig)


def run_experiment() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(exist_ok=True)
    tokens, context, affinity, feedback, base_names, base_features = make_dataset()

    # Chronological evaluation mirrors incremental feedback; no future events train earlier models.
    train_end = int(0.70 * N_INTERACTIONS)
    valid_end = int(0.85 * N_INTERACTIONS)
    train_slice = slice(0, train_end)
    valid_slice = slice(train_end, valid_end)
    test_slice = slice(valid_end, N_INTERACTIONS)
    train_tokens, valid_tokens = tokens[train_slice], tokens[valid_slice]
    train_context, valid_context = context[train_slice], context[valid_slice]
    train_y, valid_y = feedback[train_slice], feedback[valid_slice]

    # Fit attention on training interactions, then freeze it for validation and test.
    attention_train, attention_valid, attention_test, attention_history = train_attention(
        train_tokens,
        train_context,
        train_y,
        valid_tokens,
        valid_context,
        valid_y,
        tokens[test_slice],
        context[test_slice],
    )

    xgb_train = base_features[train_slice]
    xgb_valid = base_features[valid_slice]
    xgb_test = base_features[test_slice]
    hybrid_train = np.column_stack((xgb_train, attention_train[:, :N_PAGE_FEATURES]))
    hybrid_valid = np.column_stack((xgb_valid, attention_valid[:, :N_PAGE_FEATURES]))
    hybrid_test = np.column_stack((xgb_test, attention_test[:, :N_PAGE_FEATURES]))
    hybrid_names = base_names + [f"attention_pooled_{name}" for name in PAGE_FEATURE_NAMES]

    test_feedback = feedback[test_slice]
    test_affinity = affinity[test_slice]
    outputs: dict[str, dict[str, Any]] = {}
    histories: dict[str, dict[str, Any]] = {}
    total_started = time.perf_counter()
    for name, train_x, valid_x, test_x, feature_names in (
        ("xgboost_only", xgb_train, xgb_valid, xgb_test, base_names),
        ("attention_plus_xgboost", hybrid_train, hybrid_valid, hybrid_test, hybrid_names),
    ):
        clf, clf_history, clf_seconds, clf_best_round = fit_booster(
            train_x, train_y, valid_x, valid_y, feature_names, "binary:logistic"
        )
        reg, reg_history, reg_seconds, reg_best_round = fit_booster(
            train_x, affinity[train_slice], valid_x, affinity[valid_slice], feature_names, "reg:squarederror"
        )
        dtest = xgb.DMatrix(test_x, feature_names=feature_names)
        outputs[name] = {
            "classification_probability": clf.predict(dtest, iteration_range=(0, clf_best_round)),
            "regression_prediction": np.clip(reg.predict(dtest, iteration_range=(0, reg_best_round)), 0, 1),
        }
        histories[name] = {
            "classification": clf_history,
            "regression": reg_history,
            "classification_round_seconds": clf_seconds,
            "regression_round_seconds": reg_seconds,
            "classification_best_round": clf_best_round,
            "regression_best_round": reg_best_round,
            "classification_total_seconds": float(sum(clf_seconds)),
            "regression_total_seconds": float(sum(reg_seconds)),
        }
        if name == "attention_plus_xgboost":
            hybrid_classifier = clf
    total_training_seconds = time.perf_counter() - total_started

    metrics: dict[str, Any] = {
        "experiment": {
            "seed": SEED,
            "synthetic": True,
            "interactions": N_INTERACTIONS,
            "users": N_USERS,
            "documents": N_DOCUMENTS,
            "pages_per_document": N_PAGES,
            "split": {"train": train_end, "validation": valid_end - train_end, "test": N_INTERACTIONS - valid_end, "method": "chronological"},
            "attention_epochs": ATTENTION_EPOCHS,
            "xgboost_rounds": BOOSTING_ROUNDS,
            "xgboost_version": xgb.__version__,
        },
        "models": {},
        "attention_training": {
            "total_seconds": float(sum(row["seconds"] for row in attention_history)),
            "mean_seconds_per_epoch": float(np.mean([row["seconds"] for row in attention_history])),
            "epochs": ATTENTION_EPOCHS,
        },
        "xgboost_training": {},
        "total_xgboost_wall_seconds": float(total_training_seconds),
    }
    for name, result in outputs.items():
        metrics["models"][name] = {
            "binary_feedback": classification_metrics(test_feedback, result["classification_probability"]),
            "affinity_regression": regression_metrics(test_affinity, result["regression_prediction"]),
        }
        timing = histories[name]
        metrics["xgboost_training"][name] = {
            "classification_total_seconds": timing["classification_total_seconds"],
            "classification_mean_seconds_per_round": float(np.mean(timing["classification_round_seconds"])),
            "classification_selected_round": timing["classification_best_round"],
            "regression_total_seconds": timing["regression_total_seconds"],
            "regression_mean_seconds_per_round": float(np.mean(timing["regression_round_seconds"])),
            "regression_selected_round": timing["regression_best_round"],
        }
    baseline = outputs["xgboost_only"]
    hybrid = outputs["attention_plus_xgboost"]
    metrics["paired_test_differences"] = {
        "affinity_r2": paired_bootstrap_delta(
            test_affinity, baseline["regression_prediction"], hybrid["regression_prediction"],
            "r2", SEED + 1000,
        ),
        "affinity_rmse": paired_bootstrap_delta(
            test_affinity, baseline["regression_prediction"], hybrid["regression_prediction"],
            "rmse", SEED + 2000,
        ),
        "feedback_roc_auc": paired_bootstrap_delta(
            test_feedback, baseline["classification_probability"], hybrid["classification_probability"],
            "roc_auc", SEED + 3000,
        ),
        "feedback_log_loss": paired_bootstrap_delta(
            test_feedback, baseline["classification_probability"], hybrid["classification_probability"],
            "log_loss", SEED + 4000,
        ),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    attention_rows = [
        {**row, "attention_train_seconds_per_epoch": row["seconds"]}
        for row in attention_history
    ]
    save_csv(OUTPUT_DIR / "attention_training_history.csv", attention_rows)
    for model_name, history in histories.items():
        for task_name in ("classification", "regression"):
            result = history[task_name]
            train_metric = next(iter(result["train"].values()))
            valid_metric = next(iter(result["validation"].values()))
            save_csv(
                OUTPUT_DIR / f"{model_name}_{task_name}_boosting_history.csv",
                [
                    {
                        "round": i + 1,
                        "training_loss": float(train_metric[i]),
                        "validation_loss": float(valid_metric[i]),
                        "seconds": history[f"{task_name}_round_seconds"][i],
                    }
                    for i in range(len(train_metric))
                ],
            )

    test_predictions = []
    for name, result in outputs.items():
        for i, (truth, pred, label, prob) in enumerate(
            zip(test_affinity, result["regression_prediction"], test_feedback, result["classification_probability"])
        ):
            test_predictions.append(
                {"model": name, "test_row": i, "true_affinity": float(truth), "predicted_affinity": float(pred),
                 "affinity_residual": float(truth - pred), "human_feedback_label": int(label),
                 "predicted_relevance_probability": float(prob)}
            )
    save_csv(OUTPUT_DIR / "test_predictions.csv", test_predictions)
    loss_rows = []
    for name, result in outputs.items():
        probability = np.clip(result["classification_probability"], 1e-7, 1 - 1e-7)
        for i, (label, prob, target, prediction) in enumerate(
            zip(test_feedback, probability, test_affinity, result["regression_prediction"])
        ):
            loss_rows.append(
                {
                    "model": name,
                    "test_row": i,
                    "binary_log_loss": float(-(label * np.log(prob) + (1 - label) * np.log(1 - prob))),
                    "affinity_squared_error": float((target - prediction) ** 2),
                }
            )
    save_csv(OUTPUT_DIR / "loss_distribution.csv", loss_rows)

    # XGBoost's pred_contribs returns TreeSHAP contributions (including the expected-value column).
    test_matrix = xgb.DMatrix(hybrid_test, feature_names=hybrid_names)
    contributions = hybrid_classifier.predict(test_matrix, pred_contribs=True)
    shap_values = contributions[:, :-1]
    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_rows = sorted(
        [{"feature": feature, "mean_absolute_shap": float(value)} for feature, value in zip(hybrid_names, mean_abs)],
        key=lambda item: item["mean_absolute_shap"],
        reverse=True,
    )
    save_csv(OUTPUT_DIR / "shap_global_importance.csv", shap_rows)
    example_idx = int(np.argmin(np.abs(outputs["attention_plus_xgboost"]["classification_probability"] - 0.5)))
    example_values = shap_values[example_idx]
    top_indices = np.argsort(np.abs(example_values))[::-1][:8]
    example = {
        "test_row": example_idx,
        "predicted_probability": float(outputs["attention_plus_xgboost"]["classification_probability"][example_idx]),
        "base_value_log_odds": float(contributions[example_idx, -1]),
        "top_contributions": [
            {"feature": hybrid_names[idx], "value": float(example_values[idx]), "feature_value": float(hybrid_test[example_idx, idx])}
            for idx in top_indices
        ],
    }
    (OUTPUT_DIR / "shap_qualitative_example.json").write_text(json.dumps(example, indent=2), encoding="utf-8")

    make_plots(test_affinity, test_feedback, outputs, attention_history, histories)
    summary = [
        "Synthetic pilot results (not human or production evidence)",
        f"Test interactions: {len(test_feedback)}",
        f"Test positive rate: {test_feedback.mean():.3f}",
    ]
    for name, result in metrics["models"].items():
        summary.append(
            f"{name}: affinity R2={result['affinity_regression']['r2']:.3f}, "
            f"RMSE={result['affinity_regression']['rmse']:.3f}, "
            f"AUC={result['binary_feedback']['roc_auc']:.3f}, "
            f"log loss={result['binary_feedback']['log_loss']:.3f}, "
            f"mean predicted probability={result['binary_feedback']['mean_predictability_probability']:.3f}"
        )
    summary.append(
        f"Attention: {metrics['attention_training']['total_seconds']:.2f}s total, "
        f"{metrics['attention_training']['mean_seconds_per_epoch']:.4f}s/epoch"
    )
    (OUTPUT_DIR / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    return metrics


def main() -> None:
    global SEED, OUTPUT_DIR
    results_root = Path("results")
    repeated_results = []
    for seed in REPEAT_SEEDS:
        SEED = seed
        OUTPUT_DIR = results_root / "runs" / f"seed_{seed}"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        repeated_results.append(run_experiment())

    comparison_metrics = (
        "affinity_r2",
        "affinity_rmse",
        "feedback_roc_auc",
        "feedback_log_loss",
    )
    aggregate: dict[str, Any] = {
        "synthetic": True,
        "seed_count": len(REPEAT_SEEDS),
        "seeds": list(REPEAT_SEEDS),
        "test_interactions_per_seed": N_INTERACTIONS - int(0.85 * N_INTERACTIONS),
        "delta_convention": "attention_plus_xgboost minus xgboost_only; lower is better for RMSE and log loss",
        "metrics": {},
        "per_seed": [],
    }
    for run in repeated_results:
        row: dict[str, Any] = {"seed": run["experiment"]["seed"]}
        for metric in comparison_metrics:
            row[metric] = run["paired_test_differences"][metric]["hybrid_minus_xgboost"]
            row[f"{metric}_paired_bootstrap_95pct_ci"] = run["paired_test_differences"][metric]["paired_bootstrap_95pct_ci"]
        aggregate["per_seed"].append(row)

    csv_rows = []
    for metric in comparison_metrics:
        values = np.asarray(
            [run["paired_test_differences"][metric]["hybrid_minus_xgboost"] for run in repeated_results],
            dtype=float,
        )
        mean_delta = float(values.mean())
        standard_error = float(values.std(ddof=1) / math.sqrt(len(values)))
        critical_value = float(student_t.ppf(0.975, df=len(values) - 1))
        interval = [mean_delta - critical_value * standard_error, mean_delta + critical_value * standard_error]
        favors_hybrid = metric in ("affinity_r2", "feedback_roc_auc")
        wins = int(np.sum(values > 0 if favors_hybrid else values < 0))
        aggregate["metrics"][metric] = {
            "mean_xgboost_only": float(np.mean([
                run["models"]["xgboost_only"]["affinity_regression"]["r2" if metric == "affinity_r2" else "rmse"]
                if metric in ("affinity_r2", "affinity_rmse")
                else run["models"]["xgboost_only"]["binary_feedback"]["roc_auc" if metric == "feedback_roc_auc" else "log_loss"]
                for run in repeated_results
            ])),
            "mean_attention_plus_xgboost": float(np.mean([
                run["models"]["attention_plus_xgboost"]["affinity_regression"]["r2" if metric == "affinity_r2" else "rmse"]
                if metric in ("affinity_r2", "affinity_rmse")
                else run["models"]["attention_plus_xgboost"]["binary_feedback"]["roc_auc" if metric == "feedback_roc_auc" else "log_loss"]
                for run in repeated_results
            ])),
            "mean_paired_delta": mean_delta,
            "seed_level_t_95pct_ci": [float(interval[0]), float(interval[1])],
            "seeds_favoring_hybrid": wins,
            "seed_count": len(values),
        }
        csv_rows.append(
            {
                "metric": metric,
                "mean_xgboost_only": aggregate["metrics"][metric]["mean_xgboost_only"],
                "mean_attention_plus_xgboost": aggregate["metrics"][metric]["mean_attention_plus_xgboost"],
                "mean_paired_delta": mean_delta,
                "seed_level_t_95pct_ci_low": interval[0],
                "seed_level_t_95pct_ci_high": interval[1],
                "seeds_favoring_hybrid": wins,
                "seed_count": len(values),
            }
        )
    (results_root / "repeated_seed_comparison.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    save_csv(results_root / "repeated_seed_comparison.csv", csv_rows)
    print("\nRepeated-seed paired comparison")
    for metric, result in aggregate["metrics"].items():
        print(
            f"{metric}: mean delta={result['mean_paired_delta']:.5f}, "
            f"95% seed-level CI=({result['seed_level_t_95pct_ci'][0]:.5f}, "
            f"{result['seed_level_t_95pct_ci'][1]:.5f}), "
            f"hybrid-favoring seeds={result['seeds_favoring_hybrid']}/{len(REPEAT_SEEDS)}"
        )


def train_attention(
    train_tokens: np.ndarray,
    train_context: np.ndarray,
    train_y: np.ndarray,
    valid_tokens: np.ndarray,
    valid_context: np.ndarray,
    valid_y: np.ndarray,
    test_tokens: np.ndarray,
    test_context: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Fit page attention on training data and apply the frozen layer to held-out rows."""
    rng = np.random.default_rng(SEED + 1)
    query = rng.normal(0, 0.12, size=N_PAGE_FEATURES).astype(np.float64)
    weights = rng.normal(0, 0.12, size=N_PAGE_FEATURES + train_context.shape[1])
    bias = 0.0
    learning_rate = 0.16
    batch_size = 256
    history: list[dict[str, float]] = []

    def forward(tokens: np.ndarray, ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tokens = tokens.astype(np.float64)
        ctx = ctx.astype(np.float64)
        scores = np.einsum("npf,f->np", tokens, query)
        scores -= scores.max(axis=1, keepdims=True)
        attention = np.exp(scores)
        attention /= attention.sum(axis=1, keepdims=True)
        pooled = np.einsum("np,npf->nf", attention, tokens)
        combined = np.column_stack((pooled, ctx))
        return sigmoid(combined @ weights + bias), attention, combined

    def loss(tokens: np.ndarray, ctx: np.ndarray, labels: np.ndarray) -> float:
        probability, _, _ = forward(tokens, ctx)
        eps = 1e-7
        labels = labels.astype(np.float64)
        return float(-np.mean(labels * np.log(np.clip(probability, eps, 1)) + (1 - labels) * np.log(np.clip(1 - probability, eps, 1))))

    for epoch in range(ATTENTION_EPOCHS):
        started = time.perf_counter()
        order = rng.permutation(len(train_y))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            tokens = train_tokens[batch].astype(np.float64)
            ctx = train_context[batch].astype(np.float64)
            labels = train_y[batch].astype(np.float64)
            probabilities, attention, combined = forward(tokens, ctx)
            error = probabilities - labels
            grad_weights = combined.T @ error / len(batch)
            grad_bias = float(error.mean())
            grad_pooled = error[:, None] * weights[None, :N_PAGE_FEATURES]
            grad_scores = attention * np.sum(
                grad_pooled[:, None, :] * (tokens - combined[:, None, :N_PAGE_FEATURES]), axis=2
            )
            grad_query = np.einsum("np,npf->f", grad_scores, tokens) / len(batch)
            weights -= learning_rate * grad_weights
            bias -= learning_rate * grad_bias
            query -= learning_rate * grad_query
        history.append({
            "epoch": epoch + 1,
            "train_loss": loss(train_tokens, train_context, train_y),
            "validation_loss": loss(valid_tokens, valid_context, valid_y),
            "seconds": time.perf_counter() - started,
        })

    def features(tokens: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        probability, _, combined = forward(tokens, ctx)
        return np.column_stack((combined, probability))

    return (
        features(train_tokens, train_context),
        features(valid_tokens, valid_context),
        features(test_tokens, test_context),
        history,
    )


if __name__ == "__main__":
    main()
