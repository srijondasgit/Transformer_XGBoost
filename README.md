# Attention + XGBoost document recommendation pilot

This repository contains a reproducible **synthetic pilot**, not a benchmark on real readers or real PDFs. It models five-page documents as five page-level feature vectors and treats a simulated binary relevance response as human feedback. Earlier feedback for a user-document pair becomes an affinity feature for later interactions.

## Run

```powershell
python -m pip install -r requirements.txt
python experiment.py
```

The experiment runs ten reproducible seeds (23–32), each with a chronological 70/15/15 train/validation/test split. Within each seed, attention is trained only on the training window, and the two XGBoost classifiers and regressors use the same split and parameters. Validation-based early stopping selects the boosting iteration. The experiment compares:

1. **XGBoost only** over per-page and feedback-context features.
2. **Attention + XGBoost** over those same features plus a learned page-attention representation.

Per-seed results are written to `results/runs/seed_<seed>/`. Aggregate repeated-seed comparisons are written to `results/`:

- `repeated_seed_comparison.json` and `.csv`: per-seed paired bootstrap differences on identical test rows, plus the mean difference and 95% t interval across seeds.
- Each seed folder contains `metrics.json`, `summary.txt`: test metrics, paired bootstrap 95% intervals, and timings.
- `attention_training_history.csv` and four XGBoost boosting-history CSVs: train/validation losses and elapsed time per epoch/round.
- `test_predictions.csv`: true/predicted affinity, residual, feedback label, and predicted probability.
- `loss_distribution.csv`: per-interaction binary log loss and squared affinity error.
- `attention_loss.png`, `xgboost_training_validation_losses.png`, `loss_distributions.png`, `affinity_predictions_and_residuals.png`, `roc_and_probability_distribution.png`: model losses, regression, residual, ROC, and probability-distribution plots.
- `shap_global_importance.csv`, `shap_qualitative_example.json`: TreeSHAP feature contributions from the hybrid classifier.

`R2` and `RMSE` are computed for the continuous simulated affinity target. ROC AUC, PR AUC, log loss, and mean predicted probability are computed for the binary feedback target. Paired bootstrap resampling preserves each test row's pairing across models; the across-seed t interval reflects variation across the ten generated datasets/model seeds. These still do not represent real users or clustering in a production interaction log. Timing is hardware- and software-dependent; report the machine and versions when comparing runs.

## Limits and next step

Synthetic labels are generated from the same feature family given to the models, so metrics measure recovery of this constructed process—not real-world recommendation quality. This experiment does not ingest PDF text, model page text embeddings, randomize recommendations, assess ranking quality or user utility, or measure feedback bias. Before product decisions, use consented interactions, a user/time-based holdout, ranking metrics such as NDCG@k and Recall@k, calibration checks, and a controlled online evaluation. See `article.md` for the scientific interpretation.
