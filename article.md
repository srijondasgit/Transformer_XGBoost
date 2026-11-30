# A Small Attention Layer Before XGBoost for Five-Page Document Recommendation: A Synthetic Pilot

## Abstract

This pilot evaluates whether a compact page-level attention layer adds value before XGBoost for a document recommendation workflow in which human feedback updates user-document affinity. Ten fixed seeds each produced 12,000 chronological interactions over 100 users and 120 five-page documents, with 1,800 held-out interactions per seed. The task was framed as predicting both a continuous affinity score and a binary feedback response. A train-only attention module pools five page feature vectors; an XGBoost model combines that representation with the original features. Against XGBoost alone, the hybrid's mean affinity R2 was higher by 0.0426 (95% interval across seeds 0.0127 to 0.0726), while the ROC AUC difference was only +0.0019 (−0.0036 to +0.0073). This is a controlled synthetic experiment: neither document content nor feedback comes from people. It is not evidence of real recommendation performance.

## Introduction

Five-page documents are small enough that a tree model with a few engineered signals can be a sensible, inexpensive baseline. Candidate signals include page-level semantic similarity to a user's query/profile, lexical overlap, page salience, document freshness, and strictly prior feedback for that user-document pair. A page attention mechanism can learn a weighted summary over pages [2], while boosted trees can capture nonlinear interactions between the summary, page features, and feedback history [1]. The hypotheses here are that attention may improve held-out affinity and feedback prediction, and that both models will be inexpensive at this scale.

The motivation is a system in which searches and explicit human responses update affinity. This framing is distinct from merely ranking by document similarity: feedback must be logged with timestamps and only affect subsequent recommendations. The benchmark therefore uses a chronological split and computes pair-history features using prior interactions only.

## Methods

### Synthetic interaction generator

For each seed (23–32), the generator creates 100 random user topic profiles and 120 documents, each represented by five normalized page-topic vectors. Each of 12,000 interactions samples a user-document pair and generates four page signals: noisy semantic match, correlated lexical match, page salience, and novelty. Four context signals are supplied: prior pair affinity, prior feedback count, document freshness, and document quality. Relevance probability is a known logistic function of these features and the previous pair feedback. A binary response is sampled from that probability; the continuous affinity target is that probability with small Gaussian noise. The prior pair affinity updates only after each response, so each row uses past feedback, never its own or future feedback.

This construction intentionally makes the prediction problem learnable, but it does not simulate real search exposure, position bias, abstentions, multiple feedback types, or the semantic complexity of PDF text. The user/document population and synthetic feedback mechanism are assumed rather than estimated from observations.

### Models and split

For each of ten seeds (23–32), the chronological split is 70% training, 15% validation, and 15% final test. A learned softmax over five pages produces a weighted page-feature summary, trained with binary cross-entropy using minibatch gradient descent on training rows only. Binary logistic and squared-error affinity XGBoost models are fit for each configuration. The plain model receives page and context features; the hybrid receives those same features plus the attention summary. Both use at most 80 boosting rounds, depth 4, learning rate 0.06, histogram tree construction, and four threads. Validation-based early stopping uses a patience of 12 rounds; test predictions use each model's best validation iteration.

### Outcomes and timing

Affinity regression is assessed using R2 and RMSE. Binary feedback is assessed using log loss, ROC AUC, PR AUC, and mean predicted probability; the observed positive rate is a calibration reference. For each seed, a paired bootstrap resamples the same held-out rows for both models 1,000 times and estimates the hybrid-minus-baseline metric difference. We then calculate a two-sided 95% t interval for the mean of the ten seed-level differences (9 degrees of freedom). Positive differences favor the hybrid for R2/AUC; negative differences favor it for RMSE/log loss. This across-seed interval reflects variability under this simulator, not population-level uncertainty about real users. The per-row bootstrap also treats interactions as resampling units and does not account for user clustering. Loss curves report train/validation losses. Timings are machine-specific. TreeSHAP values explain model outputs, not causality [3].

## Results

Across the ten synthetic runs there were 18,000 held-out interactions total. The table reports mean test metrics across seeds and the paired mean difference; its interval is a t interval across the ten seed-level differences.

| Metric | XGBoost only (mean) | Attention + XGBoost (mean) | Paired mean difference (hybrid − XGBoost), 95% seed-level CI | Seeds favoring hybrid |
|---|---:|---:|---:|---:|
| Affinity R2 | 0.7540 | 0.7966 | +0.0426 (+0.0127, +0.0726) | 7/10 |
| Affinity RMSE | 0.0690 | 0.0625 | −0.0065 (−0.0111, −0.0019) | 7/10 |
| Feedback ROC AUC | 0.6280 | 0.6298 | +0.0019 (−0.0036, +0.0073) | 6/10 |
| Feedback log loss | 0.6620 | 0.6607 | −0.0014 (−0.0033, +0.0006) | 7/10 |

Under this simulator, the hybrid has a consistent average advantage for the continuous affinity target: the across-seed intervals for R2 and RMSE exclude zero, with 7 of 10 seeds favoring it. Classification is less conclusive: the intervals for both ROC AUC and log loss include zero, and only 6 or 7 seeds favor the hybrid. This supports a tentative regression benefit in the synthetic setup, but not a demonstrated improvement in predicting human relevance, much less recommendation quality.

For an illustrative seed (23), attention binary cross-entropy decreased from 0.6887 to 0.6779 on training and from 0.6842 to 0.6709 on validation; its best validation loss was 0.6694 at epoch 34. Plain XGBoost classification selected round 46 (validation log loss 0.6681); the hybrid selected round 56 (0.6670). Regression validation RMSE reached its minimum at round 80 for both. Per-seed and per-row paired bootstrap intervals are in each run's metrics JSON.

On the measured Windows/Python 3.12.10 environment with XGBoost 3.4.1, mean attention training took 0.00964 s per epoch across seeds. Mean measured XGBoost training-loop wall time was 1.204 s per seed. These hardware-specific timings exclude PDF parsing, embedding, retrieval, and feature preparation.

Aggregate results are available in [repeated-seed comparison JSON](results/repeated_seed_comparison.json) and [CSV](results/repeated_seed_comparison.csv). Seed 23 plots: [attention loss](results/runs/seed_23/attention_loss.png), [XGBoost train/validation losses](results/runs/seed_23/xgboost_training_validation_losses.png), [per-interaction loss distributions](results/runs/seed_23/loss_distributions.png), [true vs predicted affinity and residual distribution](results/runs/seed_23/affinity_predictions_and_residuals.png), and [ROC curves and probability distributions](results/runs/seed_23/roc_and_probability_distribution.png). Each seed folder contains histories, predictions, and other artifacts.

### SHAP qualitative example

For the near-uncertain test case in seed 23, hybrid predicted relevance probability was 0.5000 (TreeSHAP expected log-odds −0.1624). Largest local contributions were: attention-pooled semantic match 0.6277, contribution +0.2140 log-odds; attention-pooled lexical match 0.7399, +0.1445; document quality 0.6175, −0.1299; and attention-pooled page salience 0.1917, −0.0898. This single explanation is not evidence that these features caused a human preference. The full values are in `results/runs/seed_23/shap_qualitative_example.json`; global importance is in `results/runs/seed_23/shap_global_importance.csv`.

## Discussion

### Is this a good recommendation engine?

**Not established by this experiment.** It is a reasonable lightweight *candidate architecture* to test, but synthetic prediction metrics cannot show that readers will find its recommendations useful. The generator and models share the same engineered signals, the affinity target is constructed rather than elicited, and no document text is extracted. There is also no candidate ranking, so ROC AUC and affinity RMSE do not answer whether the best documents appear in the top positions. At five pages, attention may be unnecessary overhead if it does not outperform an engineered XGBoost baseline on real feedback.

For a real evaluation, collect consented query-document exposures, timestamps, explicit ratings or carefully defined actions, and enough context to identify selection/position bias. Split by time and, for new-user or new-document claims, add user- and document-disjoint tests. Establish simple baselines (BM25/TF-IDF or embeddings, then XGBoost reranking) and evaluate ranking with NDCG@k, Recall@k, and coverage alongside calibration and latency. Tune on validation only, report repeated temporal windows with uncertainty, and use an online controlled test for user utility. Treat low-volume or implicit feedback cautiously; not clicking is not necessarily a negative label. Keep a transparent update rule for how explicit feedback changes affinity, and provide controls to inspect or reset personalization. MIND is a public benchmark with news rather than long-form PDFs; its paper reports a million users and more than 160,000 English news articles and demonstrates the importance of content understanding and user-interest modeling [4]. It may help validate recommendation methodology, but a representative document corpus and feedback from the intended use case remain necessary.

### Practical trade-offs

The page-attention module is intentionally tiny and can pool page representations, while XGBoost remains the final nonlinear scorer. The output is interpretable enough for an initial experiment: TreeSHAP explains the XGBoost stage and the attention weights summarize the page pool. However, attention weights should not be presented as explanations by themselves, and SHAP values are associations under this model, not causal reasons. A deployed pipeline would also pay the cost of PDF parsing, text embedding, feature storage, and inference, none of which is represented by these model-only timings.

## Limitations

The generated interactions are not an external dataset; the ten seeds vary random draws and model initialization but retain the same assumed simulator and feature-target relationship. They do not represent ten independent real-world populations. The 100 users and 120 documents are sampled rather than drawn from a population. Synthetic feedback follows an assumed relevance mechanism, with Bernoulli sampling and small affinity noise. Train/validation/test rows are chronological but share users and documents, as expected for repeat-user recommendation; this does not establish cold-start performance. The seed-level intervals are exploratory and unadjusted across the four reported metrics; row-level bootstrap resampling does not account for user clustering. Results from one simulator and one model configuration cannot establish broad superiority. Timing varies by CPU, thread scheduling, Python, and XGBoost versions.

## Conclusion

The experiment is designed to provide reproducible metrics, loss curves, prediction diagnostics, timing, and TreeSHAP examples for a small attention-plus-XGBoost prototype. A positive synthetic result would justify a real-data pilot—not deployment. If the attention hybrid fails to produce a meaningful, stable gain over XGBoost alone on temporally held-out real feedback, prefer the simpler model.

## References

1. Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. https://doi.org/10.1145/2939672.2939785
2. Vaswani, A. et al. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems 30*. https://doi.org/10.48550/arXiv.1706.03762
3. Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems 30*. https://papers.nips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
4. Wu, F. et al. (2020). MIND: A Large-scale Dataset for News Recommendation. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*. https://doi.org/10.18653/v1/2020.acl-main.331
