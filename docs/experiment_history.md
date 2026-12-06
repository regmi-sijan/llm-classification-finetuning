# LLM Classification Finetuning — E1 and E2

[Competition](https://www.kaggle.com/competitions/llm-classification-finetuning) · [Saved Kaggle notebook, version 3](https://www.kaggle.com/code/sijanregmi/llm-preference-e1-validated-cpu-baseline?scriptVersionId=378859956)

E1 predicts human preference for response A, response B, or a tie. It is an offline CPU baseline using TF-IDF logistic classification and structural gradient boosting. It does not fine-tune an LLM. The first submission uses a fixed 50/50 average of the models' probabilities.

## First submission

Kaggle marked version 3 **Succeeded** on December 6, 2026. Public log loss: **1.02057**; observed rank **196 / 391** (team CDP2). Rankings change as submissions arrive. The public score uses approximately 55% of the test data.

## Validation

57,477 labeled conversations; 45,772 fit rows and 11,705 validation rows. This is a single grouped development holdout, taken from the first split of five-way StratifiedGroupKFold with shuffle and seed 42. It is not a five-fold average. Identical prompts after whitespace normalization and case folding stay together. Vocabulary, IDF and scaling are fitted only on training rows. Model identities are excluded. Selecting the winning candidate on this holdout introduces selection optimism.

| Candidate | Holdout log loss | Accuracy |
|---|---:|---:|
| Blend50 | 1.020721 | 0.480906 |
| TF-IDF SGD logistic classifier | 1.024500 | 0.484579 |
| Structural gradient boosting | 1.033003 | 0.466382 |
| Symmetric class priors | 1.097808 | 0.345579 |

Exact blend log loss: 1.0207214789967194. Split SHA256: `f1f66c867dea474a85ec113f7479c5a9c7815622cb486ffa51a6cebafd6d3b2f`.

## Method and runtime

- 20,000 shared response TF-IDF features (unigrams/bigrams), 5,000 prompt unigrams; first 8,000 characters per field.
- 84 structural features, including text length, formatting, refusal cues, differences and ratios. Structural counts use complete text.
- SGD logistic classifier: 30-pass cap, adaptive learning rate, averaged coefficients, L2 regularization. Scaled structural inputs clipped to ±8 standard deviations. Log-space normalization prevents sigmoid underflow.
- Histogram gradient boosting: up to 250 iterations, learning rate 0.06, 15 leaves, L2 regularization 10.
- Both models use response-swap augmentation and average predictions across both response orientations.
- Winning blend refitted on all labels. Sample run completed in 9m 37s using scikit-learn 1.6.1, CPU, internet off.

The notebook reads all replacement hidden-test rows dynamically and batches sparse inference. It asserts exact output columns, IDs and row count, finite positive probabilities, and row sums of one.

## Files and use

`llm_e1.ipynb` is the clean source notebook. Attach the competition dataset to a Kaggle CPU notebook, disable internet, save and run all, then submit `submission.csv` through Kaggle. For local execution place the competition files in `data/` and run from this directory with numpy, pandas, scipy, scikit-learn and IPython installed.

Outputs: `validation_split.csv`, `validation_results.csv`, `validation_predictions.csv`, `run_summary.json`, and `submission.csv`. `e1_results.json` records observed validation and submission results. No raw conversations are stored here.

The competition data is distributed under CC BY-NC 4.0; respect its license when reusing or sharing data. Local checks cover notebook schema/code compilation, batching, probability normalization, swap consistency, and extreme negative logits. The completed Kaggle run verifies the full-data pipeline. Hidden-test submission status is recorded separately in `e1_results.json`.

## E2 fine-tuned encoder comparison

[Completed E2 notebook, version 1](https://www.kaggle.com/code/sijanregmi/llm-preference-e2-fine-tuned-encoder?scriptVersionId=379067057). The run succeeded in **13m 20s** on two T4 GPUs. Source: `llm_e2.ipynb`; observed metrics: `e2_results.json`, `e1_e2_comparison.csv`, and `e2_training_history.csv`.

Fully fine-tuned all 66,955,779 DistilBERT parameters for two epochs on E1's exact 45,772 fit rows. Read E1's attached split and saved probabilities; verified the original split hash and E1 score exactly. The same 11,705 prompt-grouped holdout rows were excluded from training.

Inputs jointly encode the prompt and both responses, capped at 384 tokens (64 prompt, 158 each response). Long fields retain their beginning and end. Training randomly swaps responses and labels; validation averages both orders. AdamW learning rate 2e-5, effective batch 64, warmup/decay, FP16. Epoch 2 was selected by validation log loss.

| Candidate | Holdout log loss | Accuracy | Change vs E1 |
|---|---:|---:|---:|
| E1 | **1.020721** | 48.09% | — |
| E2 fine-tuned encoder | 1.045851 | 45.19% | +0.025130 |
| Fixed 50/50 E1 + E2 | 1.022617 | 48.82% | +0.001896 |

**E1 remains the incumbent.** Both E2 candidates are worse by the competition's log-loss metric. The blend improves classification accuracy, but accuracy is not the selection metric. Epoch 1 scored 1.062794, so epoch 2 improved the encoder without surpassing E1. No E2 leaderboard submission or full-data refit was performed.

A paired bootstrap over prompt groups (1,000 replicates) gives a 95% interval of **+0.019909 to +0.030324** for encoder-minus-E1 mean log loss. This interval is conditional on the reused development holdout and excludes checkpoint-selection optimism.

Kaggle outputs preserve `encoder/model.safetensors` (267.84 MB), model config, tokenizer, validation probabilities, split, comparison and training history. Model artifacts remain on Kaggle; the local notebook is clean source. The pretrained revision hash was not exposed by the installed library metadata; the saved weights/tokenizer preserve the actual trained artifacts.

Limitations: a compact English-pretrained model, short response budgets (about 62% of response A was truncated), two epochs, and reused development-set selection. These are plausible contributors to the result, not proven causes. Further work could test longer context and a stronger encoder while keeping the split fixed.

Local checks passed for notebook schema/code compilation, head-tail budgets, A/B orientation and label remapping, and deterministic augmentation. The completed Kaggle run verified GPU training, both validation passes, exact E1 alignment, model serialization, and comparison outputs.

## E3 cancelled — retain E1

On December 6, 2026, the user ended the E3 experiment. Kaggle confirmed version 1 of the ModernBERT long-context notebook **Cancelled**, with **0 Active Events**. The run was cancelled while queued, before training started. No E3 validation metrics or leaderboard submission were produced. Source files are retained as an experiment record.

**Current working model: E1**, with holdout log loss 1.020721 and public leaderboard log loss 1.02057. E2 remains a completed comparison that did not improve log loss. No further E3 work is planned.
