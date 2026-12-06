# LLM Classification Finetuning

Predict human preference between two chatbot responses: response A wins, response B wins, or tie. This project compares a CPU baseline with a fine-tuned encoder on an identical prompt-grouped validation holdout.

**Project finalized December 6, 2026. E1 is the final submitted model**, with public leaderboard log loss **1.02057**. E2 did not improve validation log loss. E3 was canceled while queued, before training began.

[Competition](https://www.kaggle.com/competitions/llm-classification-finetuning) · [Final E1 Kaggle notebook](https://www.kaggle.com/code/sijanregmi/llm-preference-e1-validated-cpu-baseline?scriptVersionId=378859956) · [Completed E2 notebook](https://www.kaggle.com/code/sijanregmi/llm-preference-e2-fine-tuned-encoder?scriptVersionId=379067057)

## Results

Lower multiclass log loss is better. Every reported validation candidate uses the same **11,705 holdout rows**, with **45,772 fit rows**.

| Experiment | Method | Holdout log loss | Public log loss | Outcome |
|---|---|---:|---:|---|
| E1 | 50/50 TF-IDF SGD and structural gradient boosting | **1.020721** | **1.02057** | Final model; submission succeeded |
| E2 | Fully fine-tuned DistilBERT, 384 tokens, two epochs | 1.045851 | — | Completed; worse than E1 |
| E1 + E2 | Fixed 50/50 probability blend | 1.022617 | — | Worse than E1 |
| E3 | Planned ModernBERT-base, 1,024 tokens | — | — | Canceled before training; no results |

E1's first observed leaderboard position was **196 / 391** on December 6, 2026. That is a historical snapshot, not a current rank. The public score uses approximately 55% of the test set.

## Validation design

The holdout is the first split of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. This is **one grouped holdout, not a five-fold average**. Identical prompts after whitespace normalization and case folding stay together. No model identities or target columns enter the features. E2 verifies E1's saved split hash, aligns predictions by ID, and reproduces E1's validation score before training.

Split SHA256: `f1f66c867dea474a85ec113f7479c5a9c7815622cb486ffa51a6cebafd6d3b2f`.

E1 fits vocabularies, IDF and scalers only on fit rows, trains with A/B swap augmentation and averages both prediction orientations. The winning fixed blend is refitted on all 57,477 labels for submission. E2 fine-tunes all encoder weights on fit rows only and selects the better of two epochs. Reusing the development holdout for model/checkpoint selection introduces optimism; these results are not an independent final evaluation.

## Run E1

1. Obtain the competition data directly from Kaggle under its applicable access conditions.
2. Open `notebooks/llm_e1.ipynb` in a Kaggle CPU notebook and attach the competition dataset. Set **Internet off**.
3. Save and run all cells. The notebook writes `submission.csv`, validation metrics/predictions, split IDs and a run summary to `/kaggle/working`.
4. Submit `submission.csv` through Kaggle's notebook submission flow. Hidden-test rows are read dynamically; the three example rows are not hardcoded.

For local E1 execution, install `requirements.txt`, put the data in this repository's `data/` folder, and run the notebook with the working directory set to `notebooks/`. Local outputs are written to `notebooks/outputs/e1/`. The source asserts output columns, row/ID alignment, finite positive probabilities, and row sums of one. The successful Kaggle run used scikit-learn 1.6.1 and took about 9m 37s on CPU.

## Encoder experiments

`notebooks/llm_e2.ipynb` is the completed GPU training/validation experiment. On Kaggle, attach both the competition dataset and **version 3 outputs of E1**, select two T4 GPUs and enable internet to download public pretrained weights. It saves the selected model and tokenizer for potential offline inference. It does not refit on all labels or submit predictions to the leaderboard. E2 completed in 13m 20s. See `requirements-encoder.txt` for its observed package versions.

`notebooks/llm_e3.ipynb` is retained as **unexecuted experimental source**, not a validated model. Its local structural checks passed, but the queued Kaggle run was canceled at the user's request. No E3 model, performance claim, or further run is part of this finalized project.

E2's selected checkpoint/tokenizer remain in its private Kaggle output; they are not redistributed here. E2 did not capture a pretrained revision hash, so exact retraining is not guaranteed from a future download. GPU numerical nondeterminism can also change results. E3's source pins the upstream revision at runtime, but E3 never ran.

## Repository contents

- `notebooks/`: clean E1–E3 notebook source, with outputs removed.
- `results/`: recorded metrics, E2 training history and E3 cancellation record.
- `docs/experiment_history.md`: detailed methodology and experiment notes.
- `docs/final_status.json`: final model decision and artifact manifest.
- `verify_project.py`: notebook/source, orientation, token-budget and final-result consistency checks.

Run `python verify_project.py` after installing `requirements.txt`. The repository contains no raw conversations, per-row predictions, split IDs, model weights, submission files, or credentials.

## Licenses and attribution

Original project code is released under the MIT license. The competition data has separate **CC BY-NC 4.0** conditions; download it directly from Kaggle and respect the applicable terms. DistilBERT and ModernBERT have their own Apache-2.0 model licenses. The code license does not relicense datasets, pretrained weights, or other third-party material. See [DATA_AND_MODELS.md](DATA_AND_MODELS.md).
