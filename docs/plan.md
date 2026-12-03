# Georgian Verb Morpheme Sequence Tagging Workshop Plan

A hands-on Google Colab workshop teaching **sequence labeling** and **Linear-Chain Conditional Random Fields (CRF)** on Georgian verb morphemes (`prefix`, `person`, `version`, `root`, `pfsf`, `suffix`) for learners with minimal ML background. It pairs a starter/completed Colab notebook workflow with `instructions.md` and local-first reference samples.

---

## Core Design & Notebook Conventions

* **Single Colab Notebook**: Keep the core workflow in one Colab notebook (`LOAD`, `ENCODE`, `MODEL AND DATA PIPELINE`, `RUN`, `COMPARE`, `PREDICT`) so learners focus on concepts rather than file wiring.
* **Top-Level Cell Docstrings**: Every major cell opens with a docstring summarizing its contents.
* **Commented Functions**: Concise inline comments explain non-obvious steps (masking, padding, span boundaries, tensor shapes).
* **`TODO` Comments**: Specific comments (such as `# TODO` in `ENCODE`) mark required edits or implementation blocks.
* **STARTER & COMPLETED Notebooks**: Maintain both a **STARTER** notebook (with focused `# TODO`s) and a **COMPLETED** reference notebook aligned with `instructions.md`.
* **Low-Boilerplate Experiments**: Keep experiment edits small and targeted (plus setting a descriptive `run_name` and optional `inspect_training_step`) so learners focus on cause and effect rather than plumbing.

---

## GitHub Companion Assets & Colab Resilience

* **Source & Sample Assets**: Pull `data/` (`words.tsv`, `forms.tsv`), `samples/` (such as `samples/initial` and `samples/with_crf`), and `README.md` into Colab on startup via a shallow `git clone` with a direct-download fallback, while `README.md` points learners to `instructions.md`.
* **Timestamped Run Folders**: Learners set `run_name` (prefixed automatically with a timestamp) alongside experiment knobs (`use_crf`, `epochs`, `learning_rate`, `batch_size`, `inspect_training_step`), saving outputs to `experiments/<timestamp>_<run_name>/`.

---

## Workshop Arc & Phases

1. **Implement Encoding & Baseline Run**: Implement `encode_bio_sequence` in `ENCODE`, run `LOAD`, `ENCODE`, and `MODEL AND DATA PIPELINE` step by step through `RUN` (`baseline_starter`), and read step-level logits/emissions, loss breakdowns, weight updates, and epoch logs.
2. **Artifact Walkthrough**: Inspect `metrics.json`, `history.json` / `training_curves.png`, `errors.csv`, `confusion_matrix.csv`, and `step_*_scores.csv` (using `samples/initial` as a worked reference).
3. **Iterative Fixes, CRF & Scaling Up**: Make focused, one-hypothesis-at-a-time edits across data splits, vocabularies, row filtering, verb metadata, hyperparameters, CRF decoding (`use_crf = True`), and full-dataset multi-epoch training (`full_data_5ep`).
4. **Compare Runs & Test Predictions**: Compare runs via `COMPARE` / `metrics.json` (`non_empty_slot_f1`, `exact_match`, `total_train_time_sec`, invalid BIO transitions) and test custom Georgian verbs in `PREDICT` (`SAMPLE_VERBS`, `SELECTED_MODEL`).

---

## Optimization Experiments & Key Takeaways

Each step isolates one change with a clear takeaway:

* **Split by `verb_id` (`split_by_verb_id`)**: Switch from random row splitting to `split_dataset_by_verb_id` in `LOAD`.
  * *Takeaway*: Random splits leak inflected forms of the same verb across train/val/test, inflating scores on unseen verbs.
* **Train-Only Vocabularies (`train_only_vocab`)**: Build `vocab_source_df` strictly from `train_df` in `build_bio_vocabularies` rather than all splits combined.
  * *Takeaway*: Fitting vocabularies on validation/test leaks held-out symbols and masks how `<UNK>` behaves on unseen inputs.
* **Noisy Row Filtering (`clean_data`)**: Inspect `errors.csv` and refine `filter_noisy_input_data` in `LOAD` to drop blank, multi-word, or malformed segmentation rows.
  * *Takeaway*: Noisy targets corrupt training and distort evaluation metrics.
* **Grammatical Metadata (`with_metadata`)**: Remove `torch.zeros_like(...)` wrappers around `screeve_seq`, `subject_seq`, and `class_seq` in `_BaseBioTagger._encode_sequence_states`.
  * *Takeaway*: Verb-level grammatical context helps disambiguate morpheme roles across inflections.
* **Hyperparameters (`tuned_params`)**: Adjust `learning_rate` (e.g., `1e-3`) and `batch_size` (e.g., `32`) in `RUN`.
  * *Takeaway*: Learning rate and batch size trade off update stability, convergence speed, and runtime per epoch/step.
* **CRF Sequence Layer (`with_crf`)**: Set `use_crf = True` (and `inspect_training_step = True` to inspect transition weights) in `RUN`.
  * *Takeaway*: Modeling adjacent tag transitions reduces invalid BIO transitions and boundary confusions compared to independent per-character scoring.
* **Scaling Up (`full_data_5ep`)**: Remove the `.head(1000)` cap in `LOAD` and increase `epochs` (e.g., `5`) in `RUN`.
  * *Takeaway*: More training verbs and epochs improve generalization to unseen roots at the cost of longer training time.

---

## Artifact Reading Guide

* **`metrics.json`**: Check `config`, `exact_match`, `non_empty_slot_precision` / `non_empty_slot_recall` / `non_empty_slot_f1`, per-slot accuracies, timing/step counts, and `invalid_bio_transitions` / `invalid_transition_rate_pct`.
* **`history.json` & `training_curves.png`**: Track `train_loss` and `val_f1` across epochs to spot underfitting, smooth learning, or late-epoch dips.
* **`confusion_matrix.csv`**: Cross-check `gold_tag` rows against predicted BIO tag columns to spot specific tag confusions (and compare `samples/initial` vs. `samples/with_crf`).
* **`errors.csv`**: Inspect `form`, `gold_segmentation`, `pred_segmentation`, and `mismatched_slots` to find recurring boundary mistakes or noisy rows.
* **`step_first_step_scores.csv` & `step_last_step_scores.csv`**: Compare early vs. late character scores (`gold_score` and tag columns) alongside step loss and weight updates.
* **`COMPARE` / `run_comparison.png`**: Compare runs side by side on `non_empty_slot_f1`, `exact_match`, `total_train_time_sec`, and BIO transition validity before picking `SELECTED_MODEL` in `PREDICT`.