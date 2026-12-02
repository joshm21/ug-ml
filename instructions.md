# Georgian Verb Morpheme Segmentation: Hands-On ML Workshop

Welcome! In this workshop, you will build, inspect, debug, and iteratively improve a neural sequence-labeling model that segments inflected Georgian verb forms into their underlying morphological slots.

---

## Table of Contents
1. [Workshop Overview & Goals](#1-workshop-overview--goals)
2. [Quick Background: Sequence Labeling & BIO Tagging](#2-quick-background-sequence-labeling--bio-tagging)
3. [Links & Where to Get Help](#3-links--where-to-get-help)
4. [Google Colab Survival Guide](#4-google-colab-survival-guide)
5. [Phase 1: Run the Baseline & Inspect Training](#5-phase-1-run-the-baseline--inspect-training)
6. [Phase 2: Interpret Your Artifacts](#6-phase-2-interpret-your-artifacts)
7. [Phase 3: Targeted Experiments & Optimization](#7-phase-3-targeted-experiments--optimization)
8. [Phase 4: Compare Runs & Wrap Up](#8-phase-4-compare-runs--wrap-up)

---

## 1. Workshop Overview & Goals

Georgian verbs pack rich grammatical information—person, number, tense/aspect (*screeve*), version vowels, prefixes, roots, and suffixes—into a single surface word. Instead of treating segmentation as a black box, you will:

* **Run an end-to-end character-level BiLSTM tagger** on a fast slice of the dataset to establish a working baseline.
* **Inspect generated artifacts** (metrics, slot-level errors, and training logs) to diagnose *why* the baseline fails on real data.
* **Apply targeted, high-leverage fixes**—fixing data leakage, cleaning noisy rows, adding grammatical verb metadata, enabling a CRF transition layer, and scaling up training—one step at a time.
* **Compare runs quantitatively** to see how data hygiene and inductive biases affect generalization.

---

## 2. Quick Background: Sequence Labeling & BIO Tagging

### What is Sequence Labeling?
Unlike standard classification (which assigns one label to an entire input), **sequence labeling** assigns one tag to *every character* in an input string of length $T$:

$$\text{Input characters: } [c_1, c_2, \dots, c_T] \quad \longrightarrow \quad \text{Predicted tags: } [y_1, y_2, \dots, y_T]$$

### How BIO Tagging Represents Morpheme Slots
Each Georgian verb form is segmented into **6 ordered morphological slots**:
`prefix` – `person` – `version` – `root` – `pfsf` (present/future stem formant) – `suffix`

To turn multi-character morphemes into per-character labels, we use **BIO tagging**:
* **`B-<SLOT>` (Beginning):** The first character of a morpheme in `<SLOT>`.
* **`I-<SLOT>` (Inside):** Any subsequent character continuing that same `<SLOT>`.
* **`O` (Outside):** Characters not belonging to any labeled slot (unused when all characters are accounted for).

**Example (`შევჭამოთ` → `შე-ვ--ჭ-ამ-ოთ`):**
| Character | `შ` | `ე` | `ვ` | `ჭ` | `ა` | `მ` | `ო` | `თ` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BIO Tag** | `B-PREFIX` | `I-PREFIX` | `B-PERSON` | `B-ROOT` | `B-PFSF` | `I-PFSF` | `B-SUFFIX` | `I-SUFFIX` |

### Model Architecture at a Glance
1. **Character Embeddings (+ Optional Verb Metadata):** Each character ID is mapped to a dense vector. Optionally, verb-level grammatical features (`screeve`, `subject`, `verb_class`) are embedded and broadcast across every character position.
2. **Bidirectional LSTM (BiLSTM):** Reads the character sequence left-to-right and right-to-left so every position sees both prefix and suffix context.
3. **Output Layer (Linear vs. CRF):**
   * **Linear (Baseline):** Predicts each character's tag independently. Fast, but can emit impossible transitions (e.g., `I-ROOT` immediately after `B-PREFIX`).
   * **CRF (Conditional Random Field):** Learns transition scores between adjacent tags and decodes the globally highest-scoring valid tag sequence.

---

## 3. Links & Where to Get Help

* **Stuck, confused, or hit an error?** Raise your hand or just ask **Josh**—no question is too small!
* **GitHub Repository:** `[LINK_TO_GITHUB_REPO]`
* **Starter Notebook (Open in Colab):** `[LINK_TO_STARTER_COLAB]`
* **Completed Reference Notebook (Open in Colab):** `[LINK_TO_COMPLETED_COLAB]`
* **Source Dataset:** `[LINK_TO_SOURCE_DATA]`
* **Sample Artifacts (Pre-generated reference runs):** `[LINK_TO_SAMPLE_ARTIFACTS]` *(Use these if a runtime disconnects or you want to compare against reference outputs.)*

---

## 4. Google Colab Survival Guide

If you are new to Google Colab, keep these tips handy:

* **Editing Cells Updates Memory Only After Re-Running:** Changing code inside a cell does **not** automatically update Python's memory. After editing a function or model class (like `split_dataset`, `filter_noisy_input_data`, `build_bio_vocabularies`, or `_BaseBioTagger`), press `Shift + Enter` on that edited cell first—and re-run any downstream cells that already created objects from old definitions (such as re-creating splits/datasets or re-initializing the model).
* **Table of Contents (Left Sidebar → List icon):** Click the bulleted-list icon on the far-left edge to jump cleanly between notebook sections (`# LOAD`, `# MODEL AND DATA PIPELINE`, `# RUN`, `# PREDICT`).
* **File Browser (Left Sidebar → Folder icon):** Click the folder icon to inspect saved CSVs, run logs, and model checkpoints in `/content/`. Click the **Refresh folder** icon if a newly generated file doesn't appear immediately.
* **Running Cells:** Press `Shift + Enter` to run the active cell and advance, or click the Play button (`▶`) on the top-left of a cell. Always run cells top-to-bottom on a fresh session.
* **Runtime Disconnects:** Colab runtimes reset after periods of inactivity (wiping `/content/` files).
  * Look at the top-right status bar (**RAM / Disk** or **Connect**).
  * If disconnected, click **Reconnect** and select **Runtime → Run before** (or re-run from the top).
  * *Tip:* Keep an eye on `run_name` in `# RUN` so each experiment writes its own separate artifact folder.

---

## 5. Phase 1: Implement Encoding, Run Cell-by-Cell & Inspect Training

**Goal:** Implement the BIO sequence encoder first, run the notebook cells one by one through `# RUN` to establish a working baseline (`run_name = "baseline_starter"`), and read both the step-level logits/scoring output and the end-of-epoch summaries.

### Step 1A: Implement `encode_bio_sequence`
Before running the full pipeline, locate `encode_bio_sequence` and complete its `# TODO` so each verb form's characters align with its 6 morphological slots (`prefix`, `person`, `version`, `root`, `pfsf`, `suffix`) in BIO format (`B-<SLOT>`, `I-<SLOT>`, or `O`).
* **Purpose:** Every training batch and evaluation metric depends on clean character-to-tag alignment—getting `encode_bio_sequence` right early prevents downstream shape or label mismatches.
* **Quick check after editing:** Re-run the `ENCODE` cell (`Shift + Enter`) and ensure all the tests pass in the printed output.

### Step 1B: Run Notebook Cells One by One Through `# RUN`
Work top-to-bottom and run each cell up until `RUN` **one at a time** (`Shift + Enter`) rather than clicking "Run all". Each cell has a description of the contents at the top. Some cells also print output so you can understand quickly what is going on without reading every line carefully:
* **LOAD**: shows how many rows were loaded, how many remain after filtering out bad data, and the split sizes between train, validation, and test sets. It also shows one sample row.
* **ENCODE**: checks that the encoding and decoding functions work as expected for 3 given input forms and attributes. If any test fails, correct your `encode_bio_sequence` function until all tests pass.
* **MODEL & DATA PIPELINE**: shows how the input data is transformed from characters into numbers for training. Within a batch of verbs, all are padded to be the same length as the longest verb.


### Step 1C: Reading the Training Step (`characters x labels` Logits & Scoring Lines)
During inspection/training steps, you will see a **`characters x labels` logits table** followed by **scoring lines**:
* **`characters x labels` logits table:**
  * **Rows = characters** in the verb sequence (plus any padded positions if shown).
  * **Columns = BIO labels** (`O`, `B-PREFIX`, `I-PREFIX`, `B-ROOT`, `I-ROOT`, etc.).
  * **Cell values = raw unnormalized scores (logits)** output by the network for assigning a given label to a given character at that position—*before* softmax/argmax/CRF path scoring. Higher values mean the model prefers that label at that position relative to competing labels on the same row.
* **Scoring lines below the table:** Show how those raw logits translate into sequence scores, loss, and/or predicted tags—for example:
  * Per-position or sequence scores comparing the **gold (target) tag path** against the **predicted tag path**.
  * **Loss value** computed from those scores (higher loss when the gold label/path scores lower than rival labels/paths).
  * **Predicted vs. gold labels** per character so you can see where the highest logit did or didn't match the target tag.

### Step 1D: Reading End-of-Epoch Lines
At the end of each epoch, `# RUN` prints a line like this:

```
[20261202_081756_optimized_crf] Epoch 01/08 | train_loss=0.9168 | val_slot_f1=97.34%
[20261202_081756_optimized_crf] Epoch 02/08 | train_loss=0.0702 | val_slot_f1=97.82%
[20261202_081756_optimized_crf] Epoch 03/08 | train_loss=0.0356 | val_slot_f1=97.51%
[20261202_081756_optimized_crf] Epoch 04/08 | train_loss=0.0194 | val_slot_f1=97.72%
[20261202_081756_optimized_crf] Epoch 05/08 | train_loss=0.0198 | val_slot_f1=98.00%
[20261202_081756_optimized_crf] Epoch 06/08 | train_loss=0.0133 | val_slot_f1=98.14%
[20261202_081756_optimized_crf] Epoch 07/08 | train_loss=0.0074 | val_slot_f1=97.99%
[20261202_081756_optimized_crf] Epoch 08/08 | train_loss=0.0071 | val_slot_f1=97.35%
```

* **Run ID prefix (`[20261202_081756_optimized_crf]`):** Combines a timestamp (`YYYYMMDD_HHMMSS`) with your `run_name` (`optimized_crf`). The timestamp gives each run a unique ID so repeated runs don't collide, while `run_name` tells you which experiment settings produced that line.
* **Epoch counter (`Epoch 01/08`):** Shows which pass just finished out of the total epochs configured for the run.
* **`train_loss` (What we want to see):** A **steady downward drop** across epochs (such as dropping from `0.9168` in Epoch 01 to `0.0702` in Epoch 02 and settling around `0.0071` by Epoch 08). This shows the optimizer is fitting the training sequences. Flat, rising, or `NaN` values point to a learning-rate issue, unstable training, or noisy data.
* **`val_slot_f1` (What we want to see):** Validation slot-level F1 score—**higher is better** (closer to `100%`). We want to see it **climb and stabilize** on held-out validation examples (for example, reaching `98.14%` at Epoch 06).
* **Comparing `train_loss` and `val_slot_f1` together:**
  * **Both improving (`train_loss` falling, `val_slot_f1` rising):** Healthy learning and generalization.
  * **High `train_loss` and low `val_slot_f1`:** Underfitting—the model needs more training epochs, better features (like verb metadata), or a cleaner setup.
  * **`train_loss` keeps shrinking toward near-zero while `val_slot_f1` peaks early and dips later (like `98.14%` at Epoch 06 dipping to `97.35%` by Epoch 08):** Late-stage overfitting—the model is over-specializing to training examples past its best generalization point, which is why saving the best validation checkpoint matters.

---

## 6. Phase 2: Interpret Your Artifacts File by File

**Goal:** Open the **File Browser** in Colab (left sidebar → Folder icon) and inspect the files saved for `baseline_starter` (or check `[LINK_TO_SAMPLE_ARTIFACTS]` if your runtime disconnected). Each file answers a specific question about model behavior.

### File-by-File Walkthrough

1. **Test Metrics Summary (`metrics.json` / run evaluation metrics)**
   * **What it is:** The final evaluation output on held-out test data after training finishes, covering whole-word accuracy, non-empty slot performance, per-slot accuracy across all six morphological slots, sequence validity, and runtime/step speed.
   * **Exact & non-empty slot metrics—what they mean and why we keep them:**
     * **`exact_match`:** Percentage of test verb forms where the entire predicted segmentation matches the gold segmentation across all positions (`93.55` in the example). *Why we keep it:* Tests strict end-to-end reliability—if even one character or slot boundary is off, the whole word fails.
     * **`non_empty_slot_precision`, `non_empty_slot_recall`, and `non_empty_slot_f1`:** Precision, recall, and harmonic-mean F1 measured across non-empty morphological slots (`96.98`, `97.19`, and `97.08` in the example). *Why we keep them:* Summarizes overall morphological slot extraction quality without letting empty/unfilled slots mask real segmentation errors.
   * **Per-slot accuracies (`slot_acc_*`)—what they mean and why we keep them:**
     * **`slot_acc_prefix`, `slot_acc_person`, `slot_acc_version`, `slot_acc_root`, `slot_acc_pfsf`, `slot_acc_suffix`:** Accuracy broken down individually for each of the six Georgian verb slots (`prefix`, `person`, `version`, `root`, `pfsf`, `suffix`). *Why we keep them:* Shows *which* parts of the verb are easy or difficult—for example, `slot_acc_pfsf` (`99.05`) and `slot_acc_person` (`98.54`) are often higher than `slot_acc_root` (`94.53`) or `slot_acc_version` (`96.48`) because verb roots and version vowels carry more variation and ambiguity.
   * **Sequence validity metrics—what they mean and why we keep them:**
     * **`invalid_bio_transitions` and `invalid_transition_rate_pct`:** The count of adjacent-tag transitions that violate valid BIO structure (`16` in the example) and that count as a percentage (`0.05%`). *Why we keep them:* Shows how often the decoder produces structurally invalid tag sequences and lets you see directly whether enabling `use_crf` drives invalid transitions down toward zero.
   * **Training & step timing metrics—what they mean and why we keep them:**
     * **`total_train_time_sec`, `avg_step_time_ms`, and `total_steps`:** Total training wall time in seconds (`367.52`), average time per optimization step in milliseconds (`23.62`), and total steps taken (`15560`). *Why we keep them:* Helps you judge compute cost and runtime trade-offs when changing dataset size, `batch_size`, `epochs`, or `use_crf`.

2. **`errors.csv` (Row-Level Error Log)**
   * **What it is:** A table of validation/test examples where the model's prediction did not match the target segmentation, including fields such as `form`, `gold_segmentation`, `pred_segmentation`, and `mismatched_slots`.
   * **Why we keep it:** Aggregate metrics tell you *how much* the model missed; `errors.csv` shows *what* actually went wrong on real words.

3. **`history.json` / Training Log (Per-Epoch Numeric History)**
   * **What it is:** The recorded sequence of train/val losses and metrics across epochs for that run.
   * **Why we keep it:** Lets you check whether training stopped too early (`epochs = 3`), plateaued, or began overfitting before tuning hyperparameters.

4. **`training_curves.png` (Training Curve Plot)**
   * **What it is:** A visual chart plotting training and validation loss (and/or accuracy/F1) across epochs for that run.
   * **Why we keep it:** Gives an instant visual read on convergence speed, overfitting onset, or noisy updates without scanning raw log lines.

5. **`config.json` & Checkpoint (`best_model.pt` / model weights)**
   * **What they are:** `config.json` records the run's settings (`run_name`, hyperparameters, toggles); the checkpoint stores learned model parameters.
   * **Why we keep it:** Preserves reproducibility so you know *exact* conditions behind any metric or `errors.csv` file—and lets downstream prediction/comparison steps load a consistent run.

---

## 7. Phase 3: Targeted Experiments & Optimization

Work through the `# TODO` edits below **one at a time**. Remember to re-run any cells you edited to update the in-memory definitions and add a descriptive `run_name` in the `# RUN` each time so you can track what actually affected your results.

### Step 3A: Fix Split Data Leakage (`split_dataset`)
* **What to do:** In `split_dataset`, switch from `split_dataset_randomly` to `split_dataset_by_verb_id`.
* **Why:** A single Georgian verb lemma produces dozens of inflected forms sharing the exact same root and stem behavior. Random row-level splitting puts inflected siblings into both train and test sets.
* **Key Lesson:** Random splits inflate test accuracy through memorization; grouping by `verb_id` tests whether the model generalizes to *unseen verb roots*. *(Expect your score to drop initially—that's a more honest baseline!)*

### Step 3B: Filter Noisy Input Data (`filter_noisy_input_data`)
* **What to do:** Implement filtering in `filter_noisy_input_data` to drop rows with blank forms, whitespace/multi-word forms, or gold slots that are empty / fail to join back to `form`.
* **Why:** As you saw in `errors.csv`, unsegmented or malformed rows force the model to learn contradictory targets and pollute evaluation metrics.
* **Key Lesson:** Garbage in, garbage out—inspecting raw error logs often yields bigger gains than tweaking model hyperparameters.

### Step 3C: Eliminate Vocabulary Leakage (`build_bio_vocabularies`)
* **What to do:** Restrict `vocab_source_df` in `build_bio_vocabularies` to `train_df` instead of concatenating `train_df`, `val_df`, and `test_df`.
* **Why:** Building character and metadata vocabularies across validation/test splits leaks unseen symbols into training and prevents the model from exercising its `<UNK>` fallback path.
* **Key Lesson:** Every preprocessing artifact (vocabularies, scalers, encoders) must be fit *strictly* on the training split.

### Step 3D: Enable Verb Grammatical Metadata (`_BaseBioTagger._encode_sequence_states`)
* **What to do:** Remove the outer `torch.zeros_like(...)` wrappers around `screeve_seq`, `subject_seq`, and `class_seq`.
* **Why:** Surface characters alone can be ambiguous (for example, distinguishing version vowels from root-initial vowels or predicting stem formants). Knowing the verb's screeve, subject agreement, and verb class disambiguates slot boundaries.
* **Key Lesson:** Domain-informed features (morphosyntactic context) give sequence models strong inductive bias when training data is limited.

### Step 3E: Enable CRF Decoding & Scale Up Training (`# LOAD` and `# RUN`)
* **What to do:**
  1. In `# LOAD`, remove `.head(500)` so the model trains on the full cleaned dataset.
  2. In `# RUN`, set `use_crf = True` and tune `epochs` (e.g., `8`), `learning_rate` (e.g., `1e-3`), and `batch_size` (e.g., `32`).
* **Why:** Scaling data size reduces overfitting to memorized roots, more epochs allow convergence, and the CRF layer enforces valid `B-` / `I-` transitions across adjacent characters.
* **Key Lesson:** Sequence-level structured decoding (`CRF`) eliminates illegal tag transitions and improves whole-word segmentation consistency.

---

## 8. Phase 4: Compare Runs & Wrap Up

1. Run the **Cross-Run Comparison** cell (or compare the summary JSONs across your saved `run_name` folders) to view your progression side-by-side:
   * `baseline_starter` (leaky split, noisy data, char-only, linear head, 500 rows)
   * `clean_grouped_split` (honest `verb_id` split + filtered data + train-only vocab)
   * `metadata_enabled` (+ `screeve`, `subject`, `verb_class`)
   * `optimized_crf` (+ full dataset, `use_crf = True`, tuned epochs/batch size)
2. **Inspect Remaining Errors (`errors_2.csv` / latest `errors.csv`):**
   * Verify that structural junk (`-----`, multi-word rows) is completely gone.
   * Notice what remains: genuine linguistic edge cases like multi-letter preverbs (`უარ-`, `წარმო-`) and stem/root alternations (`შე-გვ-ე-ტყობინ-ებ-ინა`).

### Questions to Reflect On
* Which single change gave the biggest jump on the honest `verb_id` split?
* How did `invalid_bio_transitions` change before and after `use_crf = True`?
* If you had another hour, what linguistic feature or error pattern from the final `errors.csv` would you tackle next?
