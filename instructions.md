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

## 5. Phase 1: Run the Baseline & Inspect Training

**Goal:** Get a working end-to-end run out of the box and verify you understand how inputs flow into the model.

1. Open the **Starter Notebook** and run the setup/install and `# LOAD` cells.
2. Locate the `# TODO` markers across the notebook—do **not** edit them yet! First, run the notebook as-is to establish your **baseline** (`run_name = "baseline_starter"`).
3. **Inspect the Encoding & Sanity-Check Output:**
   * Look at the printed sample verb form, its character-by-character BIO tags, and vocabulary sizes.
   * Check how many `<UNK>` tokens appear or whether validation/test forms look suspiciously familiar.
4. **Watch the Training Loop (`# RUN`):**
   * Observe train loss vs. validation loss and slot/exact-match accuracy across the initial 3 epochs.
   * Note how fast each epoch runs on the initial 500-row slice.

---

## 6. Phase 2: Interpret Your Artifacts

**Goal:** Use generated evaluation artifacts to diagnose *why* the baseline behaves the way it does before changing hyperparameters.

Open the **File Browser** in Colab and inspect the artifacts saved under your baseline run folder (or check `[LINK_TO_SAMPLE_ARTIFACTS]`):

1. **Metrics Summary (`metrics.json` / summary printout):**
   * Compare **character/tag accuracy** vs. **full-word exact segmentation accuracy**—notice how a single misplaced morpheme boundary ruins full-word accuracy.
   * Check **`invalid_bio_transitions`** (e.g., `I-<SLOT>` appearing without a matching `B-<SLOT>`).
2. **Error Analysis (`errors.csv`):**
   * Open `errors.csv` and examine `form`, `gold_segmentation`, `pred_segmentation`, and `mismatched_slots`.
   * Look closely at the rows that failed:
     * Are there **blank forms**, **multi-word phrases** with spaces, or rows where the gold slots are empty (`-----`) and don't reconstruct `form`?
     * Which morphological slots fail most often (`root,suffix`, `prefix,version`, `person,version,root`)?

---

## 7. Phase 3: Targeted Experiments & Optimization

Work through the `# TODO` edits below **one or two at a time**, re-running `# RUN` with a descriptive `run_name` each time so you can track what actually moved the needle.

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
