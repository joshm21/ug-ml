# Georgian Verb Morpheme Sequence Tagging Workshop Plan

A hands-on Google Colab workshop teaching **sequence labeling** and **Linear-Chain Conditional Random Fields (CRF)** on Georgian verb morphemes (`prefix`, `person`, `version`, `root`, `pfsf`, `suffix`) for learners with minimal ML background[cite: 1, 2].

---

## Core Design & Notebook Conventions

* **Single Colab Notebook**: Keep all code in one Colab notebook so learners focus on concepts rather than file wiring[cite: 2].
* **Top-Level Cell Docstrings**: Every major cell opens with a docstring summarizing the contents[cite: 2].
* **Commented Functions**: Concise inline comments explain non-obvious steps (masking, padding, span boundaries, tensor shapes)[cite: 2].
* **`TODO` Comments**: Specific comments (e.g., `# TODO: ENCODE ...`, `# TODO: CLEAN ...`) mark every required edit or implementation block[cite: 2].
* **STARTER & COMPLETED Notebooks**: Build and verify the **COMPLETED** notebook first, derive the **STARTER** notebook with focused `# TODO`s, and write `instructions.md` once both notebooks are finalized[cite: 2].
* **Low-Boilerplate Experiments**: Optimization edits should be small, targeted changes in one place (plus setting a descriptive `run_name` for each run) so learners stay focused on cause and effect rather than plumbing[cite: 2].

---

## GitHub Companion Assets & Colab Resilience

* **Source Data**: `words.tsv` and `forms.tsv` hosted on GitHub and pulled into Colab on startup[cite: 1, 2].
* **Sample Artifacts Fallback**: Pre-generated sample run outputs hosted on GitHub in case a Colab runtime disconnects or learners want reference files[cite: 2].
* **Timestamped Run Variables**: Learners set a `run_name` variable (prefixed automatically with a timestamp for chronological sorting) alongside simple experiment variables (`use_crf`, `epochs`, `learning_rate`, `inspect_training_step`), writing to `experiments/<timestamp>_<run_name>/` and appending to `experiments/summary_runs.csv`[cite: 1, 2].

---

## Workshop Arc & Phases

1. **Problem Intro & BIO Encoding (`encode_bio_sequence`)**: Introduce Georgian verb morpheme slots and sequence labeling, have learners implement `encode_bio_sequence` (with `decode_bio_sequence` provided), and verify against built-in checks to build intuition for the input data[cite: 1, 2].
2. **Baseline Run & Artifact Walkthrough**: Run the baseline BiLSTM with default settings and `inspect_training_step = True`, inspect first/last step logs (`step_*_scores.csv`, weight updates), and read the generated artifacts (`metrics.json`, `history.json` / `training_curves.png`, `confusion_matrix.csv`, `errors.csv`)[cite: 1, 2].
3. **Targeted Optimization Phase**: Make focused, few-line changes (renaming `run_name` each time) to test one hypothesis at a time and observe how metrics, curves, and errors shift[cite: 1, 2].
4. **Cross-Run Comparison & Selection**: Compare logged runs in `summary_runs.csv` and `run_comparison.png`, weigh trade-offs (`exact_match` vs. `non_empty_slot_f1`, speed, invalid transitions), and run inference in `# PREDICT`[cite: 1, 2].

---

## Optimization Experiments & Key Takeaways

Each optimization step keeps code changes minimal and pairs a clear change with a single takeaway:

* **Split by `word_id` vs. Random Split**: Switch from a random row split to splitting by `word_id` (`split_dataset_by_verb_id`)[cite: 2].
  * *Takeaway*: Splitting randomly leaks inflected forms of the same verb across train/val/test, overstating generalization to unseen verbs[cite: 2].
* **Vocabulary Hygiene & Noisy Row Filtering**: Build vocabularies strictly from `train_df` and add simple filtering rules in `filter_noisy_input_data` based on `errors.csv`[cite: 1, 2].
  * *Takeaway*: Eval data in vocabularies leaks information, and malformed/noisy rows corrupt training targets[cite: 2].
* **Grammatical Metadata**: Enable `screeve`, `subject`, and `verb_class` embeddings (and optionally test zeroing/shuffling them)[cite: 1, 2].
  * *Takeaway*: Grammatical context disambiguates morpheme spans across verb paradigms—and ablations verify whether features actually help[cite: 2].
* **Learning Rate & Epochs**: Adjust `learning_rate` (e.g., `1e-2` vs. `3e-4`) and `epochs` in `# TRAIN`[cite: 1, 2].
  * *Takeaway*: Too high a learning rate destabilizes updates, too low slows convergence, and too many epochs can overfit training verbs while validation F1 plateaus or drops[cite: 2].
* **CRF Sequence Layer (`use_crf = True`)**: Toggle `use_crf = True` and inspect transition scores and invalid BIO transitions[cite: 1, 2].
  * *Takeaway*: Independent per-token predictions can produce invalid tag transitions (like `O -> I-ROOT`), whereas a CRF models transition structure[cite: 2].
* **Stretch — Dataset Size & Metric Trade-Offs**: Contrast a small training slice (e.g., `.head(200)`) against the full training set, and compare `exact_match` against `non_empty_slot_f1` on partial matches[cite: 2].
  * *Takeaway*: More data expands root/affix/character coverage, and `non_empty_slot_f1` captures partial slot recovery that strict `exact_match` misses[cite: 2].

---

## Artifact Reading Guide (Used After Baseline & During Optimization)

* **`metrics.json`**: Compare strict whole-verb accuracy (`exact_match`), populated-slot accuracy (`non_empty_slot_f1`), and invalid BIO transitions before picking the next tweak[cite: 2].
* **`history.json` & `training_curves.png`**: Check loss and validation F1 across epochs to spot underfitting, smooth convergence, or overfitting[cite: 1, 2].
* **`confusion_matrix.csv`**: Find the top off-diagonal `(gold_tag, pred_tag)` confusions to guide targeted fixes (e.g., `use_crf = True` for boundary errors vs. data/metadata tweaks for slot errors)[cite: 1, 2].
* **`errors.csv`**: Group mismatches by `mismatched_slots` and surface forms to spot recurring morpheme mistakes or noisy rows[cite: 1, 2].
* **`step_*_scores.csv` & `step_*_transitions.csv`**: Inspect character scores, `logsumexp - gold_score`, weight deltas, and CRF transition weights between first and last steps[cite: 1, 2].
* **`summary_runs.csv` & `run_comparison.png`**: Compare runs side by side on quality, speed, and transition validity before selecting a checkpoint for `# PREDICT`[cite: 1, 2].