### UG Machine Learning Workshop

**Learn practical machine learning by building, inspecting, and improving a real model.**

In this workshop, we use **Georgian verb segmentation** and **sequence tagging** as a hands-on example to build practical skills and fluency in core ML vocabulary that apply across many architectures and domains. Rather than treating a model as a mysterious "black-box" or writing heavy boilerplate from scratch, you will make targeted changes, see their effects firsthand, and gain confidence working with real models.

By the end, you will have practiced how to:
* **Structure data for learning:** Turn raw domain examples into clean inputs and targets a model can learn from.
* **See inside the training process:** Gain a deeper understanding of how models work by connecting core ML terms (*logits*, *loss*, *gradients*, *learning rate*, *batches*, *epochs*, and *F1 score*) to real numbers, model updates, and learning curves.
* **Ensure trustworthy results:** Use clean splits and proper data hygiene so you measure real generalization instead of accidentally inflating scores through data leakage.
* **Interpret results & diagnose failures:** Read metrics, confusion matrices, and error logs with confidence—and use what you find to guide your next fix.
* **Apply proven modeling strategies & compare trade-offs:** Test targeted improvements (such as adding context features, tuning parameters, or adding a CRF layer), scale up data, and weigh accuracy gains against training time.

---

# Acknowledgments & Thanks

* **Dr. Sulkhan Sulkhanishvili:** Thank you for the invitation to lead this workshop and share it with the UG community.
* **Elene Danelia & Mariam Buzhghulashvili:** Thank you for coordinating the room, schedule, social media invitations, and logistics behind the scenes.
* **Dr. Johnny Mtsariashvili:** Thank you for connecting me with Dr. Sulkhan, and going above and beyond to welcome my family to Georgia with kindness and generosity. I am thankful for your friendship.
* **You:** Thank you for being here!

---

# Introduction: Machine Learning & Georgian Verbs

### Why Georgian Verb Segmentation?
Instead of writing explicit rules for every case, **machine learning** trains a model on input–output examples so it can learn patterns that generalize to unseen data. In practice, strong results depend just as much on clean data, honest train/test splits, and error analysis as on model architecture.

**Georgian verbs** are a rich test case for this workflow because a single word packs tense/aspect (*screeve*), agreement, version vowels, prefixes, roots, and suffixes into a compact character sequence.

### Sequence Tagging & BIO Representation
Many tasks don't assign a single label to an entire input—they assign a label to **each step in a sequence**, where surrounding context carries critical clues. A **sequence tagger** reads a sequence (here, characters in a word) and predicts a tag for each position, accounting for local context and valid tag transitions.

Each Georgian verb form can be segmented into **6 ordered morphological slots**:
`prefix` – `person` – `version` – `root` – `pfsf` – `suffix`, eg. `გა-ვ-ა-კეთ-ებ-დი` or `-ვ--წერ--`

We transform verb forms into an array of characters and **BIO tags**, where:
- **`B-<SLOT>` (Beginning):** The first character of a morpheme in `<SLOT>`, eg `B-ROOT`
- **`I-<SLOT>` (Inside):** Any subsequent character continuing that same `<SLOT>`, eg `I-ROOT`
- **`O` (Outside):** Characters not belonging to any labeled slot (unused when all characters are accounted for)

Once data is in this format, a sequence tagging model can learn the patterns and generalize to unseen verbs.

### Worked Examples: Input Form, Morpheme Slots & BIO Tags

#### 1. `ვწერ` ("I write / am writing")
- **Input form:** `ვწერ`
- **Morpheme dictionary:**
  ```json
  {
    "prefix": "",
    "person": "ვ",
    "version": "",
    "root": "წერ",
    "pfsf": "",
    "suffix": ""
  }
  ```
- **Segmented form:** `-ვ--წერ--`

| Character | `ვ` | `წ` | `ე` | `რ` |
| :--- | :--- | :--- | :--- | :--- |
| **Transliteration** | `v` | `ts'` | `e` | `r` |
| **BIO Tag** | `B-PERSON` | `B-ROOT` | `I-ROOT` | `I-ROOT` |

#### 2. `დაწერ` ("you will write")
- **Input form:** `დაწერ`
- **Morpheme dictionary:**
  ```json
  {
    "prefix": "და",
    "person": "",
    "version": "",
    "root": "წერ",
    "pfsf": "",
    "suffix": ""
  }
  ```
- **Segmented form:** `და---წერ--`

| Character | `დ` | `ა` | `წ` | `ე` | `რ` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Transliteration** | `d` | `a` | `ts'` | `e` | `r` |
| **BIO Tag** | `B-PREFIX` | `I-PREFIX` | `B-ROOT` | `I-ROOT` | `I-ROOT` |

#### 3. `გავაკეთებდი` ("I would do/make it")
- **Input form:** `გავაკეთებდი`
- **Morpheme dictionary:**
  ```json
  {
    "prefix": "გა",
    "person": "ვ",
    "version": "ა",
    "root": "კეთ",
    "pfsf": "ებ",
    "suffix": "დი"
  }
  ```
- **Segmented form:** `გა-ვ-ა-კეთ-ებ-დი`

| Character | `გ` | `ა` | `ვ` | `ა` | `კ` | `ე` | `თ` | `ე` | `ბ` | `დ` | `ი` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Transliteration** | `g` | `a` | `v` | `a` | `k'` | `e` | `t` | `e` | `b` | `d` | `i` |
| **BIO Tag** | `B-PREFIX` | `I-PREFIX` | `B-PERSON` | `B-VERSION` | `B-ROOT` | `I-ROOT` | `I-ROOT` | `B-PFSF` | `I-PFSF` | `B-SUFFIX` | `I-SUFFIX` |

---

### Model Architecture at a Glance
1. **Character Embeddings (+ Optional Verb Metadata):** Each character ID is mapped to a dense vector. Optionally, verb-level grammatical features (`screeve`, `subject`, `verb_class`) are embedded and broadcast across every character position.
2. **Bidirectional LSTM (BiLSTM):** **LSTM** stands for **Long Short-Term Memory**—a recurrent neural network design with internal "gates" that control what information to keep, update, or forget as it reads a sequence step by step. Unlike plain recurrent networks that struggle with longer-range dependencies, LSTMs retain useful context across characters. Making it **bidirectional** runs one LSTM forward (left-to-right) and another backward (right-to-left) so every character gets context from both earlier morphemes and later endings.
3. **Output Layer (Linear vs. CRF):**
   - **Linear (Baseline):** Predicts each character's tag independently. Fast, but can emit impossible transitions (e.g., `I-ROOT` immediately after `B-PREFIX`).
   - **CRF (Conditional Random Field):** Learns transition scores between adjacent tags and decodes the globally highest-scoring valid tag sequence.


---

# Orientation & Setup

### [joshm21.github.io/ug-ml](https://joshm21.github.io/ug-ml)

### Workshop Roadmap
Rather than treating machine learning as a black box, you will walk through the full workflow:
- **Encode data:** Map verb characters and 6 morphological slots into character-level **BIO tags**.
- **Inspect a training step:** Look at character-by-tag logits/emissions, loss, and weight updates in a baseline BiLSTM tagger.
- **Diagnose errors:** Read metrics, training curves, confusion matrices, and `errors.csv` to see *where* and *why* mistakes happen.
- **Iterate & compare:** Fix data leakage, filter noisy rows, add grammatical verb metadata, enable CRF decoding, and scale up training—measuring what actually helps.

> **Focus on understanding, not heavy coding:** The goal of this workshop is to build a clear mental model of how sequence labeling, data hygiene, and model choices behave in practice—not to write or read hundreds of lines of boilerplate code yourself. The notebook handles the plumbing so you can focus on targeted changes and what the results mean.

### Getting Help
* **Stuck, confused, or hit an error?** Raise your hand or just ask **Josh**—no question is too small!
* Ask others around you if they can help you debug.
* As a last resort, you can download the [Colab Notebook](https://github.com/joshm21/ug-ml/blob/main/starter.ipynb) and [these instructions](https://github.com/joshm21/ug-ml/blob/main/docs/instructions.md) and use an LLM to get help.


### Table of Contents
See the left navigation bar to jump between sections or search this document.

### Links

* [Starter Notebook (Open in Colab)](https://colab.research.google.com/drive/1wGNxS2s9quBQpBAfzLYN_ifzsBJjgIUD?usp=sharing): Open this, File > Save a copy in Drive
* [Completed Reference Notebook (Open in Colab)](https://colab.research.google.com/drive/1MR_8zCVxuHfhuFoG6wIcSJ8iJdyZW5j_?usp=sharing): Use this to check your code and edits against a completed notebook.
* [GitHub Repository](https://github.com/joshm21/ug-ml/): See all code, files, and instructions.
* [Source Dataset](https://github.com/joshm21/ug-ml/tree/main/data): Inspect the source dataset from [Open Georgian](https://kartu-pro.github.io/resources/open-georgian/).
* [Sample Artifacts](https://github.com/joshm21/ug-ml/tree/main/samples): Use these if a runtime disconnects or you want to compare against reference outputs.

### Prerequisites
* **Python basics:** Comfort reading simple Python functions, lists/dictionaries, and variable assignments helps, though you won't need to write heavy code from scratch.
* **No prior ML or Georgian required:** Key terms (like *logits*, *loss*, *data leakage*, and *CRF*) are explained as you go, and worked Georgian examples show how morphemes map to tags.
* **Colab & time:** Runs in a free browser-based Google Colab notebook; expect each training run to take roughly 1 to 3+ minutes depending on dataset size, epochs, and whether CRF is enabled.

### Google Colab Survival Guide

If you are new to Google Colab, keep these tips handy:

* **Editing Cells Updates Memory Only After Re-Running:** Changing code inside a cell does **not** automatically update Python's memory. After editing a function or model class, press `Shift + Enter` on that edited cell first—and re-run any downstream cells that already created objects from old definitions (such as re-creating splits/datasets or re-initializing the model).
* **Table of Contents (Left Sidebar → List icon):** Click the bulleted-list icon on the far-left edge to jump cleanly between notebook sections.
* **File Browser (Left Sidebar → Folder icon):** Click the folder icon to inspect saved CSVs, run logs, and model checkpoints in `/content/`. Click the **Refresh folder** icon if a newly generated file doesn't appear immediately.
* **Running Cells:** Press `Shift + Enter` to run the active cell and advance, or click the Play button (`▶`) on the top-left of a cell. Always run cells top-to-bottom on a fresh session.
* **Runtime Disconnects:** Colab runtimes reset after periods of inactivity (wiping `/content/` files).
  * Look at the top-right status bar (**RAM / Disk** or **Connect**).
  * If disconnected, click **Reconnect** and select **Runtime → Run before** (or re-run from the top).
  * *Tip:* Keep an eye on `run_name` in `RUN` so each experiment writes its own separate artifact folder.
* **Choosing CPU vs. GPU:** You can run this workshop on a standard **CPU** or switch to a **GPU** (via **Runtime → Change runtime type** in Colab); a GPU generally trains faster, though it often comes with stricter usage limits and tighter availability. `NOTE` - changing a runtime will erase your local files.
* **If Things Go Wrong (`NameError`, shape errors, or stale behavior):** Usually this means cells were run out of order or a function/model class was edited without re-running downstream cells. Re-run the edited cell (`Shift + Enter`), re-run any cells below it that create data splits or models, or use **Runtime → Restart**.

---

# Phase 1: Implement Encoding & Establish a Baseline

**Goal:** Encode the source data for sequence labeling, and run the notebook cells one by one to get a working baseline.

## Step 1.1: Implement `encode_bio_sequence`
Before running the full pipeline, locate `encode_bio_sequence` in the `ENCODE` cell and complete its `# TODO` so each verb form's characters align with its 6 morphological slots (`prefix`, `person`, `version`, `root`, `pfsf`, `suffix`) in BIO format (`B-<SLOT>`, `I-<SLOT>`, or `O`). Your function receives a form and dictionary of morphological tags; it should then return a list of form characters and a list of BIO-tags. See the [examples](?id=worked-examples-input-form-morpheme-slots-amp-bio-tags).
* **Purpose:** Every training batch and evaluation metric depends on clean character-to-tag alignment—getting `encode_bio_sequence` right early prevents downstream shape or label mismatches.
* **Quick check after editing:** Run the `SETUP`, `LOAD`, and `ENCODE` cells in order. Ensure all the tests pass in the printed output of the `ENCODE` cell. If any tests fail, update your `encode_bio_sequence` function, rerun the `ENCODE` cell, and repeat until all the tests in the printed output pass.

## Step 1.2: Run Notebook Cells One by One Through `RUN`
Work top-to-bottom and run each cell up until `RUN` **one at a time** (`Shift + Enter`). So that you can quickly understand what is going on without reading each line of code carefully, each cell has a descriptive summary at the top, all functions include docstrings, and some cells also print some output after being run:
* **LOAD**: shows how many rows were loaded, how many remain after filtering out bad data, and the split sizes between train, validation, and test sets. It also shows one sample row.
* **ENCODE**: checks that the encoding and decoding functions work as expected for 3 given input forms and attributes. If any test fails, correct your `encode_bio_sequence` function until all tests pass. If you get stuck, ask for help or copy the code from the [Completed Reference Notebook](https://colab.research.google.com/drive/1MR_8zCVxuHfhuFoG6wIcSJ8iJdyZW5j_?usp=sharing).
* **MODEL & DATA PIPELINE**: shows how the input data is transformed from characters into numbers for training. Within a batch of verbs, all are padded to be the same length as the longest verb.
* **EVALUATE**: Defines the functions for calculating metrics, generating plots, and understanding how the model is performing.
* **TRAIN**: Sets up a full training run.
* **RUN**: Runs training with adjustable parameters and prints and saves evaluation metrics.

---

# Phase 2: Interpret Training Output & Artifacts

**Goal:** Learn how the model performed, understand how it works internally at each step, and diagnose where it struggles by inspecting your `RUN` output and saved run files in the Colab **File Browser** (left sidebar -> Folder icon).

## Artifact Summary: What Each Saved File Is & Why We Keep It

* **`step_first_step_scores.csv` & `step_last_step_scores.csv`:** Capture per-character tag scores (`gold_score` and label columns) at the start and end of training.
* **Step loss & weight-update logs:** Print character loss (`logsumexp - gold_score`), batch loss, gradients, and weight deltas at `first_step` and `last_step` in the `RUN` output.
* **`metrics.json`:** Saves run configuration (`config`), sequence/slot metrics (`exact_match`, non-empty slot precision/recall/F1, per-slot accuracies), compute cost, and invalid BIO transition counts/rates.
* **`history.json` & `training_curves.png`:** Store and plot epoch-by-epoch `train_loss` and `val_f1` so you can spot convergence, overfitting, and the peak validation epoch.
* **`errors.csv`:** Lists test examples where predicted segmentation differed from gold segmentation.
* **`confusion_matrix.csv`:** Cross-tabulates true (`gold_tag`) labels against predicted BIO tag columns across characters.

## Step 2.1: `step_first_step_scores.csv` & `step_last_step_scores.csv` — Character × Tag Logits

* **What it shows:**
  * **Rows:** Characters in the verb sequence.
  * **Columns:** BIO tags plus `gold_score`.
  * **Values (logits):** Raw, unnormalized scores before converting to probabilities or picking a tag; higher values show the model prefers that tag for that row's character.
  * **`gold_score`:** The logit for the true target tag on that character row.

* **Data snippet & commentary:**
  * `first_step` (before learning, across `ვიგზავნებოდეთ`):
    ~~~text
    char  B-PREFIX  I-PREFIX  B-PERSON  ...  B-ROOT  ...  B-SUFFIX  ...  gold_score
    ვ       -0.162    -0.094    -0.021  ...   0.052  ...     0.090  ...      -0.021
    ~~~
    On `'ვ'` (`B-PERSON`), `gold_score` (`-0.021`) is slightly behind rival tags like `B-SUFFIX` (`0.090`), typical of uninitialized weights (`-0.35` to `+0.23`).
  * `last_step` (after learning, on `აპატიებდი` / `ა-პატი-ებ-დი`):
    ~~~text
    char  B-PREFIX  ...  B-VERSION  ...  B-ROOT  I-ROOT  B-PFSF  I-PFSF  B-SUFFIX  I-SUFFIX  gold_score
    ა        4.913  ...     14.274  ...   5.321   2.912  -6.999  -8.792    -8.238    -2.327      14.274
    პ       -2.753  ...     -0.397  ...  18.009   6.927  -8.416  -5.210   -10.266    -4.788      18.009
    ...
    ი       -9.472  ...     -1.125  ... -12.141  -1.681   2.407   3.166     4.461    16.098      16.098
    ~~~
    Each character's winning logit (`14.274`, `18.009`, ..., `16.098`) matches `gold_score` and sits well above rival tags.
* **Quick check:** Why are logits clustered near zero in `step_first_step_scores.csv`, and what does it mean when a row's highest tag score equals `gold_score` in `step_last_step_scores.csv`?
  <details>
  <summary>Show answer</summary>

  Weights start near zero with small random values, so early logits have little signal. When the highest logit on a row equals `gold_score`, the model's top choice matches the true target tag for that character.
  </details>

## Step 2.2: Step Loss & Weight Updates (`inspect_training_step = True` in `RUN`)

* **What it shows:** Printed in `RUN` when `inspect_training_step = True`, showing how a single character's prediction turns into a loss number and nudges a model weight:
  * **Gold logit vs. rivals:** The score for the true tag (`gold_score`) compared against competing tag logits on that character.
  * **Log-sum-exp (`logsumexp`):** A smooth, differentiable version of the highest score across all candidate tags—computed by exponentiating each tag logit, summing them, and taking the natural log. Because exponentials amplify larger scores, it sits just above the top tag score and acts like a "soft maximum" of all tags.
  * **Cross-entropy loss (`logsumexp - gold_score`):** Measures how far the true tag trails the overall score pool (lower is better; `0` means `gold_score` dominates). Big gaps produce high loss early; confident matches produce near-zero loss later.
  * **Batch loss:** The average loss across the batch of verbs in that step, giving the overall error signal for the step.
  * **Gradient (`grad`) & learning rate (`lr`):** Backpropagation computes `grad` (which direction and how steeply changing a weight affects loss); `lr` scales the step size so updates aren't too wild or too slow.
  * **Weight update (`delta`, `before` → `after`):** How much a sample weight actually changed on that step (`after - before`), shrinking as predictions become confident.
* **Data snippet & commentary:**
  * `[first_step]`:
    ~~~text
    1. Character & target : char='ვ', gold_tag='B-PERSON' (id=0)
    2. Gold logit    : -0.0212
    3. Top rival scores   : B-SUFFIX=0.090, B-ROOT=0.052, B-PFSF=0.033
    4. Log-sum-exp (all)  : 2.5162
    5. Char loss          : logsumexp - gold_score = 2.5162 - -0.0212 = 2.5374
    6. Batch loss         : 2.5686

    Weight Update: classifier.weight[0, 0] before=-0.034907 -> after=-0.033907 (delta=+0.001000, grad=-0.001808, lr=0.001)
    ~~~
    Because `gold_score` (`-0.0212`) is lower than `logsumexp` (`2.5162`), character loss is `2.5374`, prompting a noticeable weight adjustment (`delta=+0.001000`).
  * `[last_step]`:
    ~~~text
    1. Character & target : char='ა', gold_tag='B-VERSION' (id=5)
    2. Gold logit    : 14.2739
    3. Top rival scores   : B-VERSION=14.274, B-ROOT=5.321, B-PREFIX=4.913
    4. Log-sum-exp (all)  : 14.2742
    5. Char loss          : logsumexp - gold_score = 14.2742 - 14.2739 = 0.0002
    6. Batch loss         : 0.0010

    Weight Update: classifier.weight[0, 0] before=0.093391 -> after=0.093472 (delta=+0.000082, grad=-0.000002, lr=0.001)
    ~~~
    Here `gold_score` (`14.2739`) is nearly equal to `logsumexp` (`14.2742`), so character loss (`0.0002`), gradient (`-0.000002`), and weight delta (`+0.000082`) are all tiny.
* **Quick check:** Suppose at a training step `gold_score` is much lower than `logsumexp`. What happens to character loss (`logsumexp - gold_score`), and why does that matter for learning?
  <details>
  <summary>Show answer</summary>

  Character loss is larger when `gold_score` trails `logsumexp`. A higher loss creates a stronger signal during backpropagation to push `gold_score` up relative to competing tags on future steps.
  </details>

## Step 2.3: `metrics.json` — Run Configuration, Slot/Sequence Metrics & BIO Validity

* **What it shows:**
  * **`config`:** Run settings (`use_crf`, `epochs`, `batch_size`, `learning_rate`, `seed`) so you can trace how each score was produced.
  * **`exact_match`:** Percentage of whole verb forms where every single character tag matches the gold segmentation.
  * **Non-empty slot `precision`, `recall`, and `f1`:** Measures accuracy on populated morpheme slots (ignoring empty-to-empty matches so blank slots don't inflate scores).
    * **How `TP`, `FP`, and `FN` work for non-empty slots:**
      * **True Positive (`TP`):** The model predicts the exact non-empty morpheme that belongs in that slot.
      * **False Positive (`FP`):** The model predicts a non-empty morpheme when the gold slot is empty.
      * **False Negative (`FN`):** The gold slot has a non-empty morpheme, but the model leaves it empty.
      * **Wrong morpheme in a slot:** If the model predicts a *different* non-empty morpheme (e.g., `"კეთე"` instead of `"კეთ"`), it counts as **both** an `FP` (wrong predicted string) and an `FN` (missed gold string).
    * **Formulas:**
      * **Precision (`TP / (TP + FP)`):** Share of predicted non-empty slots that are right.
      * **Recall (`TP / (TP + FN)`):** Share of true non-empty slots found.
      * **F1 (`2 * P * R / (P + R)`):** Harmonic mean of precision and recall.
    * **Sample `non_empty_slot_prf` calculation:**

      | Slot | Gold | Predicted | Result | Why |
      | :--- | :--- | :--- | :---: | :--- |
      | `prefix` | `"გა"` | `"გა"` | `TP` | Exact match on non-empty slot |
      | `person` | `"ვ"` | `"ვ"` | `TP` | Exact match on non-empty slot |
      | `version` | `"ა"` | `""` | `FN` | Missed a true non-empty morpheme |
      | `root` | `"კეთ"` | `"კეთე"` | `FP`, `FN` | Wrong morpheme in non-empty slot (`"ე"` pulled into root; counts as both `FP` and `FN`) |
      | `pfsf` | `"ებ"` | `"ბ"` | `FP`, `FN` | Wrong morpheme in non-empty slot (`"ე"` left root; counts as both `FP` and `FN`) |
      | `suffix` | `""` | `"დი"` | `FP` | Predicted morpheme on an empty gold slot |

      `TP = 2`, `FP = 3`, `FN = 3` → **Precision** = `2 / 5 = 40.00%`, **Recall** = `2 / 5 = 40.00%`, **F1** = `40.00%`.
  * **Per-slot accuracies (`slot_acc_*`):** Individual accuracy across the six Georgian slots (`prefix`, `person`, `version`, `root`, `pfsf`, `suffix`), showing which morphemes are easiest or hardest to segment.
  * **Runtime & step stats (`total_train_time_sec`, `avg_step_time_ms`, `total_steps`):** Compute cost and training speed for the run.
  * **`invalid_bio_transitions` & `invalid_transition_rate_pct`:** Count and percentage of adjacent tag pairs that break BIO rules (such as jumping straight into `I-<SLOT_X>` without starting with `B-<SLOT_X>`).

* **Data snippet & commentary:**
  ~~~text
  "config": { "use_crf": false, "epochs": 3, "batch_size": 16, "learning_rate": 0.001, "seed": 42 }
  "exact_match": 89.88
  "non_empty_slot_precision": 95.05, "non_empty_slot_recall": 95.7, "non_empty_slot_f1": 95.37
  "slot_acc_prefix": 95.04, "slot_acc_person": 96.51, "slot_acc_version": 95.12
  "slot_acc_root": 91.76, "slot_acc_pfsf": 98.56, "slot_acc_suffix": 97.51
  "total_train_time_sec": 117.11, "avg_step_time_ms": 20.07, "total_steps": 5835
  "invalid_bio_transitions": 155, "invalid_transition_rate_pct": 0.45
  ~~~
  `non_empty_slot_f1` (`95.37`) is noticeably higher than `exact_match` (`89.88`) because a single character or boundary slip invalidates the entire verb. `slot_acc_root` (`91.76`) trails regular affixes like `pfsf` (`98.56`), and `"use_crf": false` leaves `155` invalid BIO transitions (`0.45%`).
* **Quick check:** Why is `exact_match` (`89.88`) lower than `non_empty_slot_f1` (`95.37`), and why does a single boundary slip like `"კეთე"` vs. `"კეთ"` affect both precision and recall?
  <details>
  <summary>Show answer</summary>

  `exact_match` requires every character in a verb to be right, so getting most slots right still counts as a whole-word miss, whereas slot metrics credit the slots that are right. Predicting `"კეთე"` instead of `"კეთ"` produces a wrong predicted string (`FP`) and misses the true morpheme (`FN`), lowering both precision and recall.
  </details>

## Step 2.4: `history.json` & `training_curves.png` — Epoch Curves & Peak Validation

* **What it shows:** Tracks `train_loss` and validation slot F1 (`val_f1` / `val_slot_f1`) across epochs (logged as `[YYYYMMDD_HHMMSS_run_name] Epoch XX/YY | train_loss=... | val_slot_f1=...`). Ideally `train_loss` falls steadily while `val_slot_f1` rises and levels off; if `train_loss` keeps dropping while `val_slot_f1` dips, the model is starting to overfit, which is why we keep the best validation checkpoint rather than the final epoch.
* **Data snippet & commentary:**
  ~~~text
  "epoch": [1, 2, 3]
  "train_loss": [0.1023, 0.0094, 0.0051]
  "val_f1": [96.99, 97.31, 96.72]
  ~~~
  `train_loss` drops sharply from `0.1023` to `0.0051` across the three epochs, while `val_f1` peaks at Epoch 2 (`97.31%`) and dips slightly at Epoch 3 (`96.72%`).
* **Quick check:** In this run, `train_loss` is lowest at Epoch 3 (`0.0051`), yet `val_f1` is highest at Epoch 2 (`97.31%`). Why shouldn't you automatically pick the last epoch's weights?
  <details>
  <summary>Show answer</summary>

  Lower `train_loss` at Epoch 3 alongside a drop in `val_f1` signals slight overfitting to the training set—the model fits training examples even more tightly while generalizing slightly worse on unseen validation data.
  </details>

## Step 2.5: `errors.csv` — Concrete Word & Boundary Mistakes

* **What it shows:** Lists test words where the predicted segmentation differs from the gold segmentation, along with `mismatched_slots` and top error patterns. Without a CRF enforcing slot progression (`prefix -> person -> version -> root -> pfsf -> suffix`), boundaries can shift or jump slots.
* **Data snippet & commentary:**
  ~~~text
  Top mismatched_slots counts: root,suffix (72), prefix,version (56), person,version,root (53), root,pfsf (43), prefix,root (40)

  form           gold_segmentation   pred_segmentation    mismatched_slots
  ვატყობინებთ    -ვ-ა-ტყობინ-ებ-თ    -ვ-ა-ტყობი-ებ-ნთ     root,suffix
  აღწევ         --ა-ღწ-ევ-         ა---ღწ-ევ-           prefix,version
  ვვარცხნი      -ვ--ვარცხნ-ი-      -ვვ-ა-რცხნ-ი-        person,version,root
  ~~~
  Across `394` error rows, `root,suffix` (`72`) and `prefix,version` (`56`) are most common. In `ვატყობინებთ`, `'ნ'` moves out of `root` (`"ტყობინ"` -> `"ტყობი"`) into `suffix` (`"თ"` -> `"ნთ"`), skipping `pfsf` (`"ებ"` -> `""`). In `ვვარცხნი`, early character grouping shifts across `person`, `version`, and `root`.
* **Quick check:** Look at `აღწევ` (`gold: --ა-ღწ-ევ-` vs. `pred: ა---ღწ-ევ-`). How does a misplaced slot boundary here affect neighboring slots even if the characters themselves stay in order?
  <details>
  <summary>Show answer</summary>

  Putting `'ა'` in `prefix` instead of `version` makes both slots wrong (`prefix` gets a character when it should be empty, and `version` is left empty when it should have `'ა'`), showing how one boundary shift can cause paired slot errors (`prefix,version`).
  </details>

## Step 2.6: `confusion_matrix.csv` — Character Tag Mix-Ups

- **What it shows:** A character-level table where rows (`gold_tag`) are true tags and columns are predicted tags. Diagonal entries are correct predictions; off-diagonal entries show which specific tags get confused with one another.
- **Data snippet & commentary:**
  ~~~text
  gold_tag   B-PERSON  B-PFSF  B-PREFIX  B-ROOT
  B-PERSON       1738       0        18       0
  B-PFSF            0    2409         0       0
  B-PREFIX          0       0      2138       0
  B-ROOT           99       0         0    3715
  ~~~
  Diagonal counts are strong (such as `2409` for `B-PFSF` and `3715` for `B-ROOT`), while off-diagonal cells pinpoint specific confusions—most notably `99` `B-ROOT` characters predicted as `B-PERSON` and `18` `B-PERSON` characters predicted as `B-PREFIX`.
- **Quick check:** Look across the `B-PREFIX` row and down the `B-PREFIX` column in this snippet. What do those two slices tell you about how the model behaved on `B-PREFIX`?
  <details>
  <summary>Show answer</summary>

  Reading across the `B-PREFIX` row shows `2138` correct predictions and `0` mistakes on other shown columns (`2138` true `B-PREFIX` characters in this slice were all predicted as `B-PREFIX`). Reading down the `B-PREFIX` column shows `18` false positives from the `B-PERSON` row—meaning `18` true `B-PERSON` characters were mislabeled as `B-PREFIX`.
  </details>

## Step 2.7: Inspect Your Own `baseline_starter` Output & Artifacts
Open your saved files from `baseline_starter` (or check `samples/initial/`) and note:

* **Step inspection (`step_*_scores.csv`):** Pick one character row at `[last_step]`, confirm whether the highest-scoring tag matches `gold_score`, and compare how `loss`, `grad`, and `delta` change from `[first_step]` to `[last_step]` in the printed output.
* **Epoch dynamics (`train_loss` vs. `val_slot_f1`, `history.json`, & `training_curves.png`):** Find your `[YYYYMMDD_HHMMSS_baseline_starter]` prefix, identify the peak `val_slot_f1` epoch, and check whether `train_loss` keeps falling after `val_slot_f1` peaks.
* **Final summary & test metrics (`metrics.json`):** Compare `exact_match` against `non_empty_slot_f1`, spot the highest- and lowest-scoring slots, and record `invalid_bio_transitions`.


---

# Phase 3: Iterate, Add CRF & Scale Up

**Goal:** Test targeted improvements one at a time—fixing data leakage, filtering noisy rows, enabling verb metadata, tuning hyperparameters, adding a CRF layer, and scaling up data—while tracking how each change affects accuracy and training time.

In each step below, make **only** the targeted change for that step first so you can isolate its effect. Once you update the cell, change `run_name` in `RUN` to the suggested name and re-run the `RUN` cell. Observe how the output changes each time.

## Step 3.1: Fix Split Data Leakage (`split_dataset`)
- **Where to look:** `split_dataset` (`LOAD` cell).
- **What to do:** Switch from `split_dataset_randomly` to `split_dataset_by_verb_id`.
- **Why:** A single Georgian verb lemma produces many inflected forms sharing the same root and stem behavior. Random row-level splitting causes **data leakage**—accidentally giving the model clues from evaluation data during training—by putting inflected siblings of the same verb into both train and evaluation splits.
- **Train vs. Validation vs. Test:**
  - **Train:** The examples the model updates its weights on.
  - **Validation:** Held-out examples checked during training (`val_slot_f1`, best checkpoint) to gauge generalization without touching the final test set.
  - **Test:** The final untouched benchmark evaluated after training. Grouping by `verb_id` holds out entire verbs in validation/test so the model is tested on **unseen verbs**, not just unseen inflections of verbs it already memorized.
- **Rerun:** Update the `LOAD` cell, rerun it and examine the cell's output. Then set `run_name` in `RUN` to `split_by_verb_id`, and rerun `RUN`. *(Expect scores to drop—that's a more honest baseline on unseen verbs.)*

## Step 3.2: Eliminate Vocabulary Leakage (`build_bio_vocabularies`)
- **Where to look:** `build_bio_vocabularies` (`MODEL AND DATA PIPELINE` cell).
- **What to do:** Build `vocab_source_df` strictly from `train_df` instead of combining `train_df`, `val_df`, and `test_df`.
- **What vocabularies are & why this matters:** A **vocabulary** is the lookup table mapping characters, tags, or metadata values to integer IDs for the model (with `<UNK>` for unseen items). Fitting on validation/test introduces **data leakage** from held-out splits into the training setup and hides how `<UNK>` handles genuinely unseen symbols at evaluation time.
- **Rerun:** Update the `MODEL AND DATA PIPELINE` cell, rerun it and examine the cell's output. Then set `run_name` in `RUN` to `train_only_vocab`, and rerun `RUN`. *(Again, scores may drop, but it's a more honest evaluation.)*

## Step 3.3: Filter Noisy Input Data (`filter_noisy_input_data`)
- **Where to look:** `filter_noisy_input_data` (`LOAD` cell).
- **What to do:** Inspect `errors.csv` in the `experiments` folder. Do you notice any bad input data? Using what you find, update `filter_noisy_input_data`. If you need a hint, see the docstring comment in the filter function or the completed notebook.
- **Why:** As you saw in `errors.csv`, malformed or bad input confuses the model and degrades performance.
- **Rerun:** Update the `LOAD` cell, rerun it and examine the cell's output. Then set `run_name` in `RUN` to `clean_data`, and rerun `RUN`. How did filtering out the bad input data affect the model? How do you know?


## Step 3.4: Enable Verb Grammatical Metadata (`_BaseBioTagger._encode_sequence_states`)
- **Where to look:** `_BaseBioTagger._encode_sequence_states` (`MODEL AND DATA PIPELINE` cell).
- **What to do:** Remove the outer `torch.zeros_like(...)` wrappers around `screeve_seq`, `subject_seq`, and `class_seq`.
- **Why:** Characters alone can be ambiguous (for example, telling a version vowel apart from a root-initial vowel). Giving the model screeve, subject agreement, and verb class adds grammatical context so it can disambiguate slots more reliably.
- **Rerun:** Update the `MODEL AND DATA PIPELINE` cell, rerun it and examine the cell's output. Then set `run_name` in `RUN` to `with_metadata`, and rerun `RUN`. Did adding the metadata improve the model?

## Step 3.5: Hyperparameters
- **Where to look:** `RUN` cell.
- **What to do:** Adjust `learning_rate` (e.g., `1e-3`) and `batch_size` (e.g., `32`) in `RUN` while keeping everything else fixed.
- **Why tune hyperparameters:** Before changing model structure (like adding a CRF) or scaling up data, tuning `learning_rate` and `batch_size` helps make sure the optimizer is moving cleanly and efficiently without taking steps that are too wild or too timid.
- **What each parameter does:**
  - **`learning_rate` (`lr`):** Sets how big each weight update step is along the loss gradient. Too high and loss can bounce, spike, or plateau noisily; too low and training crawls or gets stuck early.
  - **`batch_size`:** Sets how many verb examples are processed together before computing a gradient update. Smaller batches give noisier updates (which can sometimes help escape sharp minima) at lower throughput; larger batches give smoother gradients and faster epoch runtime, though very large batches can sometimes generalize slightly worse if left unadjusted.
- **What to look for in results:**
  - **Training stability & speed (`train_loss`, `avg_step_time_ms`, `total_train_time_sec`):** A smooth, steady drop in `train_loss` without jagged spikes or `NaN`s, alongside faster or cleaner step/epoch timing as `batch_size` changes.
  - **Generalization (`val_slot_f1`, `non_empty_slot_f1`, `exact_match`):** Higher validation/test slot F1 and exact match—or a cleaner `val_slot_f1` curve across epochs—rather than just a lower training loss on memorized examples.
  - **Trade-offs:** If `train_loss` drops faster or smoother with a slightly higher `val_slot_f1` (or similar accuracy in less time), the change helped; if `train_loss` jumps around or `val_slot_f1` drops, dial back or test a more conservative setting.
- **Rerun:** Set `run_name` in `RUN` to `tuned_params` and rerun `RUN`. Did your results improve?

## Step 3.6: Enable CRF Layer
- **Where to look:** `RUN` cell.
- **What to do:** Set `use_crf = True` in `RUN` and `inspect_training_step = True` so you can see the CRF transition table in action.
- **What the CRF transition table does:** A **Conditional Random Field (CRF)** builds on top of the per-character **emission scores** (the character-by-tag logits from the network, which score each character/tag pair on its own). Instead of scoring every character in isolation, the CRF adds **transition scores** (`from_tag -> to_tag`) between adjacent characters and scores the **whole-word tag sequence** together. In Georgian BIO tagging, valid structure rules apply—such as `I-<SLOT_X>` always coming after `B-<SLOT_X>` and slots always progressing in order (`prefix` -> `person` -> `version` -> `root` -> `pfsf` -> `suffix`). Rather than hardcoding these rules, the CRF **learns transition weights from training data** to reward valid sequence flow and penalize impossible jumps.

- **Worked example—reading the transition table in a CRF run (`samples/with_crf/`, including `step_first_step_transitions.csv` and `step_last_step_transitions.csv`):**
  * **At `first_step` (untrained):** Transition scores start near zero (`-0.099` to `+0.096`), with `batch_loss=24.3880` and little preference for valid BIO order yet.
  * **At `last_step` (learned):** The model learns positive scores for valid continuations and slot advances, and negative scores for invalid jumps (see scores below for examples):
    ~~~text
    B-PREFIX -> I-PREFIX : +0.389   |  B-PREFIX -> B-PREFIX : -0.543
    B-ROOT   -> I-ROOT   : +0.571   |  B-ROOT   -> I-PREFIX : -0.912
    I-ROOT   -> B-PFSF   : +0.316   |  I-ROOT   -> I-PFSF   : -1.179
    I-ROOT   -> B-SUFFIX : +0.410   |  I-ROOT   -> I-SUFFIX : -1.140
    B-SUFFIX -> I-SUFFIX : +0.813   |  B-SUFFIX -> B-SUFFIX : -1.451
    ~~~

- Adding a CRF layer enforces valid BIO label transitions across neighboring characters rather than predicting each position independently. Across **38,064** test characters, off-diagonal errors fall from **875** (`samples/initial`) to **740** (`samples/with_crf`), improving sequence exact match and slot F1 while removing invalid transitions and major boundary confusions. See `confusion_matrix.csv` in each sample folder for full matrices.

| Metric | Without CRF (`samples/initial`) | With CRF (`samples/with_crf`) | Change |
| :--- | :---: | :---: | :---: |
| `exact_match` | `89.88%` | `92.71%` | `+2.83%` |
| `non_empty_slot_f1` | `95.37%` | `96.63%` | `+1.26%` |
| Invalid BIO transitions | `155` (`0.45%`) | `29` (`0.08%`) | `-126` (`-81%`) |
| Total off-diagonal errors | `875` | `740` | `-135` (`-15%`) |

| Tag Confusion (`gold -> pred`) | Without CRF | With CRF | Delta |
| :--- | :---: | :---: | :---: |
| `B-ROOT -> B-PERSON` | `99` | `48` | `-51` (`-51.5%`) |
| `I-ROOT -> I-SUFFIX` | `40` | `12` | `-28` (`-70.0%`) |
| `I-ROOT -> B-VERSION` | `56` | `30` | `-26` (`-46.4%`) |
| `I-PREFIX -> B-ROOT` | `91` | `75` | `-16` (`-17.6%`) |
| `B-PERSON -> B-PREFIX` | `18` | `7` | `-11` (`-61.1%`) |
- **Rerun:** Set `run_name` in `RUN` to `with_crf` and rerun `RUN`. How did `invalid_bio_transitions` and overall model performance change?


## Step 3.7: Scaling Up
- **Where to look:** In the `LOAD` and `RUN` cells.
- **What to do:** Remove the row cap (`.head(1000)`) in `LOAD` to train on the full cleaned dataset, and increase `epochs` (e.g., `5`) in `RUN`.
- **Why:** More training verbs reduce root memorization and improve generalization to unseen roots, while enough epochs let the model converge cleanly (just watch `val_slot_f1` / training curves for any late-epoch dip). This can improve the model at the cost of more training time.
- **Rerun:** Set `run_name` in `RUN` to `full_data_5ep` and rerun `RUN`. How did the model performance change? When did the `val_slot_f1` peak? How much extra training time was required?

---

# Phase 4: Compare Runs & Test Predictions

**Goal:** Compare your runs side by side to weigh accuracy and generalization gains against training time, then run custom Georgian verbs through your trained models.

## Step 4.1: Compare runs 
* **Compare runs side by side:** Run the `COMPARE` cell (or compare `metrics.json` across your `experiments/<run_name>/` folders) to inspect the printed table and the three-panel chart showing **Slot F1**, **Exact Match**, and **Training Time** across runs:
   - `baseline_starter`: The initial training run.
   - `split_by_verb_id`: Switches from random row splits to grouping by `verb_id`. *Expected impact:* Lower, more honest scores on unseen verbs because inflected siblings are no longer leaked across splits.
   - `train_only_vocab`: Builds vocabularies strictly from `train_df` instead of all splits combined. *Expected impact:* Prevents vocabulary leakage and exercises `<UNK>` handling on unseen symbols, potentially slightly lowering or stabilizing scores.
   - `clean_data`: Filters out blank, multi-word, and malformed segmentation rows. *Expected impact:* Cleaner training targets and more reliable evaluation metrics with structural noise removed.
   - `with_metadata`: Enables `screeve`, `subject`, and `verb_class` features. *Expected impact:* Better slot disambiguation from grammatical context, with a small compute cost.
   - `tuned_params`: Adjusts `learning_rate` and `batch_size`. *Expected impact:* Smoother convergence or faster step/epoch timing depending on the chosen values.
   - `with_crf`: Enables CRF sequence decoding (`use_crf = True`). *Expected impact:* Fewer invalid BIO transitions and stronger sequence consistency, with higher per-step/total training time.
   - `full_data_5ep`: Removes the row cap to train on the full cleaned dataset across more epochs. *Expected impact:* Better generalization to unseen roots and higher accuracy/exact match, at the cost of longer training time.
   - *How to read the comparison:* Compare gains in `non_empty_slot_f1` and `exact_match` against `total_train_time_sec` at each step.

> **Note on results:** In order to minimize training time during the workshop, we waited until the end to train on the full dataset and add more epochs. As a result, some of the steps (eg `clean_data`, `with_crf`) may not show the true impact of your changes. If you have time, do a few more runs to see the real impact. You could try setting `use_crf = False` with the full dataset, and separately resetting your `filter_noisy_input_data` function to just return `df.copy()`. Then try rerunning the `COMPARE` cell to see the results. Alternatively, see the `samples/full_workshop/` sample files.


## Step 4.2: Use your model
* **Try custom verbs in `PREDICT`:**
   - Run `PREDICT` to see how your model segments the built-in `SAMPLE_VERBS` (`გავაკეთებდი`, `ვწერ`, `დაწერ`, `შევჭამოთ`, `ხატავს`), then add your own Georgian verb entries to `SAMPLE_VERBS` (and optionally pass `screeve`, `subject`, or `verb_class`) to see character-level BIO tags and reconstructed 6-slot segmentations. You can also change which model weights to use by updating the `SELECTED_MODEL` variable.

---

# Summary

## Practical ML Skills You Practiced

By walking from a simple baseline to a full, tuned model—and testing predictions on your own examples—you practiced the core habits of applied machine learning:

* **Structuring data for learning:** How you encode inputs and targets sets the foundation for what any model can learn.
* **Looking inside training:** Watching scores, loss values, parameter updates, and learning curves demystifies how models actually improve step by step.
* **Ensuring trustworthy evaluation:** Cleaning noisy data, preventing leakage across splits, and isolating preprocessing keep your metrics honest.
* **Using diagnostics to guide changes:** Confusion matrices, error examples, and validation curves turn raw scores into clear hypotheses for what to try next.
* **Testing proven strategies & weighing trade-offs:** Knowing when to add domain features, use specialized layers (like a CRF), tune hyperparameters, or scale up data—while balancing accuracy against compute cost—transfers directly to any ML problem you tackle next.

## Suggested Next Steps
Want to keep building after the workshop? Here are a few directions to explore:

* **Enforce Hard Structural Constraints (Constrained / Masked Viterbi Decoding):** A standard CRF learns *soft* transition weights, so rare invalid sequences can still slip through. You can add hard transition masks (or a finite-state automaton) during Viterbi decoding so the model is guaranteed to emit **at most one `B-<SLOT>` per morpheme** and follow strict slot order (`prefix -> person -> version -> root -> pfsf -> suffix`).
* **Analyze Error Clusters & Data Augmentation:** Group remaining errors in `errors.csv` by verb class or screeve, and test targeted data augmentation or class weighting on underrepresented verb paradigms.
* **Try a new encoding/decoding strategy:** Instead of using BIO-SLOT labels, try encoding the input characters just using their SLOT (drop the B/I/O-prefix), or try BILO-SLOT where L stands for last character in a slot.
* **Try Sequence-to-Sequence (Seq2Seq) Transformers:** Instead of tagging characters in place, use a totally new architecture to frame morphological analysis as text-to-text generation (e.g., ByT5, mT5, or a character-level encoder–decoder Transformer) that maps a surface verb directly to a segmented string or lemma + grammatical features—especially useful when surface sound changes (morphophonology) alter underlying morphemes.
* **Joint Segmentation & Morphological Tagging (Multi-Task Learning):** Reverse the metadata direction—instead of feeding `screeve`, `subject`, and `verb_class` *into* the model, train a second prediction head to **predict** those grammatical attributes alongside the BIO tags.
* **Dive Deeper into the code:** Go through the Colab notebook and try to understand the lower level details.

---

# Thanks for joining!

---

## Quick Glossary of Workshop Terms

* **BIO Tagging:** Labeling each character as `B-<SLOT>` (start of a morpheme), `I-<SLOT>` (continuation of that morpheme), or `O` (outside any labeled slot).
* **Screeve:** A Georgian verb tense/aspect/mood paradigm grouping (often translated/treated like tense-aspect).
* **Logits / Emissions:** Raw, unnormalized scores output by the model for each label before converting to probabilities or decoding a sequence.
* **Gold Score / Gold Tag:** The ground-truth target label and the model's score for that true label.
* **Log-Sum-Exp (`logsumexp`):** A smooth approximation of the maximum score across candidate tags, used with `gold_score` to compute cross-entropy loss (`logsumexp - gold_score`).
* **Loss (`train_loss` / `batch_loss`):** A number measuring how wrong the model's predictions are; lower means closer to the gold targets.
* **Backpropagation & Gradient (`grad`):** The process of tracing loss backward through the network to find how changing each weight affects the loss (`grad` shows direction and steepness).
* **Learning Rate (`lr`):** A hyperparameter controlling how big each weight update step is along the gradient.
* **Batch Size:** How many examples are grouped together before computing a gradient update step.
* **Epoch:** One full pass over the training dataset.
* **Overfitting vs. Underfitting:** Overfitting happens when a model memorizes training data and validation performance peaks then dips; underfitting happens when it hasn't learned enough patterns yet to score well.
* **Exact Match:** Percentage of entire verb forms where every single character's predicted tag matches the gold sequence.
* **Precision, Recall, and F1 (Non-Empty Slots):** Precision is the share of predicted non-empty slots that are right; recall is the share of true non-empty slots found; F1 is their harmonic mean.
* **Data Leakage:** When information from validation/test data—or inflected forms of the same verb (`verb_id`) or held-out vocabulary—leaks into training/setup, making evaluation scores overly optimistic.
* **Vocabulary & `<UNK>`:** The lookup mapping symbols/features to integer IDs, using `<UNK>` for unseen items not present in the training vocabulary.
* **BiLSTM (Bidirectional LSTM):** A recurrent neural network using gated memory cells in both forward and backward directions so each character gets left and right context.
* **CRF (Conditional Random Field):** A sequence output layer that scores adjacent tag transitions (`from_tag -> to_tag`) and whole sequences together rather than predicting each character in isolation.
