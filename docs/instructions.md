# UG Machine Learning Workshop

**Learn practical machine learning by building, inspecting, and improving a real model.**

In this workshop, we use **Georgian verb segmentation** and **sequence tagging** as a hands-on example to build practical skills and fluency in core ML vocabulary that apply across many architectures and domains. Rather than treating a model as a mysterious "black-box" or writing heavy boilerplate from scratch, you will make targeted changes, see their effects firsthand, and gain confidence working with real models.

By the end, you will have practiced how to:
* **Structure data for learning:** Turn raw domain examples into clean inputs and targets a model can learn from.
* **See inside the training process:** Gain a deeper understanding of how models work by connecting core ML terms (*logits*, *loss*, *gradients*, *learning rate*, *batches*, *epochs*, and *F1 score*) to real numbers, model updates, and learning curves.
* **Ensure trustworthy results:** Use clean splits and proper data hygiene so you measure real generalization instead of accidentally inflating scores through data leakage.
* **Interpret results & diagnose failures:** Read metrics, confusion matrices, and error logs with confidence—and use what you find to guide your next fix.
* **Apply proven modeling strategies & compare trade-offs:** Test targeted improvements (such as adding context features, tuning parameters, or adding a CRF layer), scale up data, and weigh accuracy gains against training time.

---

## Acknowledgments & Thanks

* **Dr. Sulkhan Sulkhanishvili:** Thank you for the invitation to lead this workshop and share it with the UG community.
* **Elene Danelia & Mariam Buzhghulashvili:** Thank you for coordinating the room, schedule, social media invitations, and logistics behind the scenes.
* **Dr. Johnny Mtsariashvili:** Thank you for connecting me with Dr. Sulkhan, and going above and beyond to welcome my family to Georgia with kindness and generosity. I am thankful for your friendship.
* **You:** Thank you for being here!

---

## Table of Contents
See the left navigation bar to jump between sections or search this document.

---

## 1. A Practical Use of Machine Learning: Georgian Verb Segmentation

### Machine Learning at a High Level
Instead of writing explicit rules for every case, **machine learning** trains a model on input–output examples so it can learn patterns that generalize to unseen data. In practice, strong results depend just as much on clean data, honest train/test splits, and error analysis as on model architecture.

### Sequence Taggers
Many tasks don't assign a single label to an entire input—they assign a label to **each step in a sequence**, where surrounding context carries critical clues. A **sequence tagger** reads a sequence (here, characters in a word) and predicts a tag for each position, accounting for local context and valid tag transitions.

### The Georgian Application
**Georgian verbs** are a rich test case for sequence tagging because a single word packs tense/aspect (*screeve*), agreement, version vowels, prefixes, roots, and suffixes into a compact character sequence. Rather than treating machine learning as a black box, you will walk through the full workflow:

* **Encode data:** Map verb characters and 6 morphological slots into character-level **BIO tags**.
* **Inspect a training step:** Look at character-by-tag logits/emissions, loss, and weight updates in a baseline BiLSTM tagger.
* **Diagnose errors:** Read metrics, training curves, confusion matrices, and `errors.csv` to see *where* and *why* mistakes happen.
* **Iterate & compare:** Fix data leakage, filter noisy rows, add grammatical verb metadata, enable CRF decoding, and scale up training—measuring what actually helps.

> **Focus on understanding, not heavy coding:** The goal of this workshop is to build a clear mental model of how sequence labeling, data hygiene, and model choices behave in practice—not to write or read hundreds of lines of boilerplate code yourself. The notebook handles the plumbing so you can focus on targeted changes and what the results mean.

### Before You Start (Prerequisites)
* **Python basics:** Comfort reading simple Python functions, lists/dictionaries, and variable assignments helps, though you won't need to write heavy code from scratch.
* **No prior ML or Georgian required:** Key terms (like *logits*, *loss*, *data leakage*, and *CRF*) are explained as you go, and worked Georgian examples show how morphemes map to tags.
* **Colab & time:** Runs in a free browser-based Google Colab notebook; expect each training run to take roughly 1 to 3+ minutes depending on dataset size, epochs, and whether CRF is enabled.

---

## 2. BIO Tagging and Model Architecture

### How BIO Tagging Represents Georgian Verbs
Each Georgian verb form can be segmented into **6 ordered morphological slots**:
`prefix` – `person` – `version` – `root` – `pfsf` – `suffix`, eg. `გა-ვ-ა-კეთ-ებ-დი` or `-ვ--წერ--`

We can then transform verb forms into an array of characters and **BIO tags,** where
* **`B-<SLOT>` (Beginning):** The first character of a morpheme in `<SLOT>`, eg `B-ROOT`
* **`I-<SLOT>` (Inside):** Any subsequent character continuing that same `<SLOT>`, eg `I-ROOT`.
* **`O` (Outside):** Characters not belonging to any labeled slot (unused when all characters are accounted for).

Once we transform our data into this format, we can train a sequence tagging model to recognize the patterns and generalize to unseen data.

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
   * **Linear (Baseline):** Predicts each character's tag independently. Fast, but can emit impossible transitions (e.g., `I-ROOT` immediately after `B-PREFIX`).
   * **CRF (Conditional Random Field):** Learns transition scores between adjacent tags and decodes the globally highest-scoring valid tag sequence.

---

## 3. Links & Where to Get Help

* **Stuck, confused, or hit an error?** Raise your hand or just ask **Josh**—no question is too small!
* [Starter Notebook (Open in Colab)](https://colab.research.google.com/drive/1wGNxS2s9quBQpBAfzLYN_ifzsBJjgIUD?usp=sharing): Open this, File > Save a copy in Drive
* [Completed Reference Notebook (Open in Colab)](https://colab.research.google.com/drive/1MR_8zCVxuHfhuFoG6wIcSJ8iJdyZW5j_?usp=sharing): Use this to check your code and edits against a completed notebook.
* [GitHub Repository](https://github.com/joshm21/ug-ml/): See all code, files, and instructions.
* [Source Dataset](https://github.com/joshm21/ug-ml/tree/main/data): Inspect the source dataset from [Open Georgian](https://kartu-pro.github.io/resources/open-georgian/).
* [Sample Artifacts](https://github.com/joshm21/ug-ml/tree/main/samples): Use these if a runtime disconnects or you want to compare against reference outputs.

---

## 4. Google Colab Survival Guide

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

## 5. Phase 1: Implement Encoding, Run Cell-by-Cell & Inspect Training

**Goal:** Implement the BIO sequence encoder first, run the notebook cells one by one through `RUN` to establish a working baseline (`run_name = "baseline_starter"`), and read both the step-level logits/scoring output and the end-of-epoch summaries.

### Step 1A: Implement `encode_bio_sequence`
Before running the full pipeline, locate `encode_bio_sequence` in the `ENCODE` cell and complete its `# TODO` so each verb form's characters align with its 6 morphological slots (`prefix`, `person`, `version`, `root`, `pfsf`, `suffix`) in BIO format (`B-<SLOT>`, `I-<SLOT>`, or `O`). Your function receives a form and dictionary of morphological tags; it should then return a list of form characters and a list of BIO-tags. See the [examples](?id=worked-examples-input-form-morpheme-slots-amp-bio-tags).
* **Purpose:** Every training batch and evaluation metric depends on clean character-to-tag alignment—getting `encode_bio_sequence` right early prevents downstream shape or label mismatches.
* **Quick check after editing:** Run the `SETUP`, `LOAD`, and `ENCODE` cells in order. Ensure all the tests pass in the printed output of the `ENCODE` cell. If any tests fail, update your `encode_bio_sequence` function, rerun the `ENCODE` cell, and repeat until all the tests in the printed output pass.


### Step 1B: Run Notebook Cells One by One Through `RUN`
Work top-to-bottom and run each cell up until `RUN` **one at a time** (`Shift + Enter`) rather than clicking "Run all". Each cell has a description of the contents at the top. Some cells also print output so you can understand quickly what is going on without reading every line carefully:
* **LOAD**: shows how many rows were loaded, how many remain after filtering out bad data, and the split sizes between train, validation, and test sets. It also shows one sample row.
* **ENCODE**: checks that the encoding and decoding functions work as expected for 3 given input forms and attributes. If any test fails, correct your `encode_bio_sequence` function until all tests pass. If you get stuck, ask for help or copy the code from the [Completed Reference Notebook](https://colab.research.google.com/drive/1MR_8zCVxuHfhuFoG6wIcSJ8iJdyZW5j_?usp=sharing).
* **MODEL & DATA PIPELINE**: shows how the input data is transformed from characters into numbers for training. Within a batch of verbs, all are padded to be the same length as the longest verb.
* **EVALUATE**: Defines the functions for calculating metrics, generating plots, and understanding how the model is performing.
* **TRAIN**: Sets up a full training run.
* **RUN**: Runs training with adjustable parameters and prints and saves evaluation metrics.


### Step 1C: Reading the Training Step (`characters x labels` Logits & Scoring Lines)
> **Want to see real numbers first?** If the terms below feel abstract at first glance, jump ahead to **Step 1E** for a full, concrete example output—then come back here as you read your own training logs.
During inspection/training steps, the notebook prints a **`characters x labels` logits table** followed by a **loss breakdown and weight-update line**:
- **`characters x labels` logits table:**
  - **Rows = characters** in the verb sequence.
  - **Columns = BIO labels** (`B-PREFIX`, `I-PREFIX`, `B-PERSON`, ..., `O`), plus `gold_score` (the model's raw, unnormalized score—called a **logit**—for the true target label on that row).
  - **Cell values = logits** output by the network *before* converting scores into probabilities or picking a final tag. Higher values mean the model favors that label at that character position over rival labels on the same row.
- **Loss & weight-update lines below the table:** Show how raw logits turn into a mistake score (**loss**, where lower is better) and nudge model weights:
  - **Gold score vs. rival scores / `logsumexp`:** Compares the true (`gold`) tag's score against competing tag scores. **Log-sum-exp (`logsumexp`)** acts like a smooth version of the "strongest rival score" across tags, and `logsumexp - gold_score` gives the per-character **cross-entropy loss**. When rival tags score close to or above the gold tag, loss is high; when the gold tag leads by a wide margin, loss drops near `0`.
  - **Weight update (`before -> after`, `delta`, `grad`, `lr`):** **Backpropagation** traces the loss backward through the network to compute each weight's **gradient (`grad`)**, which points which direction to nudge the weight to lower loss. Multiplying by the **learning rate (`lr`)**, which controls step size, produces the change (`delta`) from `before` to `after`.

### Step 1D: Reading End-of-Epoch Lines
At the end of each epoch, `RUN` logs `[YYYYMMDD_HHMMSS_run_name] Epoch XX/YY | train_loss=... | val_slot_f1=...`:
- **Run ID prefix (`[YYYYMMDD_HHMMSS_run_name]`):** Combines a timestamp (`YYYYMMDD_HHMMSS`) with your `run_name` so repeated runs never collide and you can tell which experiment settings produced each line.
- **Epoch counter (`Epoch XX/YY`):** Shows which pass just finished out of the total configured epochs.
- **`train_loss` (What we want to see):** A **steady downward drop** across epochs, showing the optimizer is fitting the training sequences. Flat, rising, or `NaN` values point to a learning-rate issue, unstable training, or noisy data.
- **`val_slot_f1` (What we want to see):** Validation slot-level F1 score—**higher is better** (closer to `100%`). We want to see it **climb and stabilize** on held-out validation examples.
- **Comparing `train_loss` and `val_slot_f1` together:**
  - **Both improving (`train_loss` falling, `val_slot_f1` rising):** Healthy learning and generalization.
  - **High `train_loss` and low `val_slot_f1`:** Underfitting—the model needs more training epochs, better features (like verb metadata), or a cleaner setup.
  - **`train_loss` keeps shrinking toward near-zero while `val_slot_f1` peaks early and dips later:** Late-stage overfitting—more training is not always better, because the model can over-specialize to training examples past its best generalization point, which is why we save the best the model weights from the best epoch, not necessarily the last one.

### Step 1E: Worked Example — Full `RUN` Output Explained

Below is the full cell output from a 3-epoch training run (`20261203_062155_my_run_name`), followed by a section-by-section walkthrough with the relevant lines repeated right next to each note.

```text
 Running...

=== Step Inspection [first_step] | batch_loss=2.5686 ===
[Sample 0 Character x Tag Logits + gold_score]
      B-PREFIX  I-PREFIX  B-PERSON  I-PERSON  B-VERSION  I-VERSION  B-ROOT  I-ROOT  B-PFSF  I-PFSF  B-SUFFIX  I-SUFFIX      O  gold_score
char                                                                                                                                     
ვ       -0.162    -0.094    -0.021    -0.016     -0.075     -0.177   0.052  -0.215   0.033  -0.079     0.090    -0.031  0.011      -0.021
ი       -0.179    -0.005     0.001     0.035      0.010     -0.093   0.087  -0.182   0.147  -0.107     0.079    -0.005  0.078       0.010
გ       -0.233    -0.057     0.144    -0.065     -0.039     -0.052   0.099  -0.171   0.100  -0.133     0.162     0.011  0.021       0.099
ზ       -0.193    -0.062     0.140     0.001      0.039     -0.110   0.027  -0.284   0.031  -0.195     0.146     0.050  0.073      -0.284
ა       -0.188    -0.058     0.110    -0.001     -0.054     -0.077   0.166  -0.241   0.081  -0.109     0.234    -0.025  0.000      -0.241
ვ       -0.293    -0.148     0.040     0.034     -0.104     -0.246   0.182  -0.266   0.077  -0.101     0.072    -0.001  0.049      -0.266
ნ       -0.353    -0.124    -0.062     0.097     -0.030     -0.159   0.215  -0.300   0.096   0.009     0.058     0.043  0.005      -0.300
ე       -0.240    -0.018    -0.028     0.093     -0.087     -0.138   0.192  -0.235   0.102  -0.022     0.080     0.043  0.035       0.102
ბ       -0.253    -0.009    -0.095     0.076     -0.109     -0.162   0.181  -0.290   0.130  -0.061     0.039     0.011 -0.021      -0.061
ო       -0.221     0.013     0.038     0.056     -0.057     -0.051   0.118  -0.257   0.119  -0.038     0.110     0.036  0.059       0.110
დ       -0.169    -0.015     0.110    -0.041     -0.082     -0.103   0.096  -0.150   0.076  -0.060     0.024    -0.018  0.064      -0.018
ე       -0.200     0.023     0.144     0.075     -0.046     -0.112   0.140  -0.195   0.127  -0.049     0.050     0.023  0.083       0.023
თ       -0.189     0.001     0.165     0.193     -0.068     -0.137   0.216  -0.191   0.083  -0.055     0.129     0.069  0.155       0.069

[Loss Calculation Breakdown — Sample 0, First Non-Pad Character]
1. Character & target : char='ვ', gold_tag='B-PERSON' (id=0)
2. Gold logit    : -0.0212
3. Top rival scores   : B-SUFFIX=0.090, B-ROOT=0.052, B-PFSF=0.033
4. Log-sum-exp (all)  : 2.5162
5. Char loss          : logsumexp - gold_score = 2.5162 - -0.0212 = 2.5374
6. Batch loss         : 2.5686

[Weight Update: classifier.weight[0, 0]] before=-0.034907 -> after=-0.033907 (delta=+0.001000, grad=-0.001808, lr=0.001)
==========================================================

[20261203_062155_my_run_name] Epoch 01/03 | train_loss=0.1023 | val_slot_f1=96.99%
[20261203_062155_my_run_name] Epoch 02/03 | train_loss=0.0094 | val_slot_f1=97.31%

=== Step Inspection [last_step] | batch_loss=0.0010 ===
[Sample 0 Character x Tag Logits + gold_score]
      B-PREFIX  I-PREFIX  B-PERSON  I-PERSON  B-VERSION  I-VERSION  B-ROOT  I-ROOT  B-PFSF  I-PFSF  B-SUFFIX  I-SUFFIX      O  gold_score
char                                                                                                                                     
ა        4.913     0.176     0.032    -3.543     14.274     -2.553   5.321   2.912  -6.999  -8.792    -8.238    -2.327 -2.215      14.274
პ       -2.753    -2.225    -0.780    -3.834     -0.397     -3.618  18.009   6.927  -8.416  -5.210   -10.266    -4.788 -3.195      18.009
ა       -6.830    -3.702   -11.227    -6.370      0.903     -5.113  -3.476  15.610  -1.440  -9.791    -4.395    -3.071 -4.593      15.610
ტ       -7.024   -10.385    -9.759    -7.060     -7.930     -4.663   6.681  16.759  -3.025  -1.075    -9.613    -3.862 -4.895      16.759
ი       -9.213    -6.302   -12.525    -5.894     -1.378     -4.826  -8.521  13.881   7.246  -3.550     0.644    -4.824 -4.754      13.881
ე      -12.709    -7.879   -11.785    -6.044     -0.277     -3.973 -11.193   6.353  17.918  -0.563     4.794    -0.930 -3.972      17.918
ბ       -9.611   -11.824    -9.080    -3.422     -7.753     -3.123  -0.771   5.087   3.822  17.618    -2.023     0.718 -2.717      17.618
დ       -5.026    -7.739   -11.591    -4.114     -9.440     -2.554  -7.617   3.336  -0.298  -1.084    17.613     3.916 -2.899      17.613
ი       -9.472    -6.503    -7.594    -3.597     -1.125     -1.885 -12.141  -1.681   2.407   3.166     4.461    16.098 -1.931      16.098

[Loss Calculation Breakdown — Sample 0, First Non-Pad Character]
1. Character & target : char='ა', gold_tag='B-VERSION' (id=5)
2. Gold logit    : 14.2739
3. Top rival scores   : B-VERSION=14.274, B-ROOT=5.321, B-PREFIX=4.913
4. Log-sum-exp (all)  : 14.2742
5. Char loss          : logsumexp - gold_score = 14.2742 - 14.2739 = 0.0002
6. Batch loss         : 0.0010

[Weight Update: classifier.weight[0, 0]] before=0.093391 -> after=0.093472 (delta=+0.000082, grad=-0.000002, lr=0.001)
==========================================================

[20261203_062155_my_run_name] Epoch 03/03 | train_loss=0.0051 | val_slot_f1=96.72%

=== Run Complete ===

Run folder: experiments/20261203_062155_my_run_name

Best validation non-empty slot F1: 97.31%

Test metrics:
  exact_match: 89.88
  non_empty_slot_precision: 95.05
  non_empty_slot_recall: 95.7
  non_empty_slot_f1: 95.37
  slot_acc_prefix: 95.04
  slot_acc_person: 96.51
  slot_acc_version: 95.12
  slot_acc_root: 91.76
  slot_acc_pfsf: 98.56
  slot_acc_suffix: 97.51
  total_train_time_sec: 117.11
  avg_step_time_ms: 20.07
  total_steps: 5835
  invalid_bio_transitions: 155
  invalid_transition_rate_pct: 0.45

Saved files to run folder.
```

#### 1. What `[first_step]` Shows (Before the Model Has Learned)
```text
char  B-PREFIX  I-PREFIX  B-PERSON  ...  B-ROOT  ...  B-SUFFIX  ...  gold_score
ვ       -0.162    -0.094    -0.021  ...   0.052  ...     0.090  ...      -0.021

1. Character & target : char='ვ', gold_tag='B-PERSON' (id=0)
2. Gold logit    : -0.0212
3. Top rival scores   : B-SUFFIX=0.090, B-ROOT=0.052, B-PFSF=0.033
4. Log-sum-exp (all)  : 2.5162
5. Char loss          : logsumexp - gold_score = 2.5162 - -0.0212 = 2.5374
6. Batch loss         : 2.5686
[Weight Update: classifier.weight[0, 0]] before=-0.034907 -> after=-0.033907 (delta=+0.001000, grad=-0.001808, lr=0.001)
```
- **Near-zero logits:** Weights start randomly initialized, so every column sits close to `0` (`-0.35` to `+0.23` across the verb `ვიგზავნებოდეთ`).
- **Wrong top prediction & high loss:** On the first character `'ვ'` (whose true tag is `B-PERSON`), the gold logit (`-0.0212`) loses to rivals like `B-SUFFIX` (`0.090`), producing a high character loss (`2.5374`) and batch loss (`2.5686`).
- **Quick check:** On `'ვ'`, why do you think the model makes a large weight update (`delta=+0.001000`)?
  <details>
  <summary>Show answer</summary>

  Its gold tag (`B-PERSON`, logit `-0.0212`) trails rival tags like `B-SUFFIX` (`0.090`), producing high character loss (`2.5374`) and batch loss (`2.5686`), so backpropagation pushes a larger weight change to reduce that error.
  </details>

#### 2. What `[last_step]` Shows (After the Model Has Learned)
```text
char  B-PREFIX  ...  B-VERSION  ...  B-ROOT  I-ROOT  B-PFSF  I-PFSF  B-SUFFIX  I-SUFFIX  gold_score
ა        4.913  ...     14.274  ...   5.321   2.912  -6.999  -8.792    -8.238    -2.327      14.274
პ       -2.753  ...     -0.397  ...  18.009   6.927  -8.416  -5.210   -10.266    -4.788      18.009
ა       -6.830  ...      0.903  ...  -3.476  15.610  -1.440  -9.791    -4.395    -3.071      15.610
...
ი       -9.472  ...     -1.125  ... -12.141  -1.681   2.407   3.166     4.461    16.098      16.098

1. Character & target : char='ა', gold_tag='B-VERSION' (id=5)
2. Gold logit    : 14.2739
3. Top rival scores   : B-VERSION=14.274, B-ROOT=5.321, B-PREFIX=4.913
4. Log-sum-exp (all)  : 14.2742
5. Char loss          : logsumexp - gold_score = 14.2742 - 14.2739 = 0.0002
6. Batch loss         : 0.0010
[Weight Update: classifier.weight[0, 0]] before=0.093391 -> after=0.093472 (delta=+0.000082, grad=-0.000002, lr=0.001)
```
- **Sharp, confident tag separation:** On `აპატიებდი` (`ა-პატი-ებ-დი`), the winning logit on every row (`14.274` -> `18.009` -> `15.610` -> `16.759` -> `13.881` -> `17.918` -> `17.618` -> `17.613` -> `16.098`) matches `gold_score` by a wide margin over all rival columns.
- **Near-zero loss:** On `'ა'` (`B-VERSION`), `gold_score` (`14.2739`) nearly equals `logsumexp` (`14.2742`), leaving a character loss of `0.0002`, a batch loss of `0.0010`.
- **Quick check:** Why do you think the weight step (`delta=+0.000082`) is so much smaller than at `[first_step]`?
  <details>
  <summary>Show answer</summary>

  The model already predicts the gold tags with high confidence and wide margins, so only tiny adjustments are needed.
  </details>

#### 3. What the Epoch Lines Show Across Training
```text
[20261203_062155_my_run_name] Epoch 01/03 | train_loss=0.1023 | val_slot_f1=96.99%
[20261203_062155_my_run_name] Epoch 02/03 | train_loss=0.0094 | val_slot_f1=97.31%
[20261203_062155_my_run_name] Epoch 03/03 | train_loss=0.0051 | val_slot_f1=96.72%
```
- **Fast early convergence:** `train_loss` drops sharply from `0.1023` (Epoch 01) to `0.0094` (Epoch 02), while `val_slot_f1` climbs from `96.99%` to `97.31%`.
- **Quick check:** Why do you think the `val_slot_f1` drops in epoch 3?
  <details>
  <summary>Show answer</summary>

  When `train_loss` and `val_slot_f1` both drop, this is a classic sign of overfitting. The model is over optimizing for the `training_set` data (thus lower `train_loss`), but then cannot generalize as well to the held out `test_set` data (thus a lower `val_slot_f1`). That is why the training run tracks `Best validation non-empty slot F1: 97.31%` from epoch 2.
  </details>

#### 4. What the Final Summary & Test Metrics Show
```text
Run folder: experiments/20261203_062155_my_run_name
Best validation non-empty slot F1: 97.31%
Test metrics:
  exact_match: 89.88
  non_empty_slot_f1: 95.37
  slot_acc_root: 91.76  |  slot_acc_pfsf: 98.56  |  slot_acc_suffix: 97.51
  total_train_time_sec: 117.11  |  avg_step_time_ms: 20.07  |  total_steps: 5835
  invalid_bio_transitions: 155  |  invalid_transition_rate_pct: 0.45
```
- **Whole-word vs. slot-level performance:** `non_empty_slot_f1` is `95.37`, while `exact_match` is `89.88`—because even one misplaced boundary fails the whole-word exact match.
- **Easy vs. hard slots:** Regular endings like `slot_acc_pfsf` (`98.56`) and `slot_acc_suffix` (`97.51`) score highest, whereas `slot_acc_root` (`91.76`) is lowest due to greater root variation.
- **Speed & sequence validity:** Training took `117.11s` across `5835` steps (`20.07 ms/step`), with `155` invalid BIO transitions (`0.45%` rate).

### Your Turn: Inspect Your Own `baseline_starter` Output
Scroll through the `RUN` output from your own notebook (`baseline_starter`) and observe the following:

* **Step inspection:** At `[last_step]`, pick one character row, find the label with the highest score, and check whether it matches the target tag (eg column with highest score has same value as `gold_score` column). Also note how `loss`, `grad`, and `delta` shrink as gold tags gain wider margins over rivals by comparing `[first_step]` and `[last_step]`
* **Epoch dynamics (`train_loss` vs. `val_slot_f1`):** Spot your run ID prefix (`[YYYYMMDD_HHMMSS_baseline_starter]`), note which epoch reaches peak `val_slot_f1`, and check if `train_loss` keeps dropping while `val_slot_f1` flattens or dips.
* **Final summary & test metrics:** Compare `exact_match` against `non_empty_slot_f1`, see which of the six slots scores highest and lowest, and count `invalid_bio_transitions` in your run.

---

## 6. Phase 2: Interpret Your Artifacts File by File

**Goal:** Open the **File Browser** in Colab (left sidebar -> Folder icon) and inspect the files saved for your run (or check `samples/` folder if your runtime disconnected). Each file answers a specific question about how the model behaved.

### General Guide: What Each Artifact Is & Why We Keep It

* **`metrics.json`:** Saves the run's configuration and quantitative test results so you can compare experiments side by side:
  * **`config`:** Records the settings used for the run (`use_crf`, `epochs`, `batch_size`, `learning_rate`, `seed`) so you always know how a score was produced.
  * **`exact_match`:** Percentage of entire verb forms where *every single character's* predicted BIO tag matches the gold segmentation—strict because even one misplaced boundary fails the whole word.
  * **`non_empty_slot_precision`, `non_empty_slot_recall`, `non_empty_slot_f1`:** Measures how accurately the model fills and labels non-empty morpheme slots (ignoring empty-to-empty matches so mostly-empty slots don't inflate scores):
    * **What `TP`, `FP`, and `FN` mean here:**
      * **True Positive (`TP`):** A non-empty slot where the predicted morpheme matches the gold morpheme.
      * **False Positive (`FP`):** The model predicts a non-empty morpheme when the gold slot is empty—or predicts the *wrong* morpheme in a non-empty slot (which also counts as an `FN`).
      * **False Negative (`FN`):** The gold slot is non-empty, but the model leaves it empty—or predicts the *wrong* morpheme in that slot (which also counts as an `FP`).
    * **Precision (`TP / (TP + FP)`):** Share of predicted non-empty slots that are actually right.
    * **Recall (`TP / (TP + FN)`):** Share of true non-empty slots the model finds.
    * **F1 (`2 * P * R / (P + R)`):** Harmonic mean of precision and recall, rewarding balance over guessing too little or too much.
    * You can see a worked example in the next section.
  * **`slot_acc_prefix`, `slot_acc_person`, `slot_acc_version`, `slot_acc_root`, `slot_acc_pfsf`, `slot_acc_suffix`:** Per-slot accuracy on each of the six Georgian verb slots, showing which morphemes the model handles easily (like regular `pfsf` or `suffix` endings) versus which are trickier (often `root` due to stem variation).
  * **`total_train_time_sec`, `avg_step_time_ms`, `total_steps`:** Measures compute cost—total training seconds, average milliseconds per training step, and total optimizer steps taken.
  * **`invalid_bio_transitions` & `invalid_transition_rate_pct`:** Count and percentage of adjacent character tag pairs that violate valid BIO structure (for instance, jumping straight into an `I-<SLOT_X>` without starting that slot with `B-<SLOT_X>`).
* **`history.json` & `training_curves.png`:** Store epoch-by-epoch numeric histories (`epoch`, `train_loss`, `val_f1`) and plot them side by side.
* **`errors.csv`:** Lists test examples where predicted segmentation differed from gold segmentation (`form`, `gold_segmentation`, `pred_segmentation`, `mismatched_slots`).
* **`confusion_matrix.csv`:** Cross-tabulates true (`gold_tag`) labels against predicted BIO tag columns across characters.
* **Step inspection files (`step_first_step_scores.csv`, `step_last_step_scores.csv`):** Capture per-character tag scores (`gold_score` and label columns) at the start and end of training.

### Sample Precision, Recall, and F1 Calculation

* **Sample `non_empty_slot_prf` calculation:** Empty-to-empty slots are excluded. Notice that predicting a different non-empty morpheme in a slot (`"კეთ"` vs. `"კეთე"`) adds **both** an `FP` and an `FN`.

  | Slot | Gold | Predicted | Result | Why |
  | :--- | :--- | :--- | :---: | :--- |
  | `prefix` | `"გა"` | `"გა"` | `TP` | Exact match on non-empty slot |
  | `person` | `"ვ"` | `"ვ"` | `TP` | Exact match on non-empty slot |
  | `version` | `"ა"` | `""` | `FN` | Missed a true non-empty morpheme |
  | `root` | `"კეთ"` | `"კეთე"` | `FP`, `FN` | Wrong morpheme in non-empty slot (`"ე"` pulled into root; counts as both `FP` and `FN`) |
  | `pfsf` | `"ებ"` | `"ბ"` | `FP`, `FN` | Wrong morpheme in non-empty slot (`"ე"` left root; counts as both `FP` and `FN`) |
  | `suffix` | `""` | `"დი"` | `FP` | Predicted morpheme on an empty gold slot |

  * **Scores:** `TP = 2`, `FP = 3`, `FN = 3` → **Precision** = `2 / 5 = 40.00%`, **Recall** = `2 / 5 = 40.00%`, **F1** = `40.00%`.

* **Quick check:** Using `გავაკეთებდი` (`გა-ვ-ა-კეთ-ებ-დი`) as the gold segmentation, calculate `TP`, `FP`, `FN`, `precision`, `recall`, and `f1` for this predicted segmentation:

    | Slot | Gold | Predicted | Result |
    | :--- | :--- | :--- | :---: |
    | `prefix` | `"გა"` | `"გა"` | `?` |
    | `person` | `"ვ"` | `""` | `?` |
    | `version` | `"ა"` | `"ვა"` | `?` |
    | `root` | `"კეთ"` | `"კეთ"` | `?` |
    | `pfsf` | `"ებ"` | `"ებ"` | `?` |
    | `suffix` | `"დი"` | `""` | `?` |

    <details>
    <summary>Show answer</summary>

    * `prefix`: `TP` | `person`: `FN` | `version`: `FP`, `FN` | `root`: `TP` | `pfsf`: `TP` | `suffix`: `FN`
    * **Totals:** `TP = 3`, `FP = 1`, `FN = 3` → **Precision** = `3 / 4 = 75.00%`, **Recall** = `3 / 6 = 50.00%`, **F1** = `2 * 0.75 * 0.50 / (0.75 + 0.50) = 60.00%`.

    </details>

---

### Interpreting the Run Artifacts (see `samples/initial` folder)

Below is a concrete walkthrough using the saved artifacts from `samples/initial` folder, with relevant slices repeated right beside each explanation.

#### 1. `metrics.json` — Overall Scores, Slot Strengths/Weaknesses & Validity

```text
"config": { "use_crf": false, "epochs": 3, "batch_size": 16, "learning_rate": 0.001, "seed": 42 }
"exact_match": 89.88
"non_empty_slot_precision": 95.05, "non_empty_slot_recall": 95.7, "non_empty_slot_f1": 95.37
"slot_acc_prefix": 95.04, "slot_acc_person": 96.51, "slot_acc_version": 95.12
"slot_acc_root": 91.76, "slot_acc_pfsf": 98.56, "slot_acc_suffix": 97.51
"total_train_time_sec": 117.11, "avg_step_time_ms": 20.07, "total_steps": 5835
"invalid_bio_transitions": 155, "invalid_transition_rate_pct": 0.45
```

* **Slot F1 vs. exact match:** `non_empty_slot_f1` is `95.37`, while `exact_match` is `89.88`—because a single wrong character or boundary in a verb form breaks the whole-word match.
* **Easiest vs. hardest slots:** `slot_acc_pfsf` (`98.56`) and `slot_acc_suffix` (`97.51`) are highest, while `slot_acc_root` (`91.76`) is the weakest due to higher root diversity.
* **Config & BIO transitions:** Notice `"use_crf": false` in `config`, leaving `155` invalid BIO transitions (`0.45%` rate) over `5835` steps (`117.11s`, `20.07 ms/step`)—a clear target for enabling `use_crf` in a follow-up run.

* **Quick check:** Which slot had the lowest accuracy in this run, and why?
  <details>
  <summary>Show answer</summary>

  `slot_acc_root` (`91.76`) had the lowest accuracy among the six slots, largely because roots vary more across verbs than regular endings like `pfsf` (`98.56`) or `suffix` (`97.51`).

  </details>

#### 2. `history.json` & `training_curves.png` — Learning Curve & Peak Epoch

```text
"epoch": [1, 2, 3]
"train_loss": [0.1023, 0.0094, 0.0051]
"val_f1": [96.99, 97.31, 96.72]
```

* **Sharp drop then slight dip:** `train_loss` falls steeply from `0.1023` to `0.0094` to `0.0051`, while `val_f1` rises to `97.31%` at Epoch 2 and dips to `96.72%` at Epoch 3—showing strong early learning and a minor late-epoch dip past Epoch 2.

* **Quick check:** At which epoch did validation F1 peak, and what happened on the next epoch?
  <details>
  <summary>Show answer</summary>

  `val_f1` peaked at **Epoch 2** (`97.31%`) and dipped slightly to `96.72%` at **Epoch 3** even as `train_loss` dropped further (`0.0094` -> `0.0051`), an early sign of slight overfitting past Epoch 2.

  </details>

#### 3. `errors.csv` — Concrete Word & Slot Mistakes

```text
Top mismatched_slots counts: root,suffix (72), prefix,version (56), person,version,root (53), root,pfsf (43), prefix,root (40)

form           gold_segmentation   pred_segmentation    mismatched_slots
ვატყობინებთ    -ვ-ა-ტყობინ-ებ-თ    -ვ-ა-ტყობი-ებ-ნთ     root,suffix
აღწევ         --ა-ღწ-ევ-         ა---ღწ-ევ-           prefix,version
ვვარცხნი      -ვ--ვარცხნ-ი-      -ვვ-ა-რცხნ-ი-        person,version,root
```

- **Recurring failure patterns:** Across `394` error rows, `root,suffix` (`72` cases) and `prefix,version` (`56` cases) lead the list. Because the baseline model predicts each character's tag independently (without CRF sequence rules), a character can jump straight into a new slot tag rather than smoothly following the 6-slot order (`prefix -> person -> version -> root -> pfsf -> suffix`):
  - **`ვატყობინებთ` (`root,suffix`):** Gold is `root="ტყობინ"`, `pfsf="ებ"`, `suffix="თ"`. The model predicts `root="ტყობი"`, leaves `pfsf` empty (`""`), and puts `"ნთ"` in `suffix`—showing `'ნ'` jumping straight into the `suffix` tag rather than continuing `root` or passing through `pfsf`.
  - **`ვვარცხნი` (`person,version,root`):** Gold has `person="ვ"`, `version=""`, `root="ვარცხნ"`. The model groups `"ვვ"` into `person`, `"ა"` into `version`, and `"რცხნ"` into `root`, shifting slot boundaries across the start of the word.

- **Quick check:** In `აღწევ`, what did the model predict for `prefix` and `version` compared to the gold segmentation?
  <details>
  <summary>Show answer</summary>

  Gold has `prefix=""` and `version="ა"`, whereas the model predicted `prefix="ა"` and `version=""`—putting `'ა'` in the `prefix` slot instead of `version`.

  </details>

#### 4. `confusion_matrix.csv` — Where Tags Get Mixed Up

```text
gold_tag   B-PERSON  B-PFSF  B-PREFIX  B-ROOT
B-PERSON       1738       0        18       0
B-PFSF            0    2409         0       0
B-PREFIX          0       0      2138       0
B-ROOT           99       0         0    3715
```

* **How to read this grid:** Each **row** (`gold_tag`) is the true label on a character, and each **column** is the tag the model predicted. Numbers on the diagonal (where row tag = column tag) are **correct predictions**; numbers off the diagonal are **mistakes** (row = what it actually was, column = what the model called it instead).
* **What this slice shows:** Diagonal counts are strong (`1738` for `B-PERSON`, `2409` for `B-PFSF`, `2138` for `B-PREFIX`, and `3715` for `B-ROOT`), while off-diagonal cells show specific mix-ups—such as `99` characters whose true tag was `B-ROOT` being predicted as `B-PERSON`, and `18` true `B-PERSON` characters being predicted as `B-PREFIX`.

* **Quick check:** How many times did the model wrongly predict `B-PERSON` instead of `B-ROOT` in this slice, and how many times did it get `B-PFSF` right?
  <details>
  <summary>Show answer</summary>

  It predicted `B-PERSON` on a true `B-ROOT` character **99** times (row `B-ROOT`, column `B-PERSON`), and it correctly predicted `B-PFSF` **2409** times (row `B-PFSF`, column `B-PFSF`).

  </details>

#### 5. `step_first_step_scores.csv` & `step_last_step_scores.csv` — Logits Before vs. After Training

```text
First step (char='ვ'):  B-PREFIX=-0.162, B-PERSON=-0.021, B-ROOT=0.052, B-SUFFIX=0.090, gold_score=-0.021
Last step  (char='ა'):  B-PREFIX=4.913,  B-VERSION=14.274, B-ROOT=5.321, B-SUFFIX=-8.238, gold_score=14.274
Last step  (char='პ'):  B-PREFIX=-2.753, B-VERSION=-0.397, B-ROOT=18.009, B-SUFFIX=-10.266, gold_score=18.009
```

* **From uncertain to decisive:** At `first_step`, logits are small and `gold_score` (`-0.021`) trails rivals like `B-SUFFIX` (`0.090`). By `last_step`, the model assigns high, distinct logits matching `gold_score` (`14.274` for `B-VERSION` on `'ა'`, `18.009` for `B-ROOT` on `'პ'`).

* **Quick check:** At `last_step` for `char='პ'`, which tag got the highest score, and how much higher was it than `B-PREFIX`?
  <details>
  <summary>Show answer</summary>

  `B-ROOT` got the highest score (`18.009`, matching `gold_score`), which is `20.762` higher than `B-PREFIX` (`18.009 - (-2.753) = 20.762`).

  </details>


---

## 7. Phase 3: Iterative Fixes, CRF & Scaling Up

In each step below, make **only** the targeted change for that step first so you can isolate its effect. Once you update the cell, change `run_name` in `RUN` to the suggested name run the `RUN` cell. Observe how the output changes each time.

### Step 3A: Fix Split Data Leakage (`split_dataset`)
- **Where to look:** `split_dataset` (`LOAD` cell).
- **What to do:** Switch from `split_dataset_randomly` to `split_dataset_by_verb_id`.
- **Why:** A single Georgian verb lemma produces many inflected forms sharing the same root and stem behavior. Random row-level splitting causes **data leakage**—accidentally giving the model clues from evaluation data during training—by putting inflected siblings of the same verb into both train and evaluation splits.
- **Train vs. Validation vs. Test:**
  - **Train:** The examples the model updates its weights on.
  - **Validation:** Held-out examples checked during training (`val_slot_f1`, best checkpoint) to gauge generalization without touching the final test set.
  - **Test:** The final untouched benchmark evaluated after training. Grouping by `verb_id` holds out entire verbs in validation/test so the model is tested on **unseen verbs**, not just unseen inflections of verbs it already memorized.
- **Rerun:** Update the `LOAD` cell, rerun it and examine the cell's output. Then set `run_name` in `RUN` to `split_by_verb_id`, and rerun `RUN`. *(Expect scores to drop—that's a more honest baseline on unseen verbs.)*

### Step 3B: Eliminate Vocabulary Leakage (`build_bio_vocabularies`)
- **Where to look:** `build_bio_vocabularies` (`MODEL AND DATA PIPELINE` cell).
- **What to do:** Build `vocab_source_df` strictly from `train_df` instead of combining `train_df`, `val_df`, and `test_df`.
- **What vocabularies are & why this matters:** A **vocabulary** is the lookup table mapping characters, tags, or metadata values to integer IDs for the model (with `<UNK>` for unseen items). Fitting on validation/test introduces **data leakage** from held-out splits into the training setup and hides how `<UNK>` handles genuinely unseen symbols at evaluation time.
- **Rerun:** Update the `MODEL AND DATA PIPELINE` cell, rerun it and examine the cell's output. Then set `run_name` in `RUN` to `train_only_vocab`, and rerun `RUN`. *Again, scores may drop, but it's a more honest evaluation.*

### Step 3C: Filter Noisy Input Data (`filter_noisy_input_data`)
- **Where to look:** `filter_noisy_input_data` (`LOAD` cell).
- **What to do:** Inspect `errors.csv` in the `experiments` folder. Do you notice any bad input data? Using what you find, update `filter_noisy_input_data`. If you need a hint, see the docstring comment in the filter function.
- **Why:** As you saw in `errors.csv`, malformed or unsegmented rows create noisy targets and skew evaluation metrics.
- **Rerun:** Update the `LOAD` cell, rerun it and examine the cell's output. Then set `run_name` in `RUN` to `clean_data`, and rerun `RUN`. How did filtering out the bad input data affect the model? How do you know?


### Step 3D: Enable Verb Grammatical Metadata (`_BaseBioTagger._encode_sequence_states`)
- **Where to look:** `_BaseBioTagger._encode_sequence_states` (`MODEL AND DATA PIPELINE` cell).
- **What to do:** Remove the outer `torch.zeros_like(...)` wrappers around `screeve_seq`, `subject_seq`, and `class_seq`.
- **Why:** Characters alone can be ambiguous (for example, telling a version vowel apart from a root-initial vowel). Giving the model screeve, subject agreement, and verb class adds grammatical context so it can disambiguate slots more reliably.
- **Rerun:** Update the `MODEL AND DATA PIPELINE` cell, rerun it and examine the cell's output. Then set `run_name` in `RUN` to `with_metadata`, and rerun `RUN`. Did adding the metadata improve the model?

### Step 3E: Hyperparameters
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

### Step 3F: Enable CRF Layer
- **Where to look:** `RUN` cell.
- **What to do:** Set `use_crf = True` in `RUN` and `inspect_training_step = True` so you can see the CRF transition table in action.
- **What the CRF transition table does:** A **Conditional Random Field (CRF)** builds on top of the per-character **emission scores** (the character-by-tag logits from the network, which score each character/tag pair on its own). Instead of scoring every character in isolation, the CRF adds **transition scores** (`from_tag -> to_tag`) between adjacent characters and scores the **whole-word tag sequence** together. In Georgian BIO tagging, valid structure rules apply—such as `I-<SLOT_X>` always coming after `B-<SLOT_X>` and slots always progressing in order (`prefix` -> `person` -> `version` -> `root` -> `pfsf` -> `suffix`). Rather than hardcoding these rules, the CRF **learns transition weights from training data** to reward valid sequence flow and penalize impossible jumps.
- **Worked example—reading the transition table in a CRF run (`samples/with_crf` folder):**

```text
 Running...

=== Step Inspection [first_step] | batch_loss=24.3880 ===
[Sample 0 Character x Tag Emissions + gold_score]
      B-PREFIX  I-PREFIX  B-PERSON  I-PERSON  B-VERSION  I-VERSION  B-ROOT  I-ROOT  B-PFSF  I-PFSF  B-SUFFIX  I-SUFFIX      O  gold_score
char                                                                                                                                     
ი       -0.046    -0.140    -0.027     0.097      0.101     -0.049  -0.129  -0.058  -0.011   0.128     0.041     0.081  0.186       0.101
ვ       -0.046    -0.247    -0.053     0.112      0.069     -0.140  -0.130  -0.032   0.028   0.107     0.055     0.055  0.173      -0.051
ა        0.088    -0.194     0.000     0.129      0.108     -0.067   0.014   0.121   0.076   0.145     0.104     0.034  0.165       0.074
ხ       -0.002    -0.215     0.011     0.192      0.063     -0.074  -0.066  -0.009   0.045   0.226     0.010     0.049  0.262       0.049
შ        0.009    -0.181    -0.037     0.221      0.082     -0.081  -0.162   0.003  -0.047   0.260     0.010     0.099  0.221       0.061
მ        0.021    -0.248    -0.026     0.216      0.041     -0.063  -0.089   0.066  -0.026   0.288     0.002     0.076  0.143       0.124
ო       -0.013    -0.188    -0.085     0.175      0.027      0.010  -0.064   0.037  -0.012   0.211     0.035     0.122  0.129       0.102
თ        0.004    -0.163    -0.023     0.177     -0.011     -0.046  -0.036   0.047  -0.060   0.209     0.048     0.148  0.182       0.228

[CRF Transition Table: rows=from_tag, cols=to_tag]
to_tag     B-PREFIX  I-PREFIX  B-PERSON  I-PERSON  B-VERSION  I-VERSION  B-ROOT  I-ROOT  B-PFSF  I-PFSF  B-SUFFIX  I-SUFFIX      O
from_tag                                                                                                                          
B-PREFIX     -0.064    -0.033     0.092    -0.088     -0.062      0.096  -0.070  -0.092   0.002  -0.001    -0.072     0.005 -0.085
I-PREFIX      0.090     0.003    -0.099    -0.065     -0.077     -0.047  -0.057   0.066  -0.011   0.039    -0.074     0.060 -0.007
B-PERSON     -0.067    -0.005    -0.013    -0.008     -0.099      0.084   0.081   0.056   0.062  -0.054    -0.025     0.024 -0.063
I-PERSON      0.087     0.004     0.004    -0.088      0.049      0.016  -0.032  -0.063   0.057   0.080    -0.011    -0.039  0.077
B-VERSION     0.026    -0.016    -0.092     0.053     -0.084      0.030   0.079  -0.033  -0.090  -0.008     0.039     0.095  0.034
I-VERSION     0.021    -0.048    -0.092    -0.082      0.003     -0.032   0.013  -0.025   0.074  -0.054    -0.060     0.050 -0.097
B-ROOT        0.018     0.053     0.030    -0.043      0.049     -0.029   0.076  -0.047  -0.045  -0.020    -0.006     0.018 -0.067
I-ROOT        0.083     0.078     0.036    -0.021     -0.027      0.075  -0.054   0.058  -0.062  -0.028     0.067    -0.093 -0.079
B-PFSF       -0.009     0.041     0.069    -0.078      0.050      0.042  -0.065   0.087   0.033   0.089    -0.018     0.044  0.093
I-PFSF       -0.094    -0.060    -0.056     0.051     -0.077      0.010   0.043  -0.043   0.077   0.051     0.097    -0.043  0.085
B-SUFFIX      0.081    -0.048    -0.009     0.084      0.049      0.001   0.071   0.032  -0.080   0.041    -0.023     0.080 -0.033
I-SUFFIX      0.015     0.067    -0.019     0.008      0.010      0.029  -0.064   0.095   0.063   0.077     0.076     0.076  0.061
O             0.084     0.039     0.005    -0.032      0.034     -0.041   0.060   0.021  -0.051  -0.009     0.069    -0.086 -0.086

[Loss Calculation Breakdown — Sample 0, First Non-Pad Character]
1. Character & target : char='ი', gold_tag='B-VERSION' (id=5)
2. Gold emission : 0.1007
3. Top rival scores   : O=0.186, I-PFSF=0.128, B-VERSION=0.101
4. Log-sum-exp (all)  : 2.5829
5. Char loss          : logsumexp - gold_score = 2.5829 - 0.1007 = 2.4822
6. Batch loss         : 24.3880

[Weight Update: emissions_layer.weight[0, 0]] before=-0.034907 -> after=-0.033907 (delta=+0.001000, grad=-0.046813, lr=0.001)
==========================================================

[20261203_065456_with_crf] Epoch 01/03 | train_loss=0.9168 | val_slot_f1=97.34%
[20261203_065456_with_crf] Epoch 02/03 | train_loss=0.0702 | val_slot_f1=97.82%

=== Step Inspection [last_step] | batch_loss=0.0188 ===
[Sample 0 Character x Tag Emissions + gold_score]
      B-PREFIX  I-PREFIX  B-PERSON  I-PERSON  B-VERSION  I-VERSION  B-ROOT  I-ROOT  B-PFSF  I-PFSF  B-SUFFIX  I-SUFFIX      O  gold_score
char                                                                                                                                     
გ        2.727    -0.527    14.908     5.636      0.126     -1.387   4.122  -0.127  -6.230  -2.421    -6.522    -4.039 -0.864      14.908
ვ       -7.323     1.619     7.363    13.602      3.980     -2.766   1.520   2.364  -5.632  -4.264    -3.095    -5.481 -2.355      13.904
ჭ       -7.434    -4.017    -0.052     1.617      1.293     -4.158  16.480   5.881  -7.802  -4.550    -7.366    -4.371 -3.481      16.479
ი      -13.265    -4.523    -8.047    -1.861      0.491     -5.218  -1.650  12.768  -1.888  -6.937     0.440    -3.086 -4.526      13.339
რ       -9.269    -6.227    -8.723    -5.438     -8.249     -5.034   1.476  14.371  -5.016  -4.565    -4.309     1.301 -4.578      14.871
დ       -4.284    -4.825    -9.729    -5.960    -11.064     -4.699  -1.352  12.222  -2.935  -4.550     1.718    -0.871 -4.574      12.723
ე      -10.439    -3.093    -8.780    -4.097     -0.881     -4.079 -10.704   5.502  13.485  -1.222     1.789     1.951 -3.292      13.802
ბ       -7.572    -8.377    -9.671    -4.172     -7.631     -3.891  -0.847   5.309   1.954  12.705    -1.425     1.927 -3.368      13.326
ო       -5.609    -2.695   -12.735    -3.587     -8.619     -3.366  -6.641   5.253   1.454  -2.581    13.599     2.544 -3.152      14.181
დ       -3.136    -5.766    -6.772    -5.443     -7.639     -2.966  -5.426   3.556  -3.301  -0.428     3.602    12.638 -2.980      13.451
ე       -9.216    -5.765    -6.388    -4.518     -2.881     -2.647  -9.377   2.193   2.356  -0.451     2.661    13.654 -2.066      14.067
ს       -7.018    -9.202    -1.360    -4.498     -6.642     -2.421  -6.783   1.838  -0.783   2.377     1.714    12.496 -2.022      12.909

[CRF Transition Table: rows=from_tag, cols=to_tag]
to_tag     B-PREFIX  I-PREFIX  B-PERSON  I-PERSON  B-VERSION  I-VERSION  B-ROOT  I-ROOT  B-PFSF  I-PFSF  B-SUFFIX  I-SUFFIX      O
from_tag                                                                                                                          
B-PREFIX     -0.543     0.389     0.178    -0.330     -0.460      0.065  -0.758  -0.621  -0.207  -0.037    -0.160    -0.076 -0.106
I-PREFIX     -0.251     0.256     0.187    -0.399      0.182     -0.073  -0.012  -0.593  -0.232  -0.119    -0.207    -0.009 -0.035
B-PERSON     -0.217    -0.831    -0.500     0.302      0.414      0.056   0.642  -0.931  -0.232  -0.098    -0.231    -0.030 -0.082
I-PERSON      0.057    -0.063    -0.071    -0.185      0.208     -0.003  -0.001  -0.316   0.002   0.051    -0.076    -0.075  0.054
B-VERSION    -0.102    -0.470    -0.777    -0.031     -0.710      0.005   0.563  -0.668  -0.161  -0.116    -0.051     0.012  0.007
I-VERSION    -0.002    -0.076    -0.111    -0.097     -0.025     -0.049  -0.018  -0.058   0.046  -0.073    -0.086     0.017 -0.111
B-ROOT       -0.107    -0.912    -0.198    -0.287     -0.656     -0.054  -0.888   0.571  -0.069  -0.265    -0.202    -0.105 -0.092
I-ROOT       -0.062    -0.122    -0.166    -0.089     -0.283      0.037  -0.669   0.500   0.316  -1.179     0.410    -1.140 -0.110
B-PFSF       -0.043    -0.010    -0.016    -0.119     -0.011      0.015  -0.411  -1.182  -0.381   0.620     0.648    -1.201  0.062
I-PFSF       -0.122    -0.107    -0.086     0.024     -0.134     -0.013  -0.011  -0.604  -1.138  -0.034     0.581    -0.486  0.057
B-SUFFIX      0.013    -0.095    -0.056     0.050     -0.010     -0.026  -0.069  -0.559  -0.294  -0.426    -1.451     0.813 -0.059
I-SUFFIX     -0.023     0.013    -0.060    -0.022     -0.038      0.001  -0.116  -0.099  -0.142  -0.102    -0.795     0.414  0.030
O             0.057     0.006    -0.018    -0.050      0.004     -0.057   0.026  -0.015  -0.073  -0.031     0.035    -0.112 -0.100

[Loss Calculation Breakdown — Sample 0, First Non-Pad Character]
1. Character & target : char='ი', gold_tag='B-VERSION' (id=5)
2. Gold emission : 0.1007
3. Top rival scores   : O=0.186, I-PFSF=0.128, B-VERSION=0.101
4. Log-sum-exp (all)  : 2.5829
5. Char loss          : logsumexp - gold_score = 2.5829 - 0.1007 = 2.4822
6. Batch loss         : 24.3880

[Weight Update: emissions_layer.weight[0, 0]] before=-0.034907 -> after=-0.033907 (delta=+0.001000, grad=-0.046813, lr=0.001)
==========================================================

[20261203_065456_with_crf] Epoch 03/03 | train_loss=0.0356 | val_slot_f1=97.51%

=== Run Complete ===

Run folder: experiments/20261203_065456_with_crf

Best validation non_empty slot F1: 97.82%

Test metrics:
  exact_match: 92.71
  non_empty_slot_precision: 96.49
  non_empty_slot_recall: 96.77
  non_empty_slot_f1: 96.63
  slot_acc_prefix: 95.76
  slot_acc_person: 98.0
  slot_acc_version: 95.74
  slot_acc_root: 94.3
  slot_acc_pfsf: 98.9
  slot_acc_suffix: 98.23
  total_train_time_sec: 153.58
  avg_step_time_ms: 26.32
  total_steps: 5835
  invalid_bio_transitions: 29
  invalid_transition_rate_pct: 0.08

Saved files to run folder.
```

```text
Key transitions from [last_step] CRF Transition Table (from_tag -> to_tag):
  B-PREFIX -> I-PREFIX : +0.389   |  B-PREFIX -> B-PREFIX : -0.543
  B-ROOT   -> I-ROOT   : +0.571   |  B-ROOT   -> I-PREFIX : -0.912
  I-ROOT   -> B-PFSF   : +0.316   |  I-ROOT   -> I-PFSF   : -1.179
  I-ROOT   -> B-SUFFIX : +0.410   |  I-ROOT   -> I-SUFFIX : -1.140
  B-SUFFIX -> I-SUFFIX : +0.813   |  B-SUFFIX -> B-SUFFIX : -1.451
```
- **At `[first_step]` (untrained transitions):** Every cell in the transition table is tiny (`-0.099` to `+0.096`), so the model has not yet learned transition preferences or slot ordering.
- **At `[last_step]` (learned transition structure without hardcoding):** The model has learned positive scores for continuing or advancing into valid next slots (`B-PREFIX -> I-PREFIX` `+0.389`, `B-ROOT -> I-ROOT` `+0.571`, `I-ROOT -> B-PFSF` `+0.316`, `I-ROOT -> B-SUFFIX` `+0.410`, `B-SUFFIX -> I-SUFFIX` `+0.813`) and negative scores against jumping straight into an `I-` tag of a different slot (`I-ROOT -> I-PFSF` `-1.179`, `I-ROOT -> I-SUFFIX` `-1.140`) or repeating a `B-` tag (`B-SUFFIX -> B-SUFFIX` `-1.451`).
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
- **Rerun:** Set `run_name` in `RUN` to `with_crf` and rerun `RUN`. How did `invalid_bio_transitions` change and the overall model performance?


### Step 3G: Scaling Up
- **Where to look:** In the `LOAD` and `RUN` cells.
- **What to do:** Remove the row cap (`.head(1000)`) in `LOAD` to train on the full cleaned dataset, and increase `epochs` (e.g., `5`) in `RUN`.
- **Why:** More training verbs reduce root memorization and improve generalization to unseen roots, while enough epochs let the model converge cleanly (just watch `val_slot_f1` / training curves for any late-epoch dip). This can improve the model at the cost of more training time.
- **Rerun:** Set `run_name` in `RUN` to `full_data_5ep` and rerun `RUN`. How did the model performance change? When did the `val_slot_f1` peak? How much extra training time was required?

---

## 8. Phase 4: Compare Runs & Test Predictions

1. **Compare runs side by side:** Run the `COMPARE` cell (or compare `metrics.json` across your `experiments/<run_name>/` folders) to inspect the printed table and the three-panel chart showing **Slot F1**, **Exact Match**, and **Training Time** across runs:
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


2. **Try custom verbs in `PREDICT`:**
   - Run `PREDICT` to see how your model segments the built-in `SAMPLE_VERBS` (`გავაკეთებდი`, `ვწერ`, `დაწერ`, `შევჭამოთ`, `ხატავს`), then add your own Georgian verb entries to `SAMPLE_VERBS` (and optionally pass `screeve`, `subject`, or `verb_class`) to see character-level BIO tags and reconstructed 6-slot segmentations. You can also change which model weights to use by updating the `SELECTED_MODEL` variable.

---

## Summary: Practical ML Skills You Practiced

By walking from a simple baseline to a full, tuned model—and testing predictions on your own examples—you practiced the core habits of applied machine learning:

* **Structuring data for learning:** How you encode inputs and targets sets the foundation for what any model can learn.
* **Looking inside training:** Watching scores, loss values, parameter updates, and learning curves demystifies how models actually improve step by step.
* **Ensuring trustworthy evaluation:** Cleaning noisy data, preventing leakage across splits, and isolating preprocessing keep your metrics honest.
* **Using diagnostics to guide changes:** Confusion matrices, error examples, and validation curves turn raw scores into clear hypotheses for what to try next.
* **Testing proven strategies & weighing trade-offs:** Knowing when to add domain features, use specialized layers (like a CRF), tune hyperparameters, or scale up data—while balancing accuracy against compute cost—transfers directly to any ML problem you tackle next.

## Suggested Next Steps (Going Further)
Want to keep building after the workshop? Here are a few directions to explore:

* **Enforce Hard Structural Constraints (Constrained / Masked Viterbi Decoding):** A standard CRF learns *soft* transition weights, so rare invalid sequences can still slip through. You can add hard transition masks (or a finite-state automaton) during Viterbi decoding so the model is guaranteed to emit **at most one `B-<SLOT>` per morpheme** and follow strict slot order (`prefix -> person -> version -> root -> pfsf -> suffix`).
* **Try Sequence-to-Sequence (Seq2Seq) Transformers:** Instead of tagging characters in place, frame morphological analysis as text-to-text generation (e.g., ByT5, mT5, or a character-level encoder–decoder Transformer) that maps a surface verb directly to a segmented string or lemma + grammatical features—especially useful when surface sound changes (morphophonology) alter underlying morphemes.
* **Replace BiLSTM with Pretrained Encoders:** Swap the character BiLSTM for a character-aware or multilingual Transformer encoder (such as ByT5 or XLM-R) paired with a CRF layer to see how pretrained representations affect unseen roots.
* **Joint Segmentation & Morphological Tagging (Multi-Task Learning):** Reverse the metadata direction—instead of feeding `screeve`, `subject`, and `verb_class` *into* the model, train a second prediction head to **predict** those grammatical attributes alongside the BIO tags.
* **Analyze Error Clusters & Data Augmentation:** Group remaining errors in `errors.csv` by verb class or screeve, and test targeted data augmentation or class weighting on underrepresented verb paradigms.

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
