**Goal:** Convert a Georgian verb `form` and its morpheme dictionary (`attr_dict`) into **character-level BIO tags** (`B-<SLOT>`, `I-<SLOT>`, `O`) for sequence labeling.

* **Inputs:**
  * `form` (`str`): A surface verb form (e.g., `"ვწერ"`). Each character becomes one token (`list(form)`).
  * `attr_dict` (`dict`): Maps morpheme slot names to substrings present in `form`. Missing, `None`, or empty values mean that slot is absent in this verb form.
* **Outputs:**
  * `chars` (`list[str]`): Character tokens of length `len(form)`.
  * `labels` (`list[str]`): BIO tags of the exact same length as `chars`:
    * `B-<SLOT>`: First character of a `<SLOT>` span (uppercase slot name, e.g., `B-ROOT`).
    * `I-<SLOT>`: Subsequent characters continuing the same `<SLOT>` span (e.g., `I-ROOT`).
    * `O`: Character outside any annotated slot.

### Allowed `attr_dict` Slots (`SLOT_KEYS`)
Evaluated left-to-right in this canonical order:

| Slot Key | Tag Prefix | Role in Verb Form | Example (`attr_dict` entry) |
| :--- | :--- | :--- | :--- |
| `prefix` | `PREFIX` | Preverb / directional or aspectual prefix | `"prefix": "გა"` |
| `person` | `PERSON` | Person/agreement marker | `"person": "ვ"` |
| `version` | `VERSION` | Version vowel (`ა`, `ი`, `უ`, `ე`) | `"version": "უ"` |
| `root` | `ROOT` | Verb root | `"root": "წერ"` |
| `pfsf` | `PFSF` | Pre-radical / thematic / stem-forming element | `"pfsf": "ებ"` |
| `suffix` | `SUFFIX` | Suffix / ending | `"suffix": "ს"` |

### Worked Examples
1. **Simple stem (`"ვწერ"`):**
   * `attr_dict`: `{"person": "ვ", "root": "წერ"}`
   * Output: `(['ვ', 'წ', 'ე', 'რ'], ['B-PERSON', 'B-ROOT', 'I-ROOT', 'I-ROOT'])`
2. **With Prefix + No person (`"გაწერ"`):**
   * `attr_dict`: `{"prefix": "გა", "root": "წერ"}}`
   * Output: `['გ', 'ა', 'წ', 'ე', 'რ']` → `['B-PREFIX', 'I-PREFIX', 'B-ROOT', 'I-ROOT', 'I-ROOT']`
3. **Full 6-slot verb (`"გავაკეთებდი"`):**
   * `attr_dict`: `{"prefix": "გა", "person": "ვ", "version": "ა", "root": "კეთ", "pfsf": "ებ", "suffix": "დი"}`
   * Output: `(['გ', 'ა', 'ვ', 'ა', 'კ', 'ე', 'თ', 'ე', 'ბ', 'დ', 'ი'], ['B-PREFIX', 'I-PREFIX', 'B-PERSON', 'B-VERSION', 'B-ROOT', 'I-ROOT', 'I-ROOT', 'B-PFSF', 'I-PFSF', 'B-SUFFIX', 'I-SUFFIX'])`
