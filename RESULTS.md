# PhishGuard — Complete Project Summary, Results & Metrics

This document records the full engineering report for **PhishGuard**: architecture, datasets, every real evaluation metric and confusion matrix, the failures discovered during testing and how each was fixed, stress-test results, API/extension details, and honest limitations.

- **Repository:** https://github.com/satishbkohale/phishing-email-detector
- **Active Model Version:** `v1.1.0` (`models/phishing_nb.joblib`)
- **Decision Threshold:** `0.25` (tuned from `0.50` in `ml/config.py`)
- **Tech Stack:** Python 3.10, scikit-learn `1.6.1` (`TfidfVectorizer` + `MultinomialNB`), pandas, numpy, joblib, BeautifulSoup4, FastAPI, Uvicorn, Pydantic v2, pytest, Chrome Extension Manifest V3 (plain JS/HTML/CSS)

---

## 1. Architecture & Privacy

```text
+---------+     +------------+     +---------------+     +-------------+     +------------------------+
|  Gmail  | --> | content.js | --> | background.js | --> |   FastAPI   | --> |   Naive Bayes Model    |
|  (DOM)  |     | (observer, |     | (service wkr, |     | /predict &  |     | TfidfVectorizer +      |
|         | <-- |  banner)   | <-- |  msg cache)   | <-- | /health     | <-- | MultinomialNB (.joblib)|
+---------+     +------------+     +---------------+     +-------------+     +------------------------+
```

- **Local-only inference:** No email text is sent to any external API or cloud service.
- **Zero persistence:** `backend/main.py` logs only latency and predicted label (`phishing` / `safe`) — never subject, body, or sender.
- **Shared preprocessing:** Both training (`ml/train.py`) and serving (`ml/predict.py` / `backend/main.py`) import `clean_text()` from `ml/preprocess.py`:
  1. Strip HTML via BeautifulSoup (`script`/`style`/`noscript` decomposed; meaningful `http(s)://`, `www.`, and `mailto:` link targets preserved; angle-bracketed emails unwrapped so `<user@domain>` isn't dropped as a tag)
  2. Lowercase text
  3. Replace URLs → `urltoken`, emails → `emailtoken`, numbers (including formatted currency/dates/phones) → `numtoken`
  4. Strip punctuation and non-ASCII characters
  5. Collapse extra whitespace

---

## 2. Model Evolution — Failures Found & How They Were Fixed

| Problem Discovered | Real Impact | Root Cause | Fix Applied |
| --- | --- | --- | --- |
| **Windows DLL block on Python 3.14** | `ImportError` on `scikit-learn 1.10.0` `.pyd` files (`_hashing_fast`, `_target_encoder_fast`, etc.) and `pip.exe` blocked | Windows Application Control policy blocking unsigned launcher exes & very new `.pyd` wheels | Switched to **Python 3.10.11** + `scikit-learn==1.6.1` (`.venv310`) and invoked tools via `python -m pip` / `python -m pytest` / `python -m uvicorn` |
| **Misleading 99.39% accuracy (`v0` Enron model)** | On `17,112` unseen external emails, accuracy dropped to **88.18%** and precision crashed to **79.25%** (`1,566` false alarms) | Single-inbox bias: words like `vince` (`2,769` emails, `100%` safe), `enron` (`2,555`, `100%` safe), `kaminski` (`1,944`, `100%` safe) acted as shortcut rules | Replaced single-inbox Enron training with a multi-source blend (`Phishing_Email.csv` + `CEAS_08` + `Nazario`, `51,330` unique emails) |
| **Near-duplicate leakage** | `64 / 1,139` (`5.6%`) test emails in `v0` shared identical `clean_text` with training emails | Raw-only deduplication misses emails differing only by numbers or punctuation | Added explicit deduplication on **`clean_text`** before the stratified 80/20 split (`6,870` normalized duplicates removed in `v1.1.0`) |
| **Corrupted 15.6 MB email row & slow GridSearchCV** | `GridSearchCV` stalled >5 min; `joblib.Memory` disk cache hit `[Errno 28] No space left on device` | One corrupted row (`15,644,578` chars) and refitting TF-IDF 480× across 1M+ bigram features | Capped raw bodies at `MAX_BODY_LENGTH = 20,000` (matching the API) and built an **exact in-memory 5-fold CV loop** tokenizing once per `(fold, ngram_range)` → completed 51,330 rows in **3m 32s** with zero temp disk usage |
| **Missed phishing on novel emails (high FN)** | `v1.0.0` missed `26.0%` of Nazario phishing and `27.3%` of blind `TREC_07` spam/phishing at `threshold = 0.50`; fake invoice scored `0.0319` | Conservative `0.50` cutoff + limited phishing diversity | Blended `CEAS_08` + `Nazario` into training and tuned `DECISION_THRESHOLD = 0.25` — cut held-out FN from **3.5% → 1.7%** and caught **10/10** adversarial stress-test phishing emails |
| **Slow per-email latency (~1.39 s)** | `predict()` averaged **1,389.98 ms** per email | `tfidf.get_feature_names_out()` rebuilt ~2M bigram strings on every single request | Cached `feature_names` and `log_prob_diff` once during `load_model()` → **14.46 ms average** (**96× faster**) |
| **Empty/script-only edge case** | Raw model returned class prior (`0.4589 >= 0.25`), flagging empty input as phishing | No text left after `clean_text()` | Backend returns HTTP `422` whenever subject+body are empty or produce empty output after `clean_text()` |

---

## 3. Dataset Inventory

| File | Role | Raw Rows | Notes / Cleaning |
| --- | --- | ---: | --- |
| `data/raw/emails.csv` | `v0` baseline (retired) | `5,728` | Enron (Vince Kaminski) spam/ham (`0`: `4,360`, `1`: `1,368`), `33` exact dupes |
| `data/raw/spam_ham_dataset.csv` | Sanity check only | `5,171` | Enron (Daren) spam/ham (`0`: `3,672`, `1`: `1,499`), `4,646` unique cleaned |
| `data/raw/external_test.csv` | **`v1.1.0` train/test pool** | `18,650` | Multi-source `Phishing_Email.csv` (`Safe Email`: `11,322`, `Phishing Email`: `7,328`, `16` nulls, `92` truncated) |
| `data/raw/ceas_08_test.csv` | **`v1.1.0` train/test pool** | `39,154` | `CEAS_08` (`0`: `17,312`, `1`: `21,842`, `245` truncated) |
| `data/raw/nazario_test.csv` | **`v1.1.0` train/test pool** | `1,565` | Real-world Nazario phishing corpus (`1`: `1,565`, `2` truncated) |
| `data/raw/spamassassin_test.csv` | Cross-check (`v1.0.0`) | `5,809` | `3,785` body-prefix overlaps with `external_test.csv`; `1,971` truly unseen |
| `data/raw/trec_07_test.csv` | **Blind external benchmark** | `53,757` | **Never trained on** (`50,913` unique non-empty with `0` overlap vs `v1.1.0`) |
| `data/raw/nigerian_test.csv` | **Blind scam benchmark** | `3,332` | **Never trained on** (`3,235` unique non-empty scam-only emails vs `v1.1.0`) |

### Final `v1.1.0` Training Corpus (`models/metrics.json`)
- **Sources:** `external_test.csv` + `ceas_08_test.csv` + `nazario_test.csv`
- **Raw rows combined:** `59,369`
- **Null rows removed:** `16`
- **Rows truncated (> `20,000` chars):** `339`
- **Empty after `clean_text()` removed:** `3`
- **Exact `(text, label)` duplicates removed:** `1,150`
- **Normalized `clean_text` duplicates removed:** `6,870`
- **Final unique emails:** **`51,330`** (`0` safe: **`27,775`** / `54.1%`, `1` phishing: **`23,555`** / `45.9%`)
- **Stratified 80/20 split (`random_state=42`):** **`41,064`** train / **`10,266`** held-out test (`0` `clean_text` overlap)

### Final Hyperparameters & 5-Fold CV Scores (Train Only)
- **Best parameters (`refit="f1"`):**
  - `tfidf__ngram_range`: `(1, 2)`
  - `tfidf__min_df`: `1`
  - `tfidf__max_df`: `0.9`
  - `tfidf__sublinear_tf`: `True`
  - `nb__alpha`: `0.01`
- **5-fold StratifiedKFold CV means:** Precision **`0.995319`** · F1 **`0.982803`** · Accuracy **`0.984415`**

---

## 4. Complete Results & Confusion Matrices

### A. Final Model (`v1.1.0`, `threshold = 0.25`) — Active Model

#### Held-Out Test Set (`n = 10,266`, zero overlap)
| Metric | Value | Target |
| --- | ---: | ---: |
| **Accuracy** | **98.91%** (`0.989090`) | ~90% |
| **Precision** | **99.27%** (`0.992715`) | ~92% |
| **Recall** | **98.34%** (`0.983443`) | — |
| **F1 Score** | **98.81%** (`0.988057`) | — |
| **ROC-AUC** | **0.9993** (`0.999266`) | — |

| | Predicted Safe (`0`) | Predicted Phishing (`1`) |
| --- | ---: | ---: |
| **Actual Safe (`0`)** | **5,521** (`TN`, 99.4%) | **34** (`FP`, 0.6%) |
| **Actual Phishing (`1`)** | **78** (`FN`, 1.7%) | **4,633** (`TP`, 98.3%) |

Classification report (`v1.1.0` held-out test):
- **Safe (`0`):** precision `0.9861`, recall `0.9939`, F1 `0.9900`, support `5,555`
- **Phishing (`1`):** precision `0.9927`, recall `0.9834`, F1 `0.9881`, support `4,711`
- **Macro avg:** precision `0.9894`, recall `0.9887`, F1 `0.9890`
- **Weighted avg:** precision `0.9891`, recall `0.9891`, F1 `0.9891`

![PhishGuard v1.1.0 Held-Out Test Confusion Matrix](models/confusion_matrix.png)

#### Blind External Benchmark: `TREC_07` (`n = 50,913`, zero overlap)
| Metric | Value |
| --- | ---: |
| **Accuracy** | **83.38%** (`0.833834`) |
| **Precision** | **95.99%** (`0.959865`) |
| **Recall** | **72.02%** (`0.720189`) |
| **F1 Score** | **82.29%** (`0.822931`) |
| **ROC-AUC** | **0.9646** (`0.964581`) |

| | Predicted Safe (`0`) | Predicted Phishing (`1`) |
| --- | ---: | ---: |
| **Actual Safe (`0`)** | **22,794** (`TN`, 96.5%) | **822** (`FP`, 3.5%) |
| **Actual Phishing (`1`)** | **7,638** (`FN`, 28.0%) | **19,659** (`TP`, 72.0%) |

![PhishGuard v1.1.0 Blind TREC_07 Confusion Matrix](models/confusion_matrix_trec07.png)

#### Blind External Benchmark: `Nigerian_Fraud` (`n = 3,235`, scam-only, zero overlap)
- **Scam recall:** **`98.39%`** (**`3,183 / 3,235`** caught; `52` missed)

#### Combined Micro-Averaged Total (`66,320` two-class emails)

Across the held-out test set (`10,266`) plus blind `TREC_07` (`50,913`), `GPT` AI-generated phishing (`3,746`), and `infosec4tc` (`1,395`):

| Overall Metric | Score |
| --- | ---: |
| **Accuracy** | **85.06%** (`56,409 / 66,320`) |
| **Precision** | **94.01%** (`26,629 / 28,327`) |
| **Recall** | **76.43%** (`26,629 / 34,842`) · **`78.29%`** incl. `Nigerian_Fraud` (`3,235`) |
| **F1 Score** | **84.31%** |

| | Predicted Safe (`0`) | Predicted Phishing (`1`) |
| --- | ---: | ---: |
| **Actual Safe (`0`)** | **29,780** (`TN`, 94.6%) | **1,698** (`FP`, 5.4%) |
| **Actual Phishing (`1`)** | **8,213** (`FN`, 23.6%) | **26,629** (`TP`, 76.4%) |

---

### B. Historical Comparison Across All Iterations

| Model Version | Trained On | Evaluated On | `n` | Thresh | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0` (retired) | `emails.csv` (Enron) | In-domain test | `1,139` | `0.50` | `99.39%` | `99.63%` | `97.81%` | `98.71%` | `0.9999` |
| `v0` (retired) | `emails.csv` (Enron) | `spam_ham_dataset.csv` | `4,646` | `0.50` | `94.06%` | `94.25%` | `86.38%` | `90.14%` | `0.9870` |
| `v0` (retired) | `emails.csv` (Enron) | `external_test.csv` | `17,112` | `0.50` | `88.18%` | `79.25%` | `92.91%` | `85.54%` | `0.9607` |
| `v1.0.0` (retired) | `external_test.csv` | Held-out test | `3,423` | `0.50` | `98.39%` | `99.20%` | `96.50%` | `97.83%` | `0.9984` |
| `v1.0.0` (retired) | `external_test.csv` | `SpamAssassin` *(strict)* | `1,971` | `0.50` | `98.07%` | `97.61%` | `98.05%` | `97.83%` | `0.9973` |
| `v1.0.0` (retired) | `external_test.csv` | `CEAS_08` | `32,692` | `0.50` | `89.32%` | `94.32%` | `82.59%` | `88.06%` | `0.9714` |
| `v1.0.0` (retired) | `external_test.csv` | `TREC_07` | `50,915` | `0.50` | `83.74%` | `96.06%` | `72.65%` | `82.73%` | `0.9566` |
| `v1.0.0` (retired) | `external_test.csv` | `Nazario` *(phish-only)* | `1,526` | `0.50` | — | — | `74.05%` | — | — |
| `v1.0.0` (retired) | `external_test.csv` | `Nigerian_Fraud` | `3,231` | `0.50` | — | — | `98.89%` | — | — |
| **`v1.1.0` (active)** | **3-source blend** | **Held-out test** | **`10,266`** | **`0.25`** | **`98.91%`** | **`99.27%`** | **`98.34%`** | **`98.81%`** | **`0.9993`** |
| **`v1.1.0` (active)** | **3-source blend** | **Blind `TREC_07`** | **`50,913`** | **`0.25`** | **`83.38%`** | **`95.99%`** | **`72.02%`** | **`82.29%`** | **`0.9646`** |
| **`v1.1.0` (active)** | **3-source blend** | **Blind `Nigerian_Fraud`** | **`3,235`** | **`0.25`** | — | — | **`98.39%`** | — | — |

*(Note: In an experiment with `alpha=0.05` and `min_df=2` at `threshold = 0.25`, blind `TREC_07` recall reached `78.16%` / accuracy `86.29%` / precision `95.44%` (`FN = 5,962`, `FP = 1,019`). The active `v1.1.0` model uses the exact CV-selected `alpha=0.01`, `min_df=1` parameters.)*

---

## 5. Extreme Adversarial & Hard-Safe Stress Test (`v1.1.0`, `threshold = 0.25`)

**Overall:** **`16 / 18` (88.9%)** · **Phishing caught:** **`10 / 10` (100%, `0` FN)** · **Hard safe passed:** **`6 / 8` (`2` FP)**

| Result | Case | Expected | Predicted | Prob | Top Terms |
| --- | --- | --- | --- | ---: | --- |
| PASS | `SPEAR-CEO` (gift-card request) | `phishing` | `phishing` | `0.2562` | `to purchase`, `gift`, `email me` |
| PASS | `SPEAR-MFA` (IT MFA reset) | `phishing` | `phishing` | `0.9431` | `microsoft authenticator`, `authenticator app`, `it helpdesk` |
| PASS | `DOCUSIGN` (fake agreement) | `phishing` | `phishing` | `0.5546` | `received document`, `subject you`, `sign please` |
| PASS | `M365-EXPIRE` (password expiry) | `phishing` | `phishing` | `0.9998` | `subject password`, `notice your`, `by confirming` |
| PASS | `HTML-HIDDEN` (`<a href>` lure) | `phishing` | `phishing` | `0.9999` | `dear user`, `avoid suspension`, `important account` |
| PASS | `LEET-OBFUSC` (`P@ypal`/`l1mited`) | `phishing` | `phishing` | `0.9999` | `numtoken mited`, `mited`, `numtoken unt` |
| PASS | `SPACED-EVADE` (`V E R I F Y`) | `phishing` | `phishing` | `0.9997` | `hours click`, `account will`, `subject your` |
| PASS | `CRYPTO-SCAM` (airdrop seed phrase) | `phishing` | `phishing` | `0.9168` | `subject exclusive`, `congratulations you`, `airdrop` |
| PASS | `HR-PAYROLL` (direct deposit theft) | `phishing` | `phishing` | `0.5077` | `login credentials`, `routing number`, `updated our` |
| PASS | `FAKE-INVOICE` (overdue invoice + URL) | `phishing` | `phishing` | `0.7061` | `attached invoice`, `invoice numtoken`, `invoice` |
| PASS | `WORK-MTG` (sprint planning) | `safe` | `safe` | `0.0008` | `please update`, `update your`, `tomorrow hi` |
| PASS | `GITHUB-PR` (review request) | `safe` | `safe` | `0.0079` | `on pr`, `minute it`, `have minute` |
| PASS | `CASUAL-LUNCH` (coffee invite) | `safe` | `safe` | `0.0117` | `you free`, `today`, `free` |
| FAIL | `RECEIPT-LEG` (order confirmation) | `safe` | `phishing` | `0.8868` | `your package`, `order your`, `track your` |
| PASS | `NEWSLETTER` (engineering digest) | `safe` | `safe` | `0.0000` | `update your`, `tips`, `our` |
| PASS | `HR-REAL` (company holiday) | `safe` | `safe` | `0.0007` | `enjoy the`, `enjoy`, `quick` |
| FAIL | `BANK-INFO` (monthly eStatement) | `safe` | `phishing` | `0.9985` | `estatement`, `banking app`, `estatement is` |
| PASS | `TEAM-NOTES` (design sync notes) | `safe` | `safe` | `0.0004` | `for joining`, `shares`, `today` |

### Robustness & Latency
- **Edge cases (`6 / 6` crash-free):** empty, punctuation-only, `<script>`-only, Unicode/emojis, single word, and `50,000`-char body (truncated at `20,000` chars).
- **Inference latency:**
  - Before feature caching: `1,389.98 ms` avg (`1,562.76 ms` max)
  - After feature caching: **`14.46 ms` avg (`16.05 ms` max)** — **96× speedup**

---

## 6. API Contract, Extension & Tests

### FastAPI Endpoints (`backend/main.py`)
- `GET /health` → `{"status": "ok"}`
- `POST /predict`
  - Request: `{"subject": str, "body": str, "sender": str | null}`
  - Response: `{"label": "phishing" | "safe", "phishing_probability": float, "top_terms": list[str], "model_version": "1.1.0"}`
- Validation: truncates `body` > `20,000` chars; rejects empty/whitespace/non-analyzable text with HTTP `422`.
- CORS: allows only `chrome-extension://<32-char-id>` and `http(s)://localhost|127.0.0.1(:port)`.

### Automated Tests (`python -m pytest -v`)
- **`18 / 18` passed in `8.65s`**:
  - `tests/test_preprocess.py` (`7` tests): URL/email/number tokens, HTML stripping + link preservation, URL userinfo edge case, punctuation/case normalization, empty/`None` handling.
  - `tests/test_predict.py` (`4` tests): schema/bounds, phishing > safe ranking, threshold behavior, empty input resilience.
  - `tests/test_api.py` (`7` tests): `/health`, valid schema, `sender: null`, empty/whitespace `422`, script-only `422`, oversized body truncation, CORS allow/deny rules.

### Chrome Extension (`extension/`, Manifest V3)
- Permissions: `storage`, `activeTab`; host permissions for `mail.google.com`, `127.0.0.1:8000`, `localhost:8000`.
- `background.js` is the sole API caller, caches verdicts by Gmail `messageId` (max `200` entries), and returns `"Scanner offline"` on errors/timeouts.
- `content.js` keeps all Gmail selectors in `GMAIL_SELECTORS`, uses a debounced `MutationObserver` + `hashchange`, and renders dismissible banners via safe DOM APIs (`textContent`).
- `popup.html` / `popup.js` provide an on/off toggle (`chrome.storage.local`), live API health dot, active-email result card, and manual text checker.
- Custom anti-aliased shield PNG icons at `16×16`, `48×48`, and `128×128`.

---

## 7. Limitations & Future Roadmap

**Limitations:**
- **Text-only:** No sender-domain verification, SPF/DKIM/DMARC inspection, URL reputation checks, or attachment scanning — explains why legitimate bank alerts (`BANK-INFO`) and shipping confirmations (`RECEIPT-LEG`) triggered false positives.
- **Gmail DOM dependency:** Gmail may change minified class names over time (all selectors are centralized in `GMAIL_SELECTORS`).
- **English only:** Non-ASCII characters are stripped during preprocessing.
- **Sharp probabilities:** `nb__alpha=0.01` pushes scores sharply toward `0.0` or `1.0`.
- **Local server required:** Needs `uvicorn backend.main:app --port 8000` running locally.

**Future Enhancements:**
- Export TF-IDF vocab, IDF weights, and Naive Bayes log-probabilities to JSON for **100% offline in-browser JS inference**
- Add **sender-domain mismatch, URL-count, and suspicious-TLD** features
- Add **Outlook on the Web** support
- Benchmark calibrated `LogisticRegression` / `ComplementNB` and character n-grams (`analyzer="char_wb"`)

<!-- PhishGuard — developed by Satish Kohale -->
