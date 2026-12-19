# PhishGuard

**PhishGuard** is a Chrome extension (Manifest V3) backed by a local Python FastAPI REST API and a scikit-learn `TfidfVectorizer -> MultinomialNB` classifier that detects phishing emails directly inside Gmail.

When you open an email in Gmail, PhishGuard extracts the subject, sender, and body, classifies it locally via FastAPI, and injects a dismissible banner:
- **Red:** `⚠ Likely phishing (94%)` with up to 5 suspicious term chips explaining *why* it was flagged
- **Green:** `✓ Looks safe (99%)`
- **Amber:** `Scanner offline` if the local Python server is not running

No email text is ever logged, stored, or sent to any third-party cloud service.

---

## Architecture

```text
+---------+     +------------+     +---------------+     +-------------+     +------------------------+
|  Gmail  | --> | content.js | --> | background.js | --> |   FastAPI   | --> |   Naive Bayes Model    |
|  (DOM)  |     | (observer, |     | (service wkr, |     | /predict &  |     | TfidfVectorizer +      |
|         | <-- |  banner)   | <-- |  msg cache)   | <-- | /health     | <-- | MultinomialNB (.joblib)|
+---------+     +------------+     +---------------+     +-------------+     +------------------------+
```

- **`extension/content.js`**: Watches Gmail's single-page-app DOM via `MutationObserver` (all Gmail selectors live in one `GMAIL_SELECTORS` constant), extracts opened emails, renders dismissible banners safely with `textContent`.
- **`extension/background.js`**: The **only** extension script allowed to make network requests. Calls `POST /predict` and `GET /health` on `http://127.0.0.1:8000`, caches verdicts by Gmail `messageId`, and degrades gracefully when offline.
- **`backend/main.py` & `backend/schemas.py`**: Loads the trained model once at startup, validates inputs (rejects empty/non-analyzable text with `422`, truncates bodies > `20,000` chars), restricts CORS to `chrome-extension://` and `localhost`/`127.0.0.1`, and never logs email contents.
- **`ml/`**: Shared `clean_text()` preprocessing (`preprocess.py`), training with 5-fold stratified CV (`train.py`), held-out evaluation and confusion matrix plotting (`evaluate.py`), and cached inference with term-level explanations (`predict.py`).

---

## Project Structure

```text
phishing-email-detector/
├── README.md
├── RESULTS.md                     # Full experiment report, stress tests & history
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                       # Raw CSV datasets (external_test, ceas_08, nazario, trec_07, nigerian, emails)
│   └── processed/                 # Generated cleaned dataset & held-out test split
├── notebooks/
│   └── eda.ipynb                  # EDA on emails.csv (class balance, lengths, signal tokens, top words)
├── ml/
│   ├── __init__.py
│   ├── config.py                  # Paths, seed, threshold, dataset specs, CV grid
│   ├── preprocess.py              # Shared clean_text() used by training AND the API
│   ├── train.py                   # Build pipeline, 5-fold stratified CV, save model
│   ├── evaluate.py                # Metrics, confusion matrix PNG, metrics.json
│   └── predict.py                 # Cached loader, predict(subject, body) -> dict
├── models/
│   ├── phishing_nb.joblib         # Generated trained pipeline (gitignored, 116.78 MB)
│   ├── metrics.json               # Held-out test metrics (v1.1.0)
│   ├── confusion_matrix.png       # Held-out test confusion matrix plot
│   ├── metrics_trec07.json        # Blind external TREC_07 benchmark metrics
│   └── confusion_matrix_trec07.png # Blind external TREC_07 confusion matrix plot
├── backend/
│   ├── __init__.py
│   ├── main.py                # FastAPI app (/health, /predict)
│   └── schemas.py             # Pydantic request/response models
├── extension/
│   ├── manifest.json          # Manifest V3 config
│   ├── background.js          # Service worker (sole API client + message cache)
│   ├── content.js             # Gmail DOM observer + dismissible banner injector
│   ├── content.css
│   ├── popup.html
│   ├── popup.js
│   ├── popup.css
│   └── icons/                 # 16, 48, 128 px PNG icons
└── tests/
    ├── test_preprocess.py
    ├── test_predict.py
    └── test_api.py
```

---

## Setup & Usage

### 1. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
cd phishing-email-detector
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
cd phishing-email-detector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Windows tip:** If Windows Smart App Control / Application Control blocks `pip.exe`, `pytest.exe`, `uvicorn.exe`, or newer Python 3.14 `scikit-learn` `.pyd` wheels, use **Python 3.10** with `scikit-learn==1.6.1` and invoke tools via `python -m pip`, `python -m pytest`, and `python -m uvicorn`.

### 2. Train and evaluate the model

Place the labeled CSV dataset(s) configured in `ml/config.py` under `data/raw/` (by default `TRAINING_SOURCES` blends `external_test.csv`, `ceas_08_test.csv`, and `nazario_test.csv` while keeping `trec_07_test.csv` and `nigerian_test.csv` untouched as blind benchmarks), then run:

```bash
python -m ml.train
```

This writes:
- `models/phishing_nb.joblib`
- `models/metrics.json`
- `models/confusion_matrix.png`
- `data/processed/emails_clean.csv` and `data/processed/test_split.csv`

To re-evaluate the saved model on the held-out test split without retraining:
```bash
python -m ml.evaluate
```

To run the full test suite:
```bash
python -m pytest -v
```

### 3. Start the local FastAPI backend

```bash
uvicorn backend.main:app --port 8000
```
*(Or `python -m uvicorn backend.main:app --port 8000` on Windows.)*

Quick checks:
- Health endpoint: `http://127.0.0.1:8000/health` → `{"status":"ok"}`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

*(Note: visiting the root `/` URL returns `{"detail":"Not Found"}` by design; only `/health` and `/predict` are exposed.)*

### 4. Load the Chrome extension

1. Open Chrome and go to `chrome://extensions`.
2. Turn **Developer mode** ON (top right).
3. Click **Load unpacked**.
4. Select the `phishing-email-detector/extension` folder.
5. Click the **PhishGuard** icon in the toolbar — confirm the status dot turns green (**API Online**), try the **Manual text check**, and open any email in [Gmail](https://mail.google.com/).

---

## Results (`v1.1.0`, from `models/metrics.json`)

> For the full experiment history, every confusion matrix, adversarial stress tests, edge cases, and failure-to-fix breakdown, see **[RESULTS.md](RESULTS.md)**.

The active model was trained on a multi-source corpus blending `Phishing_Email.csv` (`external_test.csv`), `CEAS_08`, and `Nazario`:

- **Raw rows:** `59,369` (`16` nulls removed, `339` bodies truncated at `20,000` chars, `3` empty after cleaning removed)
- **Deduplication:** `1,150` exact duplicates + `6,870` additional `clean_text` duplicates removed → **`51,330` unique emails** (`27,775` safe / `23,555` phishing)
- **Split:** Stratified 80/20 (`41,064` train / `10,266` held-out test, `random_state=42`, zero `clean_text` overlap)
- **Best CV params (`refit="f1"`):** `ngram_range=(1, 2)`, `min_df=1`, `max_df=0.9`, `sublinear_tf=True`, `nb__alpha=0.01`
- **5-fold CV means (train):** Precision `0.9953` · F1 `0.9828` · Accuracy `0.9844`
- **Decision threshold:** `0.25` (tuned from `0.50` to cut missed phishing emails while keeping precision > `95%`)
- **Inference latency:** `~14.5 ms` average per email (with cached vocabulary names and class log-probability differences)

### Held-Out Test Set (`n = 10,266`)

| Metric | Result | Target |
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

![PhishGuard Held-Out Test Confusion Matrix](models/confusion_matrix.png)

### Combined Micro-Averaged Total (`66,320` two-class emails)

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

### Additional Blind External Benchmarks (Zero Overlap with Training)

To verify generalization beyond the training distribution, `v1.1.0` was also evaluated on two completely untouched datasets (`threshold = 0.25`):

| Blind Dataset | Emails | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TREC_07** | `50,913` | `83.38%` | **95.99%** | `72.02%` | `82.29%` | **0.9646** |
| **Nigerian_Fraud** *(scam-only)* | `3,235` | — | — | **98.39%** (`3,183 / 3,235`) | — | — |

- On `TREC_07`: `TN = 22,794`, `FP = 822` (3.5% false alarm rate), `FN = 7,638`, `TP = 19,659`.
- On an **18-email adversarial stress test** (10 modern/spear-phishing/obfuscated attacks + 8 hard legitimate emails): **16 / 18 (88.9%)** — caught **10 / 10** phishing attacks (`0` false negatives); the **2** false positives were legitimate order-confirmation and bank-eStatement emails whose vocabulary overlaps heavily with phishing lures.

*(Note: Training initially on single-inbox Enron `emails.csv` scored `99.4%` in-domain due to `enron`/`vince`/`kaminski` shortcut words, but dropped to `88.2%` accuracy / `79.3%` precision on external data. Blending multi-source corpora resolved that single-inbox bias.)*

---

## Limitations

- **Text-only model:** PhishGuard analyzes only email text (subject + body). It does **not** verify sender domains, SPF/DKIM/DMARC headers, redirect chains, domain age, or attachments. Legitimate bank alerts or order confirmations using phishing-like wording can trigger false alarms, and visually convincing spear-phishing with minimal text can evade detection.
- **Gmail DOM fragility:** Gmail updates its minified CSS class names periodically. All selectors are isolated in `GMAIL_SELECTORS` at the top of `extension/content.js` so they can be updated in one place.
- **English only:** Preprocessing strips non-ASCII characters and the training datasets are English corpora; non-English emails are not supported accurately.
- **Recall drop on novel distributions & sharp probabilities:** With `nb__alpha=0.01`, Naive Bayes outputs probabilities close to `0.0` or `1.0` and missed ~`28%` of unseen `TREC_07` spam/phishing emails at `threshold = 0.25`. Raising `alpha` slightly (or trying `ComplementNB` / `LogisticRegression`) produces better-calibrated probabilities.
- **Local server required:** Automatic scanning requires `uvicorn backend.main:app --port 8000` running on the user's machine; otherwise the extension displays `"Scanner offline"`.

---

## Optional Future Enhancements

- Export the TF-IDF vocabulary, IDF weights, and Naive Bayes log-probabilities to JSON for **offline in-browser JS inference** (no Python server needed)
- Add **sender-domain, URL-count, and suspicious-TLD** features alongside TF-IDF
- Add **Outlook on the Web** content-script support
- Compare `MultinomialNB` against calibrated `LogisticRegression` / `ComplementNB` and character n-grams (`analyzer="char_wb"`)

<!-- PhishGuard — developed by Satish Kohale -->
