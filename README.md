# Multilingual ToxicGuard AI (ToxiGuard AI)

A unified multilingual hate speech and toxic comment detection platform powered by **XLM-RoBERTa Base** (`FacebookAI/xlm-roberta-base`), **Captum Integrated Gradients** explainability, a **Flask + SQLite** REST backend, and a **React + Vite + Tailwind CSS** dashboard.

---

## 1. Project Overview

Online moderation across India and global multilingual communities faces severe challenges due to **script diversity**, **Romanized transliteration**, and **intra-sentential code-mixing**. Instead of maintaining brittle, separate monolingual classifiers, **Multilingual ToxicGuard AI** uses a single unified `FacebookAI/xlm-roberta-base` transformer fine-tuned across:

- **English** (`"Your behavior is disgusting"`)
- **Hindi (Devanagari)** (`"तुम बहुत बुरे हो"`)
- **Roman Hindi** (`"Tum bahut bure ho"`)
- **Kannada (Kannada script)** (`"ನೀನು ತುಂಬಾ ಕೆಟ್ಟವನು"`)
- **Roman Kannada** (`"Neenu tumba kettavanu"`)
- **English-Hindi Code-Mixed** (`"Yaar tum bahut stupid ho"`)
- **English-Kannada Code-Mixed** (`"Bro neenu tumba stupid mathadtiya"`)

---

## 2. Problem Statement

Traditional toxicity moderation models fail on regional languages and social media code-mixed text because:
1. Monolingual English models cannot process Devanagari, Kannada, or Romanized Indic slang.
2. Translating every comment into English destroys nuance, regional idioms, and code-mixed syntax.
3. Black-box predictions lack transparency, making human moderation review difficult.

---

## 3. Objectives

- Build an end-to-end dataset harmonization, deduplication, and validation pipeline avoiding cross-split data leakage.
- Preserve expressive cues (emojis, repeated emphasis, regional slang) via gentle Unicode normalization.
- Fine-tune one unified `FacebookAI/xlm-roberta-base` binary classifier (`0 = Non-toxic`, `1 = Toxic`) on Google Colab GPU.
- Provide token-level and word-level **Explainable AI** via **Captum LayerIntegratedGradients** with perturbation faithfulness validation.
- Deliver a production-structured Flask REST API, SQLite prediction history, and modern React SaaS dashboard (**ToxiGuard AI**).

---

## 4. Key Features

- **Unified Multilingual Inference**: One XLM-RoBERTa Base checkpoint handles English, Hindi, Kannada, Romanized, and Code-Mixed inputs.
- **Script & Language Identification**: Unicode script profiling + lexicon-based disambiguation with explicit `Uncertain` and `Unsupported` states.
- **Explainable AI**: Captum Integrated Gradients with SentencePiece (`▁`) subword-to-word aggregation, inline highlights, and token-deletion validation.
- **Interactive Dashboard**: KPIs, Recharts analytics, Comment Analyzer, Explainable AI inspector, searchable/filterable SQLite history, and Light/Dark mode.
- **Strict Honesty Guarantee**: When no trained model checkpoint is present in `models/xlmr_toxiguard/`, the API cleanly returns HTTP `503 MODEL_NOT_READY` rather than substituting fake predictions.

---

## 5. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **ML & NLP** | Python, PyTorch, Hugging Face Transformers (`FacebookAI/xlm-roberta-base`), Captum, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn |
| **Backend & DB** | Flask, Flask-CORS, SQLAlchemy, SQLite |
| **Frontend** | React 18, Vite, Tailwind CSS, Recharts, Lucide React, Axios |
| **Training** | Google Colab GPU (`notebooks/multilingual_toxicity_training.ipynb`) |

---

## 6. System Architecture

```text
React Frontend (ToxiGuard AI - Vite + Tailwind + Recharts)
        │  REST / JSON (Axios)
        ▼
Flask REST API (backend/app.py)
  ├── /api/health      ──► Model readiness + SQLite status
  ├── /api/predict     ──► Preprocessing ──► XLM-RoBERTa Inference ──► SQLite (PredictionHistory)
  ├── /api/explain     ──► Preprocessing ──► Captum LayerIntegratedGradients + Perturbation Test
  ├── /api/analytics   ──► Aggregated metrics from SQLite
  └── /api/history     ──► Search, filter, delete SQLite records
```

---

## 7. Dataset Sources & Licenses

Place manually downloaded public datasets under `dataset/raw/`:

| Language | Dataset | Location | License / Access Notes |
| :--- | :--- | :--- | :--- |
| **English** | Jigsaw Toxic Comment Classification | `dataset/raw/english/` | Kaggle competition rules acceptance required; research use |
| **Hindi** | HASOC Hindi (2019/2020/2021) | `dataset/raw/hindi/` | Shared-task registration / academic research license |
| **Hindi-English** | Public Hinglish Hate/Offensive datasets (e.g., Bohra et al. / HEOT) | `dataset/raw/hindi/` | Refer to respective repository academic license |
| **Kannada** | DravidianLangTech Kannada Offensive Language | `dataset/raw/kannada/` | Shared-task / HuggingFace terms acceptance |

### Label Mapping Policy
- `0 = Non-toxic`: benign, clean, or `Not_offensive` / `NOT` comments.
- `1 = Toxic`: Jigsaw (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`), HASOC (`HOF`, `HATE`, `OFFN`, `PRFN`), and DravidianLangTech (`Offensive_Untargeted`, `Offensive_Targeted_Insult_*`).
- `not-Kannada` noise tags are excluded during harmonization. Hate speech, profanity, and offensive language are distinct phenomena unified here solely for binary moderation triage.

---

## 8. Dataset Preparation

```bash
python -m dataset.merge_datasets
python -m dataset.validate_dataset
python -m dataset.dataset_analysis
```

Outputs:
- `dataset/processed/{merged,train,val,test}.csv` (schema: `text, language, label, source, script`)
- `dataset/processed/annotation_policy.json`
- `reports/dataset_charts/*.png` (language, toxicity, source, script distributions)

---

## 9. Model Architecture & Training (Google Colab GPU)

- **Base Model**: `FacebookAI/xlm-roberta-base`
- **Max Length**: `128` | **Batch Size**: `16` | **LR**: `2e-5` | **Optimizer**: `AdamW` | **Epochs**: `3–5`
- **Loss**: Balanced Weighted Cross-Entropy (`compute_class_weight`)
- **Checkpoint Selection**: Early stopping on validation Macro F1.

### Training in Google Colab
1. Open [notebooks/multilingual_toxicity_training.ipynb](notebooks/multilingual_toxicity_training.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
2. Upload your `dataset/processed/` files (`merged.csv`, `train.csv`, `val.csv`, `test.csv`) to `/content/data/processed/`.
3. Keep `USE_SAMPLE_DEMO_ONLY = False` for real training (set `True` only for a pipeline smoke test).
4. Run all cells through Section 20 to export and download `xlmr_toxiguard.zip`.
5. Extract `xlmr_toxiguard.zip` into `multilingual-toxiguard/models/xlmr_toxiguard/`.

---

## 10. Evaluation & Experiments

Run offline evaluation & model comparison:
```bash
python -m ml.evaluate
python -m ml.compare_models
```
Includes Accuracy, Precision, Recall, Macro F1, Confusion Matrix, per-language breakdown (including Roman & code-mixed slices), false-positive/negative error analysis, cross-lingual leakage guard (`check_cross_lingual_isolation`), TF-IDF + Logistic Regression baseline, and optional `google/muril-base-cased` comparison config.

---

## 11. Explainable AI

Implemented in `ml/explainability.py`:
- Uses Captum `LayerIntegratedGradients` against `model.get_input_embeddings()`.
- Keeps boundary `<s>` / `</s>` tokens intact in the baseline while padding content positions.
- Merges SentencePiece `▁` subwords into word-level attribution scores.
- Runs **Perturbation Faithfulness Validation** by deleting top-attributed words and measuring target probability drop.

---

## 12. Backend Setup

```bash
cd multilingual-toxiguard
.venv\Scripts\activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m backend.app
```
Server runs on `http://127.0.0.1:5000`. Configure optional settings via `backend/.env` (see `backend/.env.example`).

---

## 13. Frontend Setup

```bash
cd multilingual-toxiguard/frontend
npm install
npm run dev
```
Dashboard runs on `http://localhost:5173` and proxies `/api/*` requests to `http://127.0.0.1:5000`.

---

## 14. API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend, SQLite, device (CPU/GPU), and model readiness status |
| `POST` | `/api/predict` | Classify text (`{"text": "...", "language": "auto"}`) and log to SQLite |
| `POST` | `/api/explain` | Compute Captum Integrated Gradients word attributions & faithfulness check |
| `GET` | `/api/analytics` | Total, toxic, non-toxic counts, detection rate, and language breakdowns |
| `GET` | `/api/history` | Paginated history with `?search=`, `?language=`, `?prediction=` filters |
| `DELETE` | `/api/history/<id>` | Delete a single stored record |
| `DELETE` | `/api/history` | Clear all stored prediction history |

---

## 15. Screenshots

> Add UI screenshots here after launching the Vite dev server (`npm run dev`) with your trained checkpoint:
> - Dashboard Overview (`docs/screenshots/dashboard.png`)
> - Comment Analyzer (`docs/screenshots/analyzer.png`)
> - Explainable AI Highlighting (`docs/screenshots/explainable_ai.png`)
> - Moderation Analytics & History (`docs/screenshots/analytics.png`)

---

## 16. Known Limitations

- Heuristic Romanized language identification may mark very short ambiguous Latin phrases as `Uncertain`.
- CPU inference and Integrated Gradients attribution computation are slower than GPU inference.
- Binary classification collapses distinct toxicity sub-categories (profanity vs hate speech vs threats) into a single moderation score.

## 17. Future Enhancements

- Multi-label fine-grained severity classification (threat, identity hate, profanity).
- Direct comparison experiments with `google/muril-base-cased` and `ai4bharat/indic-bert`.
- Streaming batch moderation and human-in-the-loop feedback export.
