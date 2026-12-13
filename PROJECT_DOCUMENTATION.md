# Multilingual ToxicGuard AI — Technical Project Documentation

## 1. Abstract
Multilingual ToxicGuard AI is an end-to-end natural language processing and web moderation system designed to detect toxic comments across **English**, **Hindi (Devanagari & Romanized)**, **Kannada (Kannada script & Romanized)**, **Hindi-English Code-Mixed**, and **Kannada-English Code-Mixed** text. Rather than training isolated monolingual classifiers or relying on error-prone machine translation, the system employs a single unified **XLM-RoBERTa Base** (`FacebookAI/xlm-roberta-base`) transformer fine-tuned on harmonized public toxicity datasets. To ensure interpretability and moderation accountability, predictions are paired with **Captum Integrated Gradients** word-level attributions and token-deletion perturbation checks, exposed via a **Flask** REST API backed by **SQLite** and visualized in a **React (ToxiGuard AI)** dashboard.

---

## 2. Introduction
User-generated content on social platforms in multilingual regions frequently alternates between native scripts, phonetic Romanized spellings, and English code-switching within a single sentence. Automated moderation pipelines must recognize cross-lingual toxicity cues without stripping regional slang, emojis, or emphatic punctuation, while offering transparent explanations for why a comment was flagged.

---

## 3. Existing System
Conventional moderation pipelines typically exhibit one or more of the following limitations:
- **Monolingual Scope**: Trained solely on English datasets (e.g., Jigsaw), failing on Hindi, Kannada, and Romanized Indic slang.
- **Translation Bottlenecks**: Translating non-English or code-mixed text into English introduces latency, drops slang/morphological cues, and fails on phonetic Roman spellings.
- **Opaque Outputs**: Standard classifiers output binary scores without highlighting influential tokens or verifying attribution faithfulness.

---

## 4. Proposed System
Multilingual ToxicGuard AI addresses these gaps through:
1. **Unified Multilingual Backbone**: A single `FacebookAI/xlm-roberta-base` encoder with a shared SentencePiece vocabulary handles all target scripts and code-mixed inputs.
2. **Gentle Multilingual Preprocessing**: Preserves emojis, regional slang, and repeated emphasis while applying NFC Unicode normalization and `[URL]` / `@user` anonymization.
3. **Leakage-Free Dataset Harmonization**: Deduplicates normalized text prior to stratified language- and source-aware splitting.
4. **Faithful Explainability**: Captum `LayerIntegratedGradients` aggregates SentencePiece subwords into word-level scores and validates attributions via perturbation masking.
5. **Full-Stack Deployment**: Flask API + SQLAlchemy/SQLite persistence + React/Recharts SaaS UI.

---

## 5. Literature Review (Placeholder)
> *Insert verified citations from your institutional literature survey here (e.g., Jigsaw toxic comment benchmarks, HASOC shared task overview papers, DravidianLangTech Kannada offensive language shared task overview papers, XLM-RoBERTa Conneau et al., and Integrated Gradients Sundararajan et al.). Do not fabricate bibliographic entries or experimental comparisons.*

- **[Placeholder 1]**: Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa).
- **[Placeholder 2]**: HASOC Shared Task on Hate Speech and Offensive Content Identification in Indo-European Languages.
- **[Placeholder 3]**: DravidianLangTech Shared Task on Offensive Language Identification in Dravidian Languages (Kannada).
- **[Placeholder 4]**: Axiomatic Attribution for Deep Networks (Integrated Gradients).

---

## 6. Methodology
1. **Data Collection & Harmonization (`dataset/merge_datasets.py`)**: Load Jigsaw English, HASOC Hindi, Hinglish code-mixed, and DravidianLangTech Kannada corpora into a unified schema (`text, language, label, source, script`).
2. **Preprocessing & Language ID (`ml/preprocessing.py`, `ml/language_detection.py`)**: Script ratio analysis + Romanized lexicon disambiguation supporting `Uncertain` and `Unsupported` outcomes.
3. **Model Training (`ml/train.py`, `notebooks/multilingual_toxicity_training.ipynb`)**: Fine-tune `FacebookAI/xlm-roberta-base` on Google Colab GPU with AdamW (`lr=2e-5`), balanced class weights, linear warmup, and early stopping on validation Macro F1.
4. **Evaluation (`ml/evaluate.py`, `ml/compare_models.py`)**: Overall and per-language metrics, error analysis, and TF-IDF + Logistic Regression baseline comparison.
5. **Explainability (`ml/explainability.py`)**: Captum `LayerIntegratedGradients` with SentencePiece merging and token-deletion validation.

---

## 7. System Architecture
- **ML Layer (`ml/`)**: Preprocessing, language detection, PyTorch dataset/training, evaluation, comparison, predictor, Captum explainer.
- **API Layer (`backend/`)**: Flask factory (`create_app`), single-load `ModelService`, REST routes (`/api/health`, `/api/predict`, `/api/explain`, `/api/analytics`, `/api/history`), SQLite ORM (`PredictionHistory`).
- **Presentation Layer (`frontend/`)**: React + Vite + Tailwind CSS + Recharts (`Dashboard`, `Comment Analyzer`, `Explainable AI`, `Analytics`, `History`).

---

## 8. Implementation
- **Model Configuration**: `max_length=128`, `batch_size=16`, `learning_rate=2e-5`, `epochs=4`, `seed=42`.
- **Database Schema (`prediction_history`)**: `id`, `input_text`, `detected_language`, `script`, `predicted_label`, `confidence`, `toxic_probability`, `non_toxic_probability`, `created_at`.
- **Error Resilience**: Returns HTTP `503 MODEL_NOT_READY` when no trained checkpoint is loaded rather than generating synthetic predictions.

---

## 9. Experimental Design
1. **Experiment 1 — Individual Language Performance**: Evaluate per-language F1 on English, Hindi, and Kannada subsets.
2. **Experiment 2 — Combined Multilingual Training**: Evaluate unified XLM-RoBERTa trained on the combined dataset.
3. **Experiment 3 — Cross-Lingual Transfer**: Train with target language strictly excluded (`check_cross_lingual_isolation`) and evaluate zero-shot transfer.
4. **Experiment 4 — Roman-Script & Code-Mixed Evaluation**: Dedicated evaluation slice across Roman Hindi, Roman Kannada, Hinglish, and Kanglish.
5. **Experiment 5 — Model Comparison**: Compare TF-IDF + Logistic Regression baseline vs XLM-RoBERTa Base (and optional `google/muril-base-cased`).

---

## 10. Results Template
> *Populate this table strictly from `reports/evaluation/evaluation_report.json` and `reports/evaluation/model_comparison.json` after running Colab GPU training on the real datasets.*

| Model / Slice | Accuracy | Macro Precision | Macro Recall | Macro F1 | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression (Overall) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| XLM-RoBERTa Base (Overall) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| — English | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| — Hindi (Devanagari) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| — Kannada | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| — Roman Hindi | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| — Roman Kannada | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| — Code-Mixed (Hinglish / Kanglish) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 11. Conclusion
Multilingual ToxicGuard AI provides a cohesive, transparent, and reproducible architecture for unified toxic comment detection across English, Hindi, Kannada, Romanized, and code-mixed text, combining transformer fine-tuning, rigorous leakage prevention, Captum explainability, and full-stack operational tooling.

---

## 12. Future Scope
- Multi-label classification separating hate speech, profanity, harassment, and threats.
- Active-learning feedback loop from moderator corrections in the dashboard.
- Quantized ONNX export for lower-latency CPU deployment.
