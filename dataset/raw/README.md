# Raw Datasets Directory

Place downloaded public datasets in the corresponding language subdirectories before running `python -m dataset.merge_datasets`.

## 1. English (`dataset/raw/english/`)
- **Jigsaw Toxic Comment Classification Challenge**
  - Source: Kaggle (`jigsaw-toxic-comment-classification-challenge`)
  - Expected file: `train.csv` (columns: `id`, `comment_text`, `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`)
  - Manual step: Accept the Kaggle competition rules and download `train.csv` using Kaggle CLI or web UI.
  - License: CC0 / Kaggle Competition terms (research & non-commercial evaluation).

## 2. Hindi & Hindi-English Code-Mixed (`dataset/raw/hindi/`)
- **HASOC Hindi (2019 / 2020 / 2021)**
  - Source: HASOC FIRE Shared Task (`hasocfire.github.io`)
  - Expected file: CSV or TSV with `text` and `task_1` (`HOF` / `NOT`) or `label`.
  - Manual step: Register/download from HASOC shared task repository.
- **Hindi-English Code-Mixed (e.g., Bohra et al. / Mathur et al. HEOT)**
  - Source: Public GitHub / ACL Anthology resources where licensing permits.
  - Expected file: CSV or TSV with `text`/`tweet` and `label` (`0`/`1` or `offensive`/`hate`/`non-offensive`).

## 3. Kannada & Kannada-English Code-Mixed (`dataset/raw/kannada/`)
- **DravidianLangTech Kannada Offensive Language Identification**
  - Source: DravidianLangTech @ EACL / ACL / HuggingFace (`kannada_offensive`)
  - Expected file: CSV or TSV with `text` and `label` (`Not_offensive`, `Offensive_Untargeted`, `Offensive_Targeted_Insult_*`, etc.).
  - Manual step: Download from DravidianLangTech shared task page or HuggingFace Hub (accept dataset terms if gated).

> **Note:** No datasets are fabricated or bundled as real training data. Once placed in `dataset/raw/`, run:
> ```bash
> python -m dataset.merge_datasets
> python -m dataset.validate_dataset
> python -m dataset.dataset_analysis
> ```
