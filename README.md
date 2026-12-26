<div align="center">

# Aspect-based Risk Disclosure Tone Analysis

![Python 3.10](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Base model: DeBERTa-v3-large](https://img.shields.io/badge/base%20model-DeBERTa--v3--large-FFD21E)

Classify the **tone** and **financial aspect** of risk-related sentences in the annual reports of Indonesian listed companies.

</div>

This repository contains the training data splits and notebooks for two approaches built on [DeBERTa-v3-large](https://huggingface.co/microsoft/deberta-v3-large): separate single-task classifiers, and one multi-task model with a shared encoder. A third notebook applies the single-task classifiers to full Management Discussion and Analysis (MD&A) documents and aggregates the predictions into document-level features. The accompanying paper studies whether those features help predict relative stock performance.

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Data](#data)
- [Repository structure](#repository-structure)
- [Contributing](#contributing)
- [License](#license)

## Results

Scores on the held-out test set of 683 sentences. Joint accuracy counts a sentence as correct only when both tone and aspect are correct.

| Model | Augmentation | Tone macro F1 | Aspect macro F1 | Joint accuracy |
| --- | --- | ---: | ---: | ---: |
| Keyword baseline | None | 0.580 | N/A | N/A |
| Single-task | 2x equal | **0.890** | 0.711 | 0.776 |
| Multi-task | 4x distribution | 0.847 | **0.788** | **0.794** |

The single-task tone classifier is strongest on tone, while the multi-task model is stronger on aspect and on joint accuracy. The keyword baseline has no aspect scores because its dictionary only covers tone.

## How it works

Each sentence receives one label per task:

| Task | Labels |
| --- | --- |
| Tone (3) | Positive, Negative, Neutral |
| Aspect (14) | Economics, Profit\|Loss, Dividend, Financing, Brand, Technology, Investment, Governance, Product\|Service, M&A, Legal, Environment, Social&People, Political |

Matched keywords are placed in front of the sentence before tokenization, and inputs are truncated to 256 tokens:

```text
[Risk Keywords: INCREASING Aspect Keywords: growth remained slow] However, growth remained slow and uneven, ...
```

- **Single-task:** one sequence classifier for tone and another for aspect.
- **Multi-task:** one shared encoder, with a separate attention pooling layer and classifier for each task.

Both notebooks train in two phases. Phase 1 uses early stopping on the validation set to find the best number of steps. Phase 2 trains a new model on the combined training and validation sets, with the step count scaled to the larger dataset.

## Getting started

### Requirements

- Python 3.10
- An NVIDIA GPU that supports `bf16` and TF32. The notebooks call CUDA directly and do not run on CPU.

### Installation

```bash
git clone https://github.com/FedrianzD/Multi-Task-Learning-for-Aspect-based-Risk-Disclosure-Tone-Analysis.git
cd Multi-Task-Learning-for-Aspect-based-Risk-Disclosure-Tone-Analysis
pip install "transformers[torch]" datasets evaluate accelerate sentencepiece protobuf pandas scikit-learn matplotlib seaborn nltk tqdm jupyter
```

Install a [PyTorch build](https://pytorch.org/get-started/locally/) that matches your CUDA version. Package versions are not pinned.

Start Jupyter from the repository root, because the notebooks use relative paths:

```bash
jupyter notebook
```

## Usage

### Train the single-task classifiers

Open `train_single_task.ipynb` and run it once per task, setting `MODE` to `'tone'` or `'aspect'`. The final model is saved to `outputs/single_task_<mode>/final_model/`.

### Train the multi-task model

Open `train_multi_task.ipynb`. The final model is saved to `outputs/multi_task/final_model/`.

### Choose a configuration

| Setting | Where | Options |
| --- | --- | --- |
| Augmentation set | `pd.read_csv(...)` under **Augmentation** | Any file in `data/augmentation/` |
| Aspect keyword dropout | `dropout_rate` | `0` for the aspect and multi-task models, `0.25` for the tone model |

The notebooks do not open with the configurations from the results table. To match it, select `2x_equal` for the single-task aspect model and `4x_train_dist` for the multi-task model.

### Run inference on documents

`batch_inference.ipynb` needs inputs that are not part of this repository:

1. Put MD&A text files anywhere under `data/MDA/`, named `<TICKER>_MDA_<YEAR>.txt`.
2. Copy your trained single-task models into `models/`, and point `LOCAL_MODEL_ASPECT_PATH` and `LOCAL_MODEL_TONE_PATH` to them.
3. Set `TAHUN_TARGET` to the report years you want to process.

Only sentences containing a positive or negative keyword from `EZ_Sentiment.csv` are classified. The notebook writes:

- `outputs/batch_inference/predictions.csv`: one row per document, with risk scores and counts for each tone and aspect pair.
- `outputs/batch_inference/sentences/`: one JSON file per document with sentence-level predictions.

## Data

| Path | Rows | Description |
| --- | ---: | --- |
| `data/splits/train.csv` | 1,255 | Labeled training sentences |
| `data/splits/val.csv` | 682 | Labeled validation sentences |
| `data/splits/test.csv` | 683 | Labeled test sentences |
| `data/augmentation/*_2x_equal.csv` | 2,549 | Pseudo-labels balanced across aspects |
| `data/augmentation/*_2x_train_dist.csv` | 2,505 | Pseudo-labels following the training distribution |
| `data/augmentation/*_4x_equal.csv` | 5,027 | Larger balanced set |
| `data/augmentation/*_4x_train_dist.csv` | 5,015 | Larger set following the training distribution |
| `data/dictionaries/EZ_Sentiment.csv` | 194 | Words labeled Positive, Negative, or Neutral |
| `data/dictionaries/train_keywords_combined.csv` | 1,937 | Training and validation sentences with their aspect keywords |

The labeled sentences come from 2023 reports. The pseudo-labeled sentences come from 2016–2025 reports, excluding 2023, and were labeled by a trained single-task model. No sentence appears in more than one split, and the notebooks remove augmented sentences that also occur in the validation or test set.

The split files share these columns: `Ticker`, `Year`, `Sentence`, `Tone_Keyword`, `Tone`, `Aspect`, `Aspect_Keyword`.

## Repository structure

```text
.
|-- train_single_task.ipynb     # Separate tone and aspect classifiers
|-- train_multi_task.ipynb      # Shared encoder with two task heads
|-- batch_inference.ipynb       # Document inference and aggregation
`-- data/
    |-- splits/                 # Train, validation, and test sets
    |-- augmentation/           # Four pseudo-labeled data variants
    `-- dictionaries/           # Tone and aspect keywords
```

`models/` and `outputs/` are created locally and ignored by Git.

## Contributing

Bug reports and suggestions are welcome through [GitHub Issues](https://github.com/FedrianzD/Multi-Task-Learning-for-Aspect-based-Risk-Disclosure-Tone-Analysis/issues). For larger changes, please open an issue before sending a pull request. Clear notebook outputs before committing.

## License

No license has been selected yet. Until one is added, please contact the repository owner before reusing the code or data.
