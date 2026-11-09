# Aspect-based Risk-Disclosure Tone Analysis

This project analyzes risk disclosure in Indonesian listed companies’ annual reports. Using DeBERTa-v3-large, it predicts a financial aspect and disclosure tone for each risk-indicative sentence, comparing separate single-task classifiers with a shared multi-task model.

The workflow extracts Management Discussion and Analysis (MD&A) text, classifies sentences, and aggregates predictions into document-level features. The accompanying paper studies their usefulness for predicting relative stock performance.

```text
.
|-- train_single_task.ipynb     # Separate tone and aspect classifiers
|-- train_multi_task.ipynb      # Shared encoder with two task heads
|-- batch_inference.ipynb       # Document inference and aggregation
|-- data/
|   |-- splits/                 # Train, val, and test sets before augmentation
|   |-- augmentation/           # Four pseudo-labeled data variants
|   `-- dictionaries/           # Risk and aspect keywords
|-- models/                     # Final weights, configs, and tokenizers
`-- outputs/                    # Local training and inference results
```

## Results

Test results:

| Model | Augmentation | Tone macro F1 | Aspect macro F1 | Joint accuracy |
| --- | --- | ---: | ---: | ---: |
| Keyword baseline | None | 0.580 | N/A | N/A |
| Single-task | 2x equal | **0.890** | 0.711 | 0.776 |
| Multi-task | 4x distribution | 0.847 | **0.788** | **0.794** |

