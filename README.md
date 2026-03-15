# ITSM Triage Copilot with LoRA Fine-Tuning

A lightweight GenAI project that reformulates raw IT support tickets into a **structured ITSM triage workflow**.
The model reads a ticket and returns strict JSON with:

- `category`
- `priority`
- `routing_group`
- `first_response_steps`
- `pii_redaction_applied`
- `confidence`

This repository contains the **clean final LoRA workflow only**.
It focuses on dataset preparation, parameter-efficient fine-tuning, and evaluation of structured ITSM outputs.

## Overview

The original dataset is a ticket classification dataset.
In this project, it is converted into an instruction-tuning pipeline so the model can do more than just assign a label.

Given an IT support ticket, the system is designed to:

1. classify it into one of the supported ITSM categories
2. estimate a priority level
3. suggest a routing group
4. generate first-response actions
5. preserve a strict JSON output contract for downstream use

## Dataset

Source dataset: **Classification of IT Support Tickets** from Zenodo.

The raw dataset provides:
- ticket text
- category label

The project expands this into a structured instruction-tuning task.
Some target fields are engineered during preprocessing:

- `priority` is derived from keyword heuristics
- `routing_group` is mapped from the category
- `first_response_steps` are category-based templates
- `pii_redaction_applied` is set by regex-based redaction
- `confidence` is a fixed placeholder value in training targets

So the strongest original supervised signal remains **category prediction**.

## Model and training setup

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`
- Fine-tuning method: **LoRA**
- Framework: **LLaMA-Factory**
- LoRA rank: `16`
- LoRA alpha: `32`
- LoRA dropout: `0.05`
- Target modules: `q_proj,v_proj`
- Epochs: `3`
- Learning rate: `1e-4`

## Why LoRA

LoRA (**Low-Rank Adaptation**) fine-tunes a model by freezing the base weights and learning a small set of trainable adapter weights.
This makes training:

- more memory efficient
- faster
- cheaper
- easier to reproduce on limited hardware

In this project, LoRA is used to adapt the base instruction model to:

- the ITSM label space
- the required JSON schema
- domain-specific ticket triage behavior

## Final evaluation summary

Best clean result from the final LoRA run:

| Run | Accuracy | Macro-F1 | JSON valid rate | Schema valid rate |
|---|---:|---:|---:|---:|
| Baseline | 0.3866 | 0.1492 | 0.9970 | 0.9726 |
| LoRA | 0.6271 | 0.4864 | 0.9985 | 0.9924 |

### What improved

- Accuracy improved by **+24.05 points**
- Macro-F1 improved by **+0.3371**
- JSON validity stayed near **100%**
- Schema validity improved from **97.26%** to **99.24%**

The largest gain came from better category discrimination.
After fine-tuning, the model was much better at selecting the correct specific ITSM class instead of collapsing many cases into generic support categories.

## Repository structure

```text
ITSM Triage Copilot with LoRA/
├── 01_itsm_triage_lora_portfolio_github.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── itsm_lora_sft.yaml
└── scripts/
    ├── build_itsm_alpaca.py
    └── eval_lora.py
```

## Quick start

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd "ITSM Triage Copilot with LoRA"
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
Open and run:

- `01_itsm_triage_lora_portfolio_github.ipynb`

The notebook will:
- download the raw dataset
- build the instruction-tuning dataset
- create the LoRA config
- train the adapter
- compare baseline vs LoRA
- run the final evaluation

## Scripts

### Build the dataset
```bash
python scripts/build_itsm_alpaca.py --raw_dir data/raw --out_dir data/processed
```

### Train with LLaMA-Factory
```bash
cd external/LLaMA-Factory
llamafactory-cli train ../../configs/itsm_lora_sft.yaml
```

### Run evaluation
```bash
cd ../..
python scripts/eval_lora.py
```

## Metrics explained

- **Accuracy**: fraction of test tickets whose predicted category exactly matches the ground-truth category
- **Macro-F1**: average F1 across classes, treating each class equally
- **JSON valid rate**: how often the model output parses as JSON
- **Schema valid rate**: how often the JSON also matches the expected output contract

## Limitations

- Priority, routing, and first-response steps are partly engineered targets, not original human annotations
- Confidence is a placeholder target, not a calibrated uncertainty estimate
- Some classes such as **O365** and **Active Directory** remain harder than others

## Notes

Large generated artifacts such as datasets, caches, checkpoints, and cloned external frameworks should not be committed to the repository.
They can be recreated locally by running the notebook or scripts.
