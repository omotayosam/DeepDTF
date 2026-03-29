# DeepDTF: Neuro-Symbolic Graph Autoencoders for Anomaly Detection

**Dual-Branch Drug–Tumor response prediction Framework**

An implementation of the [DeepDTF model](https://arxiv.org/pdf/2603.24265) – a Dual-Branch Transformer Fusion for
Multi-Omics Anticancer Drug Response Prediction.

---

## Overview

DeepDTF is an end-to-end dual-branchvTransformer fusion framework for joint log(IC50) regression and drug sensitivity classification.
The cell-line branch uses modality-specific encoders for multi-omics profiles with Transformer blocks to capture long-range dependencies, while the drug branch represents compounds as molecular graphs and encodes them with a GNN-Transformer to integrate local topology with
global context.

## Architecture

![DeepDTF Architecture](./architecture.png)

## Data

### Sources

GDCS2 - released oct 2023

## Installation

```bash
# Clone the repository
git clone https://github.com/omotayosam/DeepDTF.git
cd deepdtf

# Install dependencies
pip install torch torch-geometric rdkit scikit-learn numpy pandas
```

**Requirements:**

- Python ≥ 3.8+
- PyTorch ≥ 2.0
- PyTorch Geometric ≥ 2.3
- RDKit ≥ 2023.03
- scikit-learn ≥ 1.3
- numpy, pandas

---

## Usage

### Quick start — synthetic smoke test

copy the codes from deepdtf_visual.ipynb into a new .py file and run

```bash
python example.py
```

This generates synthetic data at reduced dimensionality and runs three training epochs to verify the full pipeline end-to-end.

### Preparing your own data

Build a list of record dicts (one per drug–cell line pair), then pass them to `build_dataloader`:

```python
from data import OmicsPreprocessor, build_dataloader

records = [
    {
        "cell_id":  "MDAMB231",
        "drug_id":  "Gefitinib",
        "omics":    OmicsPreprocessor.stack(ge, mut, cnv, prot, dprot),
        "smiles":   "CC1=CC2=C(C=C1)N=C(S2)NC3=CC(=CC(=C3)Cl)Cl",
        "log_ic50": -1.42,
    },
    # ...
]

train_loader = build_dataloader(records, batch_size=64, shuffle=True)
```

### Training

```python
from model import DeepDTF
from train import TrainConfig, train_deepdtf

model, history, test_metrics = train_deepdtf(
    train_loader = train_loader,
    val_loader   = val_loader,
    test_loader  = test_loader,
    model_kwargs = dict(
        omics_dim        = 55_634,   # GE + MUT + CNV + PROT(ASW)
        n_omics_tokens   = 64,
        d_model          = 256,
        nhead            = 8,
        gnn_layers       = 4,
        omics_tf_layers  = 4,
        drug_tf_layers   = 2,
        fusion_tf_layers = 4,
        dropout          = 0.1,
    ),
    train_cfg = TrainConfig(
        lr           = 1e-4,
        weight_decay = 1e-4,
        alpha        = 1.0,
        beta         = 1.0,
        gamma        = 2.0,
        epochs       = 100,
        patience     = 15,
        device       = "cuda",
    ),
)
```

### Inference

```python
model.eval()
y_hat, p_hat, label = model.predict(x_omics, drug_batch, threshold=0.5)
# y_hat  : predicted log(IC50)
# p_hat  : sensitivity probability
# label  : 1 = Sensitive, 0 = Resistant
```

---

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{DeepDTF2026,
  title={DeepDTF: Dual-Branch Transformer Fusion for Multi-Omics Anticancer Drug Response Prediction},
  year={2026},
  url={https://arxiv.org/pdf/2603.24265}
}
```

---
