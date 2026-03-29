"""
data.py  -  DeepDTF data processing utilities
==============================================
Covers:
  . OmicsPreprocessor  : normalise / stack the six omics modalities
  . MolecularGraphBuilder : SMILES -> PyTorch Geometric Data object
  . DrugCellDataset    : torch Dataset that joins cell-line omics + drug graph
  . collate_fn         : custom collate for mixed omics-tensor + PyG-batch
  . sensitivity_label  : binarise log(IC50) per Eq. (15) in the paper

Dependencies: torch, torch_geometric, rdkit, numpy, pandas
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch

# RDKit is optional at import time; a clear error is raised at call time.
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    _RDKIT_AVAILABLE = True
except ImportError:
    _RDKIT_AVAILABLE = False


# --------------------------------------------
#   OMICS PREPROCESSING
#  --------------------------------------------

# Feature dimensions as described in Section III-A of the paper
OMICS_DIMS = {
    "GE":    17_777,   # Gene expression (RMA-normalised to [0,1])
    "MUT":   28_669,   # Binary mutation vector
    "CNV":      735,   # Ternary copy-number variation  {-1, 0, +1}
    "PROT":   8_453,   # Proteomics abundance
    "DPROT":  8_453,   # DPROT = PROT – healthy baseline  (ASW integrated)
    "METH":  56_146,   # DNA methylation cluster means
}


class OmicsPreprocessor:
    """
    Stacks and validates multi-omics feature vectors for a cell line.

    Follows Section III-A / III-B of the paper:
        GE  -> RMA-normalised to [0, 1]
        MUT -> binary {0, 1}
        CNV -> ternary {-1, 0, +1}
        PROT -> raw abundance (missing filled with 0)
        DPROT = PROT - x_healthy  (ASW: x_hat_c = x_c^PROT + x_c^DPROT)
        METH -> cluster-mean of 846-attribute methylation clusters
    """

    IC50_THRESHOLD: float = -2.0   # log(IC50) threshold for sensitivity label

    @staticmethod
    def asw_integrate(prot: np.ndarray, dprot: np.ndarray) -> np.ndarray:
        """Additive Shift Weighting integration (Eq. 14):
            x_hat_c^PROT = x_c^PROT + x_c^DPROT
        """
        return prot + dprot

    @staticmethod
    def stack(
        ge:    np.ndarray,
        mut:   np.ndarray,
        cnv:   np.ndarray,
        prot:  np.ndarray,
        dprot: np.ndarray,
        meth:  np.ndarray | None = None,
        use_meth: bool = False,
    ) -> np.ndarray:
        """
        Concatenating modalities into a single feature vector x_c.
        Uses ASW to integrate PROT and DPROT (keeps PROT dim = 8,453).

        Returns numpy array of dtype float32.
        """
        prot_asw = OmicsPreprocessor.asw_integrate(prot, dprot)
        parts = [ge, mut, cnv, prot_asw]
        if use_meth and meth is not None:
            parts.append(meth)
        x = np.concatenate(parts, axis=-1)
        return x.astype(np.float32)

    @staticmethod
    def sensitivity_label(log_ic50: float) -> int:
        """
        Eq. (15):  Label_{d,c} = 1 if log(IC50) < -2.0  (Sensitive)
                                  0 otherwise             (Resistant)
        """
        return int(log_ic50 < OmicsPreprocessor.IC50_THRESHOLD)


# -------------------------------
#   MOLECULAR GRAPH BUILDER
# -------------------------------

# OGB-style 9-dim atom features
_ATOM_FEATURES = {
    "atomic_num":     list(range(1, 119)) + ["misc"],   # 119 values -> idx 0..118
    "chirality":      ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW",
                       "CHI_TETRAHEDRAL_CCW", "CHI_OTHER"],
    "degree":         list(range(11)),
    "formal_charge":  [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
    "num_hs":         list(range(9)),
    "num_radical_e":  list(range(5)),
    "hybridization":  ["SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER"],
    "aromatic":       [False, True],
    "in_ring":        [False, True],
}

_BOND_FEATURES = {
    "bond_type": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"],
    "stereo":    ["STEREONONE", "STEREOZ", "STEREOE",
                  "STEREOCIS", "STEREOTRANS", "STEREOANY"],
    "is_conj":   [False, True],
}


def _safe_index(lst, val):
    try:
        return lst.index(val)
    except ValueError:
        return len(lst) - 1


def atom_features(atom) -> list[int]:
    """9-dimensional OGB categorical atom feature vector."""
    return [
        _safe_index(_ATOM_FEATURES["atomic_num"], atom.GetAtomicNum()),
        _safe_index(_ATOM_FEATURES["chirality"],
                    str(atom.GetChiralTag()).split(".")[-1]),
        _safe_index(_ATOM_FEATURES["degree"],      atom.GetTotalDegree()),
        _safe_index(_ATOM_FEATURES["formal_charge"],atom.GetFormalCharge()),
        _safe_index(_ATOM_FEATURES["num_hs"],       atom.GetTotalNumHs()),
        _safe_index(_ATOM_FEATURES["num_radical_e"],atom.GetNumRadicalElectrons()),
        _safe_index(_ATOM_FEATURES["hybridization"],
                    str(atom.GetHybridization()).split(".")[-1]),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
    ]


def bond_features(bond) -> list[int]:
    """3-dimensional OGB categorical bond feature vector."""
    return [
        _safe_index(_BOND_FEATURES["bond_type"],
                    str(bond.GetBondType()).split(".")[-1]),
        _safe_index(_BOND_FEATURES["stereo"],
                    str(bond.GetStereo()).split(".")[-1]),
        int(bond.GetIsConjugated()),
    ]


class MolecularGraphBuilder:
    """
    Convert a SMILES string to a PyTorch Geometric `Data` object.

        G_d = (V_d, E_d)
        each atom v ∈ V_d  -> 9-dim feature vector  h_v
        each bond (u,v)    -> 3-dim feature vector  e_{uv}

    Paper: 'We convert each drug d from its SMILES string into a
    molecular graph G_d = (V_d, E_d) using RDKit and represent it
    as a PyTorch Geometric (PyG) object.'
    """

    @staticmethod
    def from_smiles(smiles: str) -> Data | None:
        """
        Parameters
        ----------
        smiles : canonical SMILES string (e.g. from PubChem)

        Returns
        -------
        PyG Data object or None if the molecule could not be parsed.
        """
        if not _RDKIT_AVAILABLE:
            raise ImportError("RDKit is required: pip install rdkit")

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Node features  (N × 9)
        xs = [atom_features(a) for a in mol.GetAtoms()]
        x  = torch.tensor(xs, dtype=torch.long)  # (N, 9)

        # Edge index + edge features  (2×E,  E×3) — undirected -> both directions
        edge_indices: list[list[int]] = [[], []]
        edge_attrs: list[list[int]]   = []

        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            ef   = bond_features(bond)
            # Both directions
            edge_indices[0] += [i, j]
            edge_indices[1] += [j, i]
            edge_attrs      += [ef, ef]

        edge_index = torch.tensor(edge_indices, dtype=torch.long)  # (2, E)
        edge_attr  = torch.tensor(edge_attrs,   dtype=torch.long)  # (E, 3)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                    num_nodes=x.size(0))


# -------------------------------
# DATASET
# -------------------------------

class DrugCellDataset(Dataset):
    """
    PyTorch Dataset for drug-cell line response prediction.

    Each sample is a (omics_vector, drug_graph, log_ic50, sensitivity_label) tuple.

    Parameters
    ----------
    records : list of dicts with keys:
        'cell_id'   : str
        'drug_id'   : str
        'omics'     : np.ndarray  (already stacked, float32)
        'smiles'    : str
        'log_ic50'  : float
    cache_graphs : bool  pre-build all molecular graphs at __init__ time
    """

    def __init__(
        self,
        records: list[dict],
        cache_graphs: bool = True,
    ):
        self.records = records
        self._graph_cache: dict[str, Data | None] = {}

        if cache_graphs:
            unique_smiles = {r["smiles"] for r in records}
            for smi in unique_smiles:
                self._graph_cache[smi] = MolecularGraphBuilder.from_smiles(smi)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec    = self.records[idx]
        omics  = torch.tensor(rec["omics"], dtype=torch.float32)

        smi   = rec["smiles"]
        graph = (
            self._graph_cache.get(smi)
            if smi in self._graph_cache
            else MolecularGraphBuilder.from_smiles(smi)
        )
        if graph is None:
            # Fall-back: single-atom dummy graph
            graph = Data(
                x=torch.zeros(1, 9, dtype=torch.long),
                edge_index=torch.zeros(2, 0, dtype=torch.long),
                edge_attr=torch.zeros(0, 3, dtype=torch.long),
                num_nodes=1,
            )

        log_ic50  = torch.tensor(rec["log_ic50"], dtype=torch.float32)
        label     = torch.tensor(
            OmicsPreprocessor.sensitivity_label(rec["log_ic50"]),
            dtype=torch.long,
        )
        return omics, graph, log_ic50, label


def deepdtf_collate(batch):
    """
    Custom collate function:
      • omics tensors -> stacked to (B, omics_dim)
      • drug graphs   -> PyG Batch
      • IC50 targets  -> stacked to (B,)
      • labels        -> stacked to (B,)
    """
    omics_list, graph_list, ic50_list, label_list = zip(*batch)
    omics_batch = torch.stack(omics_list)      # (B, D)
    drug_batch  = Batch.from_data_list(list(graph_list))
    ic50_batch  = torch.stack(ic50_list)       # (B,)
    label_batch = torch.stack(label_list)      # (B,)
    return omics_batch, drug_batch, ic50_batch, label_batch


def build_dataloader(
    records: list[dict],
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
    cache_graphs: bool = True,
) -> DataLoader:
    """Convenience factory that returns a ready-to-use DataLoader."""
    ds = DrugCellDataset(records, cache_graphs=cache_graphs)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=deepdtf_collate,
        pin_memory=torch.cuda.is_available(),
    )