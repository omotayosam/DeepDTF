"""
DeepDTF: Dual-branch Drug-Target interaction Framework
=======================================================
Architecture based on the paper:
  - Cell-line Branch: CNN-Attention + Transformer (omics tokenization)
  - Drug Branch:      GNN + Transformer (molecular graph encoding)
  - Fusion Module:    Fusion-Transformer + dual prediction heads

Inputs:
  - Multi-omics cell line features: GE, MUT, CNV, PROT, ΔPROT, METH
  - Drug molecular graph: atoms (9-dim) + bonds (3-dim) from SMILES -> PyG

Outputs:
  - y_hat:  log(IC50) regression
  - p_hat:  sensitivity probability (Sensitive / Insensitive)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops



# CELL-LINE BRANCH  (CNN-Attn + Transformer)
# The cell-line branch integrates heterogeneous omics with a CNN–Transformer to capture local
# and long-range dependencies
class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation style channel attention.
    Reweights feature channels to improve robustness under
    high dimensionality and limited samples.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, C, L)
        w = self.pool(x).squeeze(-1)       # (B, C)
        w = self.fc(w).unsqueeze(-1)        # (B, C, 1)
        return x * w


class CNNAttnEncoder(nn.Module):
    """
    Multi-scale CNN + channel attention that converts the stacked
    omics feature vector x_c into a compact token sequence.

        H_c^(0) = f_{CNN-Attn}(x_c),    H_c^(0) ∈ R^{n_c x d}

    The multi-scale convolutions (kernels 3, 5, 7) capture local
    patterns at different receptive-field sizes; channel attention
    then reweights them before adaptive pooling to n_tokens.
    """
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_tokens: int,
        kernel_sizes: tuple = (3, 5, 7),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        branch_channels = d_model // len(kernel_sizes)
        actual_channels = branch_channels * len(kernel_sizes)  # may differ from d_model

        # Multi-scale 1-D convolutions
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, branch_channels, k, padding=k // 2),
                nn.BatchNorm1d(branch_channels),
                nn.GELU(),
            )
            for k in kernel_sizes
        ])

        self.channel_attn = ChannelAttention(actual_channels)
        # Project from actual_channels -> d_model if they differ
        self.proj = (
            nn.Linear(actual_channels, d_model)
            if actual_channels != d_model else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, input_dim)
        x = x.unsqueeze(1)                                   # (B, 1, D)
        feats = torch.cat([c(x) for c in self.convs], dim=1) # (B, d, D)
        feats = self.channel_attn(feats)                      # (B, actual_c, D)
        feats = F.adaptive_avg_pool1d(feats, self.n_tokens)   # (B, actual_c, n_c)
        feats = feats.transpose(1, 2)                         # (B, n_c, actual_c)
        feats = self.proj(feats)                              # (B, n_c, d_model)
        return self.out_norm(self.dropout(feats))


class OmicsTransformerEncoder(nn.Module):
    """
    Transformer encoder over omics tokens to capture long-range
    dependencies among features.

        H_c = Trans_{omics}(H_c^(0))
    """
    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,        # Pre-LN for stability
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, n_c, d)
        return self.norm(self.encoder(x))


# -----------------------------------------
# DRUG BRANCH  (GNN + Transformer)
# -----------------------------------------

class EdgeMPNNLayer(MessagePassing):
    """
    One message-passing layer with edge features:

        m_u^(l) = Σ_{v∈N(u)} φ^(l)( h_u^(l), h_v^(l), e_{uv} )
        h_u^(l+1) = ψ^(l)( h_u^(l), m_u^(l) )

    φ and ψ are MLPs; residual connection is applied.
    """
    def __init__(self, node_dim: int, edge_dim: int, out_dim: int):
        super().__init__(aggr="sum")

        # φ  (message function)
        self.phi = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        # ψ  (update function)
        self.psi = nn.Sequential(
            nn.Linear(node_dim + out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.res_proj = (
            nn.Linear(node_dim, out_dim)
            if node_dim != out_dim else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        # x          : (N, node_dim)
        # edge_index  : (2, E)
        # edge_attr  : (E, edge_dim)
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr)  # (N, out_dim)
        h = self.psi(torch.cat([x, agg], dim=-1))                   # (N, out_dim)
        return h + self.res_proj(x)

    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        # x_i, x_j : (E, node_dim);  edge_attr : (E, edge_dim)
        return self.phi(torch.cat([x_i, x_j, edge_attr], dim=-1))


class DrugGNNEncoder(nn.Module):
    """
    L-layer message-passing GNN that processes molecular graphs.
    Atoms: 9-dim OGB node features.  Bonds: 3-dim edge features.

        H_d^(0) = [ h_u^(L) ]_{u ∈ V_d} ∈ R^{n_d x d}
    """
    def __init__(
        self,
        node_in_dim: int = 9,
        edge_in_dim: int = 3,
        d_model: int = 256,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.node_embed = nn.Linear(node_in_dim, d_model)
        self.edge_embed = nn.Linear(edge_in_dim, d_model)
        self.gnn_layers = nn.ModuleList([
            EdgeMPNNLayer(d_model, d_model, d_model)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_embed(x.float())          # (N, d)
        e = self.edge_embed(edge_attr.float())  # (E, d)
        for layer in self.gnn_layers:
            h = self.dropout(layer(h, edge_index, e))
        return self.norm(h)                     # (N, d)


class DrugTransformerEncoder(nn.Module):
    """
    Transformer encoder over GNN node embeddings to capture
    long-range substructure interactions.

        H_d = Trans_{drug}( H_d^(0) )

    Variable-size graphs are zero-padded to the maximum size in
    the batch; a key-padding mask prevents attention to pad tokens.
    """
    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        node_embs: torch.Tensor,    # (total_nodes, d)
        batch_ids: torch.Tensor,    # (total_nodes,)
    ):
        """
        Returns:
            H_d   : (B, max_n, d)  padded node embeddings
            mask  : (B, max_n)     True where padding (ignored in attention)
        """
        B = int(batch_ids.max().item()) + 1
        device = node_embs.device
        counts = torch.bincount(batch_ids, minlength=B)
        max_n = int(counts.max().item())

        H_d  = torch.zeros(B, max_n, node_embs.size(-1), device=device)
        mask = torch.ones(B, max_n, dtype=torch.bool, device=device)

        for i in range(B):
            sel = node_embs[batch_ids == i]
            n = sel.size(0)
            H_d[i, :n]  = sel
            mask[i, :n] = False

        H_d = self.encoder(H_d, src_key_padding_mask=mask)
        return self.norm(H_d), mask


# -----------------------------------------
# FEATURE FUSION JOINT PREDICTION MODULE
# -----------------------------------------

class FusionTransformer(nn.Module):
    """
    Cross-modal Transformer over the joint omics + drug token sequence.

        H_joint = Trans_{fusion}( [H_c ; H_d] )
        z        = Pool( H_joint ) ∈ R^d

    Self-attention across the combined sequence allows drug substructures
    to be aligned with context-dependent cellular states, mitigating
    semantic misalignment between modalities.
    """
    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        H_c: torch.Tensor,              # (B, n_c, d)
        H_d: torch.Tensor,              # (B, n_d, d)
        drug_mask: torch.Tensor = None, # (B, n_d) True = pad
    ) -> torch.Tensor:
        H_joint = torch.cat([H_c, H_d], dim=1)  # (B, n_c+n_d, d)

        if drug_mask is not None:
            omics_mask = torch.zeros(
                H_c.size(0), H_c.size(1), dtype=torch.bool, device=H_c.device
            )
            key_mask = torch.cat([omics_mask, drug_mask], dim=1)
        else:
            key_mask = None

        H_joint = self.encoder(H_joint, src_key_padding_mask=key_mask)
        H_joint = self.norm(H_joint)

        # Mean pooling over valid (non-padding) tokens
        if key_mask is not None:
            valid = (~key_mask).unsqueeze(-1).float()           # (B, L, 1)
            z = (H_joint * valid).sum(1) / valid.sum(1).clamp(min=1e-9)
        else:
            z = H_joint.mean(dim=1)

        return z  # (B, d)


class RegressionHead(nn.Module):
    """
    Predicts log(IC50) from the fused pair embedding z.
    (CNN1-2 + FC1 in Fig. 2)
    """
    def __init__(self, d_model: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)  # (B,)


class ClassificationHead(nn.Module):
    """
    Predicts sensitivity probability from z.
    (CNN2-2 + FC2 in Fig. 2)
    P_i = Sensitive,  Q_i = Insensitive
    """
    def __init__(self, d_model: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(z).squeeze(-1))  # (B,) ∈ [0,1]


# -----------------------------------------
# LOSS FUNCTIONS
# -----------------------------------------

class FocalLoss(nn.Module):
    """
    Binary focal loss to handle class imbalance:

        L_FL = -(1/N) Σ [ (1-p̂_i)^γ · t_i · log(p̂_i)
                         + p̂_i^γ · (1-t_i) · log(1-p̂_i) ]
    """
    def __init__(self, gamma: float = 2.0, eps: float = 1e-7):
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def forward(
        self, p_hat: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        # p_hat : (B,) predicted probabilities
        # t     : (B,) binary ground-truth labels
        p = p_hat.clamp(self.eps, 1.0 - self.eps)
        loss = -(
            (1.0 - p) ** self.gamma * t * torch.log(p) +
            p ** self.gamma * (1.0 - t) * torch.log(1.0 - p)
        )
        return loss.mean()


class DeepDTFLoss(nn.Module):
    """
    Multi-task loss with ℓ₂ regularisation:

        L = α · L_reg  +  β · L_FL  +  λ · ||Θ||²

    L_reg  : MSE on log(IC50) predictions
    L_FL   : focal loss on sensitivity classification
    λ||Θ||²: applied externally via weight_decay in the optimiser
    """
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.mse   = nn.MSELoss()
        self.focal = FocalLoss(gamma=gamma)

    def forward(
        self,
        y_hat: torch.Tensor,   # (B,) IC50 predictions
        y:     torch.Tensor,   # (B,) IC50 ground truth
        p_hat: torch.Tensor,   # (B,) sensitivity probability
        t:     torch.Tensor,   # (B,) sensitivity label {0,1}
    ):
        l_reg = self.mse(y_hat, y)
        l_fl  = self.focal(p_hat, t.float())
        total = self.alpha * l_reg + self.beta * l_fl
        return total, l_reg, l_fl


# -----------------------------------------
# FULL DeepDTF MODEL
# -----------------------------------------

class DeepDTF(nn.Module):
    """
    Full DeepDTF pipeline.

    Cell-line features (multi-omics vector):
        GE  : 17,777  (RMA-normalized gene expression)
        MUT : 28,669  (binary mutation)
        CNV :    735  (ternary copy-number variation)
        PROT:  8,453  (proteomics abundance)
        ΔPROT:  8,453 (difference vs. healthy baseline — ASW integrated)
        METH:  56,146 (DNA methylation clusters, flattened to cluster mean)

    Drug input: PyTorch Geometric Batch of molecular graphs
        node features: 9-dim OGB categorical
        edge features: 3-dim OGB categorical

    Parameters
    ----------
    omics_dim             : int    total stacked omics feature dimension
    n_omics_tokens        : int    number of tokens after CNN tokenisation
    node_in_dim           : int    GNN input node feature dim (9)
    edge_in_dim           : int    GNN input edge feature dim (3)
    d_model               : int    shared embedding dimension
    nhead                 : int    number of attention heads
    gnn_layers            : int    number of GNN message-passing layers
    omics_tf_layers       : int    Transformer layers for omics branch
    drug_tf_layers        : int    Transformer layers for drug branch
    fusion_tf_layers      : int    Transformer layers for fusion module
    dropout               : float  dropout probability
    """

    # Default omics_dim = GE + MUT + CNV + PROT  (ΔPROT via ASW -> same dim as PROT)
    # METH is optionally included; set omics_dim accordingly.
    _DEFAULT_OMICS_DIM = 17_777 + 28_669 + 735 + 8_453  # = 55,634

    def __init__(
        self,
        omics_dim:       int   = _DEFAULT_OMICS_DIM,
        n_omics_tokens:  int   = 64,
        node_in_dim:     int   = 9,
        edge_in_dim:     int   = 3,
        d_model:         int   = 256,
        nhead:           int   = 8,
        gnn_layers:      int   = 4,
        omics_tf_layers: int   = 4,
        drug_tf_layers:  int   = 2,
        fusion_tf_layers:int   = 4,
        dropout:         float = 0.1,
    ):
        super().__init__()

        assert d_model % nhead == 0, "d_model must be divisible by nhead"

        # -- Cell-line branch --------------------------------
        self.cnn_attn       = CNNAttnEncoder(omics_dim, d_model, n_omics_tokens,
                                             dropout=dropout)
        self.omics_tf       = OmicsTransformerEncoder(d_model, nhead,
                                                      omics_tf_layers, dropout)

        # -- Drug branch -------------------------------------
        self.drug_gnn       = DrugGNNEncoder(node_in_dim, edge_in_dim,
                                             d_model, gnn_layers, dropout)
        self.drug_tf        = DrugTransformerEncoder(d_model, nhead,
                                                     drug_tf_layers, dropout)

        # -- Fusion module --------------------------------
        self.fusion         = FusionTransformer(d_model, nhead,
                                                fusion_tf_layers, dropout)

        # ── Prediction heads ──────────────────────────────────
        self.reg_head       = RegressionHead(d_model)
        self.cls_head       = ClassificationHead(d_model)

        self._init_weights()

    # ----------------------------------------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # ----------------------------------------------------------
    def encode_omics(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, omics_dim)
        Returns H_c : (B, n_omics_tokens, d_model)
        """
        H_c0 = self.cnn_attn(x)     # CNN tokenisation  -> (B, n_c, d)
        H_c  = self.omics_tf(H_c0)  # Transformer enc.  -> (B, n_c, d)
        return H_c

    def encode_drug(self, drug_batch):
        """
        drug_batch : PyTorch Geometric Batch
        Returns:
            H_d       : (B, max_nodes, d_model)
            drug_mask : (B, max_nodes) True where padding
        """
        node_emb = self.drug_gnn(
            drug_batch.x,
            drug_batch.edge_index,
            drug_batch.edge_attr,
        )
        H_d, mask = self.drug_tf(node_emb, drug_batch.batch)
        return H_d, mask

    # ----------------------------------------------------------
    def forward(self, x_omics: torch.Tensor, drug_batch):
        """
        Parameters
        ----------
        x_omics    : (B, omics_dim)  stacked multi-omics vector
        drug_batch : PyG Batch       batched molecular graphs

        Returns
        -------
        y_hat : (B,)  predicted log(IC50)
        p_hat : (B,)  predicted sensitivity probability ∈ [0,1]
        """
        H_c          = self.encode_omics(x_omics)        # (B, n_c, d)
        H_d, d_mask  = self.encode_drug(drug_batch)      # (B, n_d, d)

        z    = self.fusion(H_c, H_d, d_mask)             # (B, d)

        y_hat = self.reg_head(z)   # log(IC50) prediction
        p_hat = self.cls_head(z)   # sensitivity probability

        return y_hat, p_hat

    # ----------------------------------------------------------
    def predict(self, x_omics: torch.Tensor, drug_batch, threshold: float = 0.5):
        """
        Convenience wrapper: returns IC50, probability AND binary label.
        Label_{d,c} = 1 (Sensitive) if log(IC50) < -2.0,  else 0 (Resistant)
        """
        self.eval()
        with torch.no_grad():
            y_hat, p_hat = self.forward(x_omics, drug_batch)
            label = (p_hat >= threshold).long()
        return y_hat, p_hat, label

    # ----------------------------------------------------------
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)