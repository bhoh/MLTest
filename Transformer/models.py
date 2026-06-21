import numpy as np
import torch
import torch.nn as nn

class TwoTieredTransformer(nn.Module):
    """
    Two-Tiered Transformer architecture with event-level permutation aggregation.
    
    Physics Context:
    The model classifies signal (AToBB: H+ -> W+ A -> W+ b b_bar) from background (TTLJ: ttbar semileptonic).
    An event consists of a set of reconstructed objects (Lepton, MET, and AK4 Jets) and multiple combinatoric
    hypotheses (permutations) for reconstructable particles.
    
    Tiers of Self-Attention:
    1. Tier 1 (Object Level): Learns contextualized representation of all objects in the event
       (Lepton, MET, and all Jets) via global self-attention.
       Now includes a learnable CLS token.
    2. Tier 2 (Permutation Level): Focuses on individual hypotheses. For each permutation, it takes the
       representations of 8 objects corresponding to specific roles, prepends a learnable CLS token,
       and uses self-attention to contextualize the hypothesis.
    3. Concatenation & Scoring: Concatenates the CLS token outputs from Tier 1 and Tier 2,
       and passes them to the final scorer.
    """
    def __init__(self, d_model=64, nhead=4, num_layers_t1=2, num_layers_t2=2, num_layers_t3=2, dropout=0.1, patch_size=24, obj_means=None, obj_stds=None, mass_means=None, mass_stds=None):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        
        # Standard normalization parameters registered as buffers for ONNX friendliness
        if obj_means is not None and obj_stds is not None:
            self.register_buffer("obj_mean", torch.tensor(obj_means, dtype=torch.float32))
            self.register_buffer("obj_std", torch.tensor(obj_stds, dtype=torch.float32))
        else:
            self.register_buffer("obj_mean", torch.zeros(6, dtype=torch.float32))
            self.register_buffer("obj_std", torch.ones(6, dtype=torch.float32))
            
        if mass_means is not None and mass_stds is not None:
            self.register_buffer("mass_mean", torch.tensor(mass_means, dtype=torch.float32))
            self.register_buffer("mass_std", torch.tensor(mass_stds, dtype=torch.float32))
        else:
            self.register_buffer("mass_mean", torch.zeros(2, dtype=torch.float32))
            self.register_buffer("mass_std", torch.ones(2, dtype=torch.float32))
        
        # Embeddings for object features
        # Input features: [pt, eta, cos_phi, sin_phi, mass, btagged] -> total 6 features
        self.feature_embed = nn.Linear(6, d_model)
        
        # Distinguishes different object types: Lepton = 0, MET = 1, Jet = 2
        self.type_embed = nn.Embedding(3, d_model)
        
        # Project 2-dim mass labels to d_model space
        self.label_proj = nn.Linear(2, d_model)
        self.mass_token_embed = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.mass_token_embed, std=0.02)
        
        # Tier 1: Global transformer to model cross-talk and relationships among all event-level objects
        self.cls_token_t1 = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_token_t1, std=0.02)
        
        t1_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, 
            dropout=dropout, batch_first=True
        )
        self.tier1_transformer = nn.TransformerEncoder(t1_encoder_layer, num_layers=num_layers_t1)
        
        # Tier 2: Learns roles within each combinatoric permutation (8 roles total: A_bb x2, W_sig x2, b_sig, W x2, b)
        self.role_embed = nn.Embedding(8, d_model)
        self.cls_token_t2 = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_token_t2, std=0.02)
        
        t2_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, 
            dropout=dropout, batch_first=True
        )
        self.tier2_transformer = nn.TransformerEncoder(t2_encoder_layer, num_layers=num_layers_t2)
        
        # Patch embedding: compresses every patch_size permutations (rows) into 1 row
        self.patch_embed = nn.Linear(patch_size * d_model, d_model)
        
        # MLP Scorer: Evaluates the concatenated CLS tokens from Tier 1 and Tier 2
        self.scorer = nn.Sequential(
            nn.Linear(2 * d_model, int(d_model/2)),
            nn.GELU(),
            nn.LayerNorm(int(d_model/2)),
            nn.Linear(int(d_model/2), 1)
        )
        
    def forward(self, obj_features, obj_types, obj_mask, perm_indices, perm_mask, mass_labels):
        # Input Shapes:
        #   obj_features: (B, max_L, 6)
        #   obj_types: (B, max_L)
        #   obj_mask: (B, max_L) - padding mask for objects (True = padding)
        #   perm_indices: (B, max_N_perms, 8) - indices of the 8 particles for each permutation candidate
        #   perm_mask: (B, max_N_perms) - padding mask for permutations (True = padding)
        #   mass_labels: (B, 2)
        
        # Clip mass variable M (index 4) above 240
        feat0_3 = obj_features[:, :, :4]
        feat4 = torch.clamp(obj_features[:, :, 4:5], max=240.0)
        feat5 = obj_features[:, :, 5:]
        obj_features = torch.cat([feat0_3, feat4, feat5], dim=-1)
        
        # Normalize obj_features in an ONNX-friendly way (standard normalization)
        obj_features = (obj_features - self.obj_mean) / (self.obj_std + 1e-8)
        
        # Normalize mass labels
        mass_labels = (mass_labels - self.mass_mean) / (self.mass_std + 1e-8)
        mass_token = self.label_proj(mass_labels).unsqueeze(1) + self.mass_token_embed # (B, 1, d_model)
        
        B, max_L, _ = obj_features.shape
        _, max_N_perms, _ = perm_indices.shape
        
        # Step 1: Embed objects and sum feature + type embeddings
        x_feat = self.feature_embed(obj_features) # (B, max_L, d_model)
        x_type = self.type_embed(obj_types)       # (B, max_L, d_model)
        x = x_feat + x_type                       # (B, max_L, d_model)
        
        # Step 2: Prepend CLS token and mass token, then pass through Tier 1 transformer
        cls_tokens_t1 = self.cls_token_t1.expand(B, -1, -1) # (B, 1, d_model)
        x_with_cls = torch.cat((cls_tokens_t1, mass_token, x), dim=1) # (B, 2 + max_L, d_model)
        
        # Adjust obj_mask for CLS token and mass token (both always False, i.e., not padded)
        cls_mask_t1 = torch.zeros_like(obj_mask[:, :1]) # (B, 1)
        mass_mask_t1 = torch.zeros_like(obj_mask[:, :1]) # (B, 1)
        obj_mask_with_cls = torch.cat((cls_mask_t1, mass_mask_t1, obj_mask), dim=1) # (B, 2 + max_L)
        
        H_with_cls = self.tier1_transformer(x_with_cls, src_key_padding_mask=obj_mask_with_cls) # (B, 2 + max_L, d_model)
        
        # Extract Tier 1 CLS token output and remaining object representations (skipping CLS and mass token)
        cls_t1_out = H_with_cls[:, 0, :] # (B, d_model)
        H = H_with_cls[:, 2:, :] # (B, max_L, d_model)
        
        # Step 3: Select object representations for all jet permutation hypotheses
        offsets = torch.arange(B, device=perm_indices.device).view(B, 1, 1) * max_L
        flat_indices = (perm_indices + offsets).view(-1)
        
        H_flat = H.reshape(B * max_L, self.d_model)
        perm_reps_flat = torch.index_select(H_flat, 0, flat_indices)
        perm_reps = perm_reps_flat.view(B, max_N_perms, 8, self.d_model)
        
        perm_reps_flat = perm_reps.view(B * max_N_perms, 8, self.d_model)
        
        # Step 4: Add role embeddings to designate specific physical roles to the permutation constituents
        roles = torch.arange(8, device=H.device).view(1, 8).expand(B * max_N_perms, -1)
        r_embed = self.role_embed(roles) # (B * max_N_perms, 8, d_model)
        perm_reps_flat = perm_reps_flat + r_embed
        
        # Prepend Tier 2 CLS token to each permutation sequence of length 8
        cls_tokens_t2 = self.cls_token_t2.expand(B * max_N_perms, -1, -1) # (B * max_N_perms, 1, d_model)
        perm_reps_with_cls = torch.cat((cls_tokens_t2, perm_reps_flat), dim=1) # (B * max_N_perms, 9, d_model)
        
        # Step 5: Tier 2 self-attention within each permutation hypothesis
        if self.training:
            from torch.utils.checkpoint import checkpoint
            Z_flat = checkpoint(self.tier2_transformer, perm_reps_with_cls, use_reentrant=False)
        else:
            Z_flat = self.tier2_transformer(perm_reps_with_cls) # (B * max_N_perms, 9, d_model)
        
        # Extract Tier 2 CLS token output for each permutation
        cls_t2_perms = Z_flat[:, 0, :].view(B, max_N_perms, self.d_model) # (B, max_N_perms, d_model)
        
        # Step 6: Patch Embedding logic to compress the permutation sequence of CLS tokens
        # Pad cls_t2_perms and perm_mask to a multiple of patch_size for patch grouping
        pad_len = (self.patch_size - (max_N_perms % self.patch_size)) % self.patch_size
        
        # ONNX-friendly padding using functional pad without conditional branching
        cls_t2_perms_padded = torch.nn.functional.pad(cls_t2_perms, (0, 0, 0, pad_len, 0, 0), value=0.0) # (B, max_N_perms + pad_len, d_model)
        perm_mask_padded = torch.nn.functional.pad(perm_mask, (0, pad_len), value=True)          # (B, max_N_perms + pad_len)
        
        N_perms_padded = max_N_perms + pad_len
        
        # Reshape to (B, N_perms_padded // patch_size, patch_size * d_model) and project to d_model via patch_embed
        cls_t2_flat_patches = cls_t2_perms_padded.view(B, N_perms_padded // self.patch_size, self.patch_size * self.d_model)
        cls_t2_patched = self.patch_embed(cls_t2_flat_patches) # (B, N_perms_padded // patch_size, d_model)
        
        # Compute patch padding mask: a patch is padding (True) if ALL patch_size constituent permutations are padding
        patch_mask = perm_mask_padded.view(B, N_perms_padded // self.patch_size, self.patch_size).all(dim=2) # (B, N_perms_padded // patch_size)
        
        # Step 7: Masked mean pool Tier 2 patch representations
        valid_patch_mask = (~patch_mask).float().unsqueeze(-1) # (B, N_perms_padded // patch_size, 1)
        cls_t2_out = (cls_t2_patched * valid_patch_mask).sum(dim=1) / (valid_patch_mask.sum(dim=1) + 1e-8) # (B, d_model)
        
        # Step 8: Concatenate Tier 1 and Tier 2 CLS token representations and score
        cls_event = torch.cat((cls_t1_out, cls_t2_out), dim=-1) # (B, 2 * d_model)
        event_scores = self.scorer(cls_event).squeeze(-1) # (B,)
        
        return event_scores


class FullyConnected(nn.Module):
    """
    Fully-connected neural network (DNN) using only event-level tabular variables.
    """
    def __init__(self, layers=[256, 128, 64], tab_means=None, tab_stds=None, use_bn=True, dropout_rate=0.5):
        super().__init__()
        if tab_means is not None and tab_stds is not None:
            self.register_buffer("tab_mean", torch.tensor(tab_means, dtype=torch.float32))
            self.register_buffer("tab_std", torch.tensor(tab_stds, dtype=torch.float32))
        else:
            self.register_buffer("tab_mean", torch.zeros(39, dtype=torch.float32))
            self.register_buffer("tab_std", torch.ones(39, dtype=torch.float32))
            
        net_layers = []
        input_dim = 39
        for hidden_dim in layers:
            net_layers.append(nn.Linear(input_dim, hidden_dim))
            if use_bn:
                net_layers.append(nn.BatchNorm1d(hidden_dim))
            net_layers.append(nn.GELU())
            if dropout_rate > 0.0:
                net_layers.append(nn.Dropout(dropout_rate))
            input_dim = hidden_dim
        net_layers.append(nn.Linear(input_dim, 1))
        
        self.net = nn.Sequential(*net_layers)
        
    def forward(self, tab_features):
        x = (tab_features - self.tab_mean) / (self.tab_std + 1e-8)
        event_scores = self.net(x).squeeze(-1)
        return event_scores


class FullyConnected_Transformer(nn.Module):
    """
    Hybrid model combining Tier 1 object self-attention and an independent parallel tabular MLP.
    """
    def __init__(self, d_model=32, nhead=4, num_layers=4, dropout=0.1,
                 fc_layers=[128, 64, 32], fc_use_bn=True, fc_dropout_rate=0.5,
                 obj_means=None, obj_stds=None, tab_means=None, tab_stds=None, mass_means=None, mass_stds=None):
        super().__init__()
        self.d_model = d_model
        
        if obj_means is not None and obj_stds is not None:
            self.register_buffer("obj_mean", torch.tensor(obj_means, dtype=torch.float32))
            self.register_buffer("obj_std", torch.tensor(obj_stds, dtype=torch.float32))
        else:
            self.register_buffer("obj_mean", torch.zeros(6, dtype=torch.float32))
            self.register_buffer("obj_std", torch.ones(6, dtype=torch.float32))
            
        if tab_means is not None and tab_stds is not None:
            self.register_buffer("tab_mean", torch.tensor(tab_means, dtype=torch.float32))
            self.register_buffer("tab_std", torch.tensor(tab_stds, dtype=torch.float32))
        else:
            self.register_buffer("tab_mean", torch.zeros(39, dtype=torch.float32))
            self.register_buffer("tab_std", torch.ones(39, dtype=torch.float32))
            
        if mass_means is not None and mass_stds is not None:
            self.register_buffer("mass_mean", torch.tensor(mass_means, dtype=torch.float32))
            self.register_buffer("mass_std", torch.tensor(mass_stds, dtype=torch.float32))
        else:
            self.register_buffer("mass_mean", torch.zeros(2, dtype=torch.float32))
            self.register_buffer("mass_std", torch.ones(2, dtype=torch.float32))
            
        # Build the parallel tabular MLP internally so that it is independent of the FullyConnected class
        net_layers = []
        input_dim = 39
        for hidden_dim in fc_layers:
            net_layers.append(nn.Linear(input_dim, hidden_dim))
            if fc_use_bn:
                net_layers.append(nn.BatchNorm1d(hidden_dim))
            net_layers.append(nn.GELU())
            if fc_dropout_rate > 0.0:
                net_layers.append(nn.Dropout(fc_dropout_rate))
            input_dim = hidden_dim
        
        self.fc_branch = nn.Sequential(*net_layers)
        
        self.feature_embed = nn.Linear(6, d_model)
        self.type_embed = nn.Embedding(3, d_model)
        
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        
        # Project 2-dim mass labels to d_model space
        self.label_proj = nn.Linear(2, d_model)
        self.mass_token_embed = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.mass_token_embed, std=0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Scorer combines the transformer cls_token output (d_model) and parallel MLP representation (fc_layers[-1])
        fc_out_dim = fc_layers[-1]
        self.scorer = nn.Sequential(
            nn.Linear(d_model + fc_out_dim, int((d_model + fc_out_dim)/2)),
            nn.GELU(),
            nn.LayerNorm(int((d_model + fc_out_dim)/2)),
            nn.Linear(int((d_model + fc_out_dim)/2), 1)
        )
        
    def forward(self, obj_features, obj_types, obj_mask, tab_features, mass_labels):
        # Clip mass variable M (index 4) above 240
        feat0_3 = obj_features[:, :, :4]
        feat4 = torch.clamp(obj_features[:, :, 4:5], max=240.0)
        feat5 = obj_features[:, :, 5:]
        obj_features = torch.cat([feat0_3, feat4, feat5], dim=-1)
        obj_features = (obj_features - self.obj_mean) / (self.obj_std + 1e-8)
        
        # Normalize tab_features
        tab_features = (tab_features - self.tab_mean) / (self.tab_std + 1e-8)
        
        # Get tabular representation from the parallel MLP branch
        fc_out = self.fc_branch(tab_features) # shape: (B, fc_out_dim)
        
        # Normalize mass labels
        mass_labels = (mass_labels - self.mass_mean) / (self.mass_std + 1e-8)
        mass_token = self.label_proj(mass_labels).unsqueeze(1) + self.mass_token_embed # (B, 1, d_model)
        
        B, max_L, _ = obj_features.shape
        
        # Embed objects
        x_feat = self.feature_embed(obj_features) # (B, max_L, d_model)
        x_type = self.type_embed(obj_types)       # (B, max_L, d_model)
        x = x_feat + x_type                       # (B, max_L, d_model)
        
        # Prepend CLS token and mass token, then pass through Tier 1 transformer
        cls_tokens = self.cls_token.expand(B, -1, -1) # (B, 1, d_model)
        x_with_cls = torch.cat((cls_tokens, mass_token, x), dim=1) # (B, 2 + max_L, d_model)
        
        cls_mask = torch.zeros_like(obj_mask[:, :1]) # (B, 1)
        mass_mask = torch.zeros_like(obj_mask[:, :1]) # (B, 1)
        obj_mask_with_cls = torch.cat((cls_mask, mass_mask, obj_mask), dim=1) # (B, 2 + max_L)
        
        H_with_cls = self.transformer(x_with_cls, src_key_padding_mask=obj_mask_with_cls)
        cls_out = H_with_cls[:, 0, :] # (B, d_model)
        
        # Concatenate and score
        combined = torch.cat((cls_out, fc_out), dim=-1) # (B, d_model + fc_out_dim)
        event_scores = self.scorer(combined).squeeze(-1) # (B,)
        
        return event_scores



class SingleTieredTransformer_perm(nn.Module):
    """
    Single-Tiered Transformer architecture using only permutation variables.
    
    Physics Context:
    Unlike TwoTieredTransformer, this model bypasses the Tier 1 object self-attention
    and Tier 2 individual permutation self-attention. Instead, it directly embeds the
    precomputed permutation-level physical variables (9 inputs, representing masses and deltaRs
    for the top/A/W decay hypothesis: awb_mass, aw_mass, a_mass, w_mass0, wb_mass, w_mass1,
    a_dr, aw_dr, awb_dr).
    
    Processing Steps:
    1. Linear Projection: Projects the 9-dimensional permutation features to d_model.
    2. Patch Embedding: Groups every 6 permutations into a single projected patch token to reduce sequence length.
    3. Event Aggregator: Passes patches + CLS token through a single transformer stage.
    4. Scorer: Evaluates the CLS token representation to classify the event as signal vs background.
    """
    def __init__(self, d_model=64, nhead=4, num_layers=4, dropout=0.1, patch_size=24, perm_means=None, perm_stds=None, mass_means=None, mass_stds=None):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        
        # Standard normalization parameters registered as buffers for ONNX friendliness
        if perm_means is not None and perm_stds is not None:
            self.register_buffer("perm_mean", torch.tensor(perm_means, dtype=torch.float32))
            self.register_buffer("perm_std", torch.tensor(perm_stds, dtype=torch.float32))
        else:
            self.register_buffer("perm_mean", torch.zeros(9, dtype=torch.float32))
            self.register_buffer("perm_std", torch.ones(9, dtype=torch.float32))
            
        if mass_means is not None and mass_stds is not None:
            self.register_buffer("mass_mean", torch.tensor(mass_means, dtype=torch.float32))
            self.register_buffer("mass_std", torch.tensor(mass_stds, dtype=torch.float32))
        else:
            self.register_buffer("mass_mean", torch.zeros(2, dtype=torch.float32))
            self.register_buffer("mass_std", torch.ones(2, dtype=torch.float32))
            
        # Linear embedding projection for permutation features (9 input features)
        self.feature_embed = nn.Linear(9, d_model)
        
        # Patch embedding: compresses every patch_size permutations (rows) into 1 row
        self.patch_embed = nn.Linear(patch_size * d_model, d_model)
        
        # Event-level aggregation transformer using a CLS token
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        
        # Project 2-dim mass labels to d_model space
        self.label_proj = nn.Linear(2, d_model)
        self.mass_token_embed = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.mass_token_embed, std=0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, 
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # MLP Scorer: Evaluates the aggregated CLS token representation
        self.scorer = nn.Sequential(
            nn.Linear(d_model, int(d_model/2)),
            nn.ReLU(),
            nn.LayerNorm(int(d_model/2)),
            nn.Linear(int(d_model/2), 1)
        )
        
    def forward(self, perm_features, perm_mask, mass_labels):
        # Clip mass variables (first 6 variables: AWB_MASS, AW_MASS, A_MASS, W_MASS0, WB_MASS, W_MASS1) above 240
        mass_features = torch.clamp(perm_features[:, :, :6], max=240.0)
        dr_features = perm_features[:, :, 6:]
        perm_features = torch.cat([mass_features, dr_features], dim=-1)
        
        # Normalize perm_features in an ONNX-friendly way (standard normalization)
        perm_features = (perm_features - self.perm_mean) / (self.perm_std + 1e-8)
        
        # Normalize mass labels
        mass_labels = (mass_labels - self.mass_mean) / (self.mass_std + 1e-8)
        mass_token = self.label_proj(mass_labels).unsqueeze(1) + self.mass_token_embed # (B, 1, d_model)
        
        # perm_features: (B, max_N_perms, 9)
        # perm_mask: (B, max_N_perms) - padding mask (True = padded/invalid)
        B, max_N_perms, _ = perm_features.shape
        
        # Step 1: Project 9 permutation features to d_model dimensions
        x = self.feature_embed(perm_features) # (B, max_N_perms, d_model)
        
        # Step 2: Patch Embedding logic to compress the permutation sequence
        # Pad sequence to a multiple of patch_size for patch grouping
        pad_len = (self.patch_size - (max_N_perms % self.patch_size)) % self.patch_size
        
        # ONNX-friendly padding using functional pad
        x_padded = torch.nn.functional.pad(x, (0, 0, 0, pad_len, 0, 0), value=0.0) # (B, max_N_perms + pad_len, d_model)
        perm_mask_padded = torch.nn.functional.pad(perm_mask, (0, pad_len), value=True)          # (B, max_N_perms + pad_len)
        
        N_perms_padded = max_N_perms + pad_len
        
        # Reshape to (B, N_perms_padded // patch_size, patch_size * d_model) and project to d_model via patch_embed
        x_flat_patches = x_padded.view(B, N_perms_padded // self.patch_size, self.patch_size * self.d_model)
        x_patched = self.patch_embed(x_flat_patches) # (B, N_perms_padded // patch_size, d_model)
        
        # Compute patch padding mask
        patch_mask = perm_mask_padded.view(B, N_perms_padded // self.patch_size, self.patch_size).all(dim=2) # (B, N_perms_padded // patch_size)
        
        # Step 3: Aggregation of all patches using the learnable CLS token and mass token
        cls_tokens = self.cls_token.expand(B, -1, -1) # (B, 1, d_model)
        agg_input = torch.cat((cls_tokens, mass_token, x_patched), dim=1) # (B, 2 + N_perms_padded // patch_size, d_model)
        
        # Prepend False to patch_mask for the CLS token and mass token positions so they are never masked out
        cls_mask = torch.zeros_like(patch_mask[:, :1]) # (B, 1) filled with False
        mass_mask = torch.zeros_like(patch_mask[:, :1]) # (B, 1) filled with False
        agg_mask = torch.cat((cls_mask, mass_mask, patch_mask), dim=1) # (B, 2 + N_perms_padded // patch_size)
        
        # Step 4: Pass patches + CLS token + mass token through transformer
        agg_out = self.transformer(agg_input, src_key_padding_mask=agg_mask) # (B, 2 + N_perms_padded // patch_size, d_model)
        
        # Step 5: Extract the aggregated event representation from the CLS token position and score it
        cls_out = agg_out[:, 0, :] # (B, d_model)
        event_scores = self.scorer(cls_out).squeeze(-1) # (B,)
        
        return event_scores


class SingleTieredTransformer_obj(nn.Module):
    """
    Single-Tiered Transformer architecture using only physics objects.
    
    Physics Context:
    This model processes the event-level physics objects (Lepton, MET, and AK4 Jets)
    directly through a single transformer stage using a learnable CLS token,
    without permutation combinatorial hypotheses or tabular MLP branches.
    """
    def __init__(self, d_model=64, nhead=4, num_layers=4, dropout=0.1, obj_means=None, obj_stds=None, mass_means=None, mass_stds=None):
        super().__init__()
        self.d_model = d_model
        
        if obj_means is not None and obj_stds is not None:
            self.register_buffer("obj_mean", torch.tensor(obj_means, dtype=torch.float32))
            self.register_buffer("obj_std", torch.tensor(obj_stds, dtype=torch.float32))
        else:
            self.register_buffer("obj_mean", torch.zeros(6, dtype=torch.float32))
            self.register_buffer("obj_std", torch.ones(6, dtype=torch.float32))
            
        if mass_means is not None and mass_stds is not None:
            self.register_buffer("mass_mean", torch.tensor(mass_means, dtype=torch.float32))
            self.register_buffer("mass_std", torch.tensor(mass_stds, dtype=torch.float32))
        else:
            self.register_buffer("mass_mean", torch.zeros(2, dtype=torch.float32))
            self.register_buffer("mass_std", torch.ones(2, dtype=torch.float32))
            
        self.feature_embed = nn.Linear(6, d_model)
        self.type_embed = nn.Embedding(3, d_model)
        
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        
        # Project 2-dim mass labels to d_model space
        self.label_proj = nn.Linear(2, d_model)
        self.mass_token_embed = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.mass_token_embed, std=0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.scorer = nn.Sequential(
            nn.Linear(d_model, int(d_model/2)),
            nn.GELU(),
            nn.LayerNorm(int(d_model/2)),
            nn.Linear(int(d_model/2), 1)
        )
        
    def forward(self, obj_features, obj_types, obj_mask, mass_labels):
        # Clip mass variable M (index 4) above 240
        feat0_3 = obj_features[:, :, :4]
        feat4 = torch.clamp(obj_features[:, :, 4:5], max=240.0)
        feat5 = obj_features[:, :, 5:]
        obj_features = torch.cat([feat0_3, feat4, feat5], dim=-1)
        obj_features = (obj_features - self.obj_mean) / (self.obj_std + 1e-8)
        
        # Normalize mass labels
        mass_labels = (mass_labels - self.mass_mean) / (self.mass_std + 1e-8)
        mass_token = self.label_proj(mass_labels).unsqueeze(1) + self.mass_token_embed # (B, 1, d_model)
        
        B, max_L, _ = obj_features.shape
        
        # Embed objects
        x_feat = self.feature_embed(obj_features) # (B, max_L, d_model)
        x_type = self.type_embed(obj_types)       # (B, max_L, d_model)
        x = x_feat + x_type                       # (B, max_L, d_model)
        
        # Prepend CLS token and mass token, then pass through transformer
        cls_tokens = self.cls_token.expand(B, -1, -1) # (B, 1, d_model)
        x_with_cls = torch.cat((cls_tokens, mass_token, x), dim=1) # (B, 2 + max_L, d_model)
        
        cls_mask = torch.zeros_like(obj_mask[:, :1]) # (B, 1)
        mass_mask = torch.zeros_like(obj_mask[:, :1]) # (B, 1)
        obj_mask_with_cls = torch.cat((cls_mask, mass_mask, obj_mask), dim=1) # (B, 2 + max_L)
        
        H_with_cls = self.transformer(x_with_cls, src_key_padding_mask=obj_mask_with_cls)
        cls_out = H_with_cls[:, 0, :] # (B, d_model)
        
        event_scores = self.scorer(cls_out).squeeze(-1) # (B,)
        
        return event_scores

