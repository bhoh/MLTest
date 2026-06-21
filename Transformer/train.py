#!/usr/bin/env python3.14
import os
# Enable MPS fallback for unsupported operations on Apple Silicon (M1/M2/M3/M4/M5)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gc
import json
import pickle
import gzip
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc
import onnx
import argparse

from models import TwoTieredTransformer, FullyConnected, FullyConnected_Transformer, SingleTieredTransformer_perm, SingleTieredTransformer_obj

np.random.seed(42)
torch.manual_seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_NAME = "transformer_atobb_ttlJ"
ONNX_PATH = f"{MODEL_DIR}/{MODEL_NAME}.onnx"
CHECKPOINT_PATH = f"{MODEL_DIR}/{MODEL_NAME}.pth"
STATS_PATH = f"{MODEL_DIR}/{MODEL_NAME}_stats.json"
CACHE_PATH_V3 = os.path.join(SCRIPT_DIR, "transformer_preprocessed_cache_v3.pkl.gz")

# Hyperparameters matching notebook defaults (or reasonable training epochs)
BATCH_SIZE = 256
ACCUMULATION_STEPS = 8
EPOCHS = 100
LR = 1e-4
DEVICE = torch.device("cpu")

class EventDataset(Dataset):
    def __init__(self, events):
        self.events = events
        
    def __len__(self):
        return len(self.events)
        
    def __getitem__(self, idx):
        return self.events[idx]

class BucketBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # Sort indices by the number of permutations: event[2] is perm_indices
        self.indices = list(range(len(dataset)))
        self.indices.sort(key=lambda idx: len(self.dataset.events[idx][2]))
        
        # Create batches of similar permutation sizes
        self.batches = [self.indices[i:i + batch_size] for i in range(0, len(self.indices), batch_size)]
        
    def __iter__(self):
        batches_to_yield = list(self.batches)
        if self.shuffle:
            import random
            random.shuffle(batches_to_yield)
        for batch in batches_to_yield:
            yield batch
            
    def __len__(self):
        return len(self.batches)


def make_collate_fn(stats=None):
    # Stats are not used in collate_fn because normalization is performed inside the model (ONNX-friendly)
    def collate_fn(batch):
        B = len(batch)
        # x is a list containing:
        # [0] obj_features, [1] obj_types, [2] perm_indices, [3] perm_features, [4] tab_features, [5] label, [6] weight, [7] mass_1, [8] mass_2
        lengths = [len(x[0]) for x in batch]
        n_perms = [len(x[2]) for x in batch]
        
        max_L = max(lengths)
        max_N_perms = max(n_perms)
        
        obj_features_padded = torch.zeros((B, max_L, 6), dtype=torch.float32)
        obj_types_padded = torch.zeros((B, max_L), dtype=torch.long)
        obj_mask = torch.ones((B, max_L), dtype=torch.bool)
        
        perm_indices_padded = torch.zeros((B, max_N_perms, 8), dtype=torch.long)
        perm_features_padded = torch.zeros((B, max_N_perms, 9), dtype=torch.float32)
        perm_mask = torch.ones((B, max_N_perms), dtype=torch.bool)
        
        tab_features_batch = torch.zeros((B, 39), dtype=torch.float32)
        mass_labels_batch = torch.zeros((B, 2), dtype=torch.float32)
        
        labels = torch.zeros((B,), dtype=torch.float32)
        weights = torch.zeros((B,), dtype=torch.float32)
        
        for i, x in enumerate(batch):
            L = lengths[i]
            N = n_perms[i]
            
            obj_features_padded[i, :L] = torch.tensor(x[0])
            obj_types_padded[i, :L] = torch.tensor(x[1])
            obj_mask[i, :L] = False
            
            perm_indices_padded[i, :N] = torch.tensor(x[2])
            perm_features_padded[i, :N] = torch.tensor(x[3])
            perm_mask[i, :N] = False
            
            # Concatenate original 37 tabular features with the two mass labels (index 7 and 8)
            orig_tab = x[4]
            extra_tab = np.array([x[7], x[8]], dtype=np.float32)
            tab_features_batch[i] = torch.tensor(np.concatenate([orig_tab, extra_tab]))
            
            mass_labels_batch[i] = torch.tensor([x[7], x[8]], dtype=torch.float32)
            
            labels[i] = x[5]
            weights[i] = x[6]
            
        return {
            'obj_features': obj_features_padded,
            'obj_types': obj_types_padded,
            'obj_mask': obj_mask,
            'perm_indices': perm_indices_padded,
            'perm_features': perm_features_padded,
            'perm_mask': perm_mask,
            'tab_features': tab_features_batch,
            'mass_labels': mass_labels_batch,
            'label': labels,
            'weight': weights
        }
    return collate_fn



def get_warmup_cosine_scheduler(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    parser = argparse.ArgumentParser(description="Train Transformer binary classifier.")
    parser.add_argument("--model", type=str, choices=["SingleTiered_perm", "SingleTiered_obj", "TwoTiered", "FullyConnected", "FullyConnected_Transformer"], default="TwoTiered",
                        help="Type of transformer model to train (default: TwoTiered)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--accumulation_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    default_device = "cpu"
    if torch.backends.mps.is_available():
        default_device = "mps"
    elif torch.cuda.is_available():
        default_device = "cuda"
        
    parser.add_argument("--device", type=str, default=default_device, choices=["cpu", "cuda", "mps"], help="Device to train on")
    parser.add_argument("--model_name", type=str, default="transformer_atobb_ttlJ",
                        help="Base model name for saving checkpoints and ONNX (default: transformer_atobb_ttlJ)")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay for Adam optimizer (default: 1e-6)")
    parser.add_argument("--dropout_rate", type=float, default=None, help="Dropout rate for model layers (uses model default if not specified)")
    parser.add_argument("--lr_decay_gamma", type=float, default=None, help="Learning rate decay factor gamma per epoch (uses no decay if not specified)")
    parser.add_argument("--num_layers", type=int, default=None, help="Number of transformer layers (ignored if model does not use it)")
    args = parser.parse_args()
    
    global BATCH_SIZE, ACCUMULATION_STEPS, EPOCHS, LR, DEVICE, ONNX_PATH, CHECKPOINT_PATH, STATS_PATH, MODEL_DIR
    BATCH_SIZE = args.batch_size
    ACCUMULATION_STEPS = args.accumulation_steps
    EPOCHS = args.epochs
    LR = args.lr
    DEVICE = torch.device(args.device)
    
    dp_str = f"dp{args.dropout_rate}" if args.dropout_rate is not None else "dpDefault"
    gamma_str = f"gm{args.lr_decay_gamma}" if args.lr_decay_gamma is not None else "gmDefault"
    nl_str = f"nl{args.num_layers}" if (args.num_layers is not None and args.model in ["TwoTiered", "SingleTiered_perm", "SingleTiered_obj", "FullyConnected_Transformer"]) else "nlDefault"
    param_dir_name = f"bs{args.batch_size}_ep{args.epochs}_lr{args.lr}_wd{args.weight_decay}_{dp_str}_{gamma_str}_{nl_str}"
    MODEL_DIR = os.path.join(MODEL_DIR, args.model, param_dir_name)
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    ONNX_PATH = f"{MODEL_DIR}/{args.model_name}.onnx"
    CHECKPOINT_PATH = f"{MODEL_DIR}/{args.model_name}.pth"
    STATS_PATH = f"{MODEL_DIR}/{args.model_name}_stats.json"
    
    if not os.path.exists(CACHE_PATH_V3):
        raise FileNotFoundError(f"Cache file {CACHE_PATH_V3} not found. Please run preprocess.py first.")
        
    print(f"Loading preprocessed data from cache: {CACHE_PATH_V3}")
    with gzip.open(CACHE_PATH_V3, "rb") as f:
        cache_data = pickle.load(f)
    
    sig_events = cache_data["sig_events"]
    bkg_events = cache_data["bkg_events"]
    print(f"Loaded {len(sig_events)} signal events and {len(bkg_events)} background events.")
    
    del cache_data
    gc.collect()
    
    # Weight handling (indexing index [6] of event lists)
    sig_weights = [abs(ev[6]) for ev in sig_events]
    bkg_weights = [abs(ev[6]) for ev in bkg_events]
    
    sig_sumw = sum(sig_weights)
    bkg_sumw = sum(bkg_weights)
    print(f"Signal weight sum: {sig_sumw:.2f}, Background weight sum: {bkg_sumw:.2f}")
    
    scale_sig = bkg_sumw / sig_sumw
    print(f"Scaling signal weights by factor: {scale_sig:.4f}")
    
    for ev in sig_events:
        ev[6] = abs(ev[6]) * scale_sig
    for ev in bkg_events:
        ev[6] = abs(ev[6])
        
    all_events = sig_events + bkg_events
    train_events, val_events = train_test_split(
        all_events, test_size=0.2, random_state=42, 
        stratify=[ev[5] for ev in all_events]  # label is index [5]
    )
    
    print(f"Train events: {len(train_events)}")
    print(f"Validation events: {len(val_events)}")
    
    # Calculate Normalization Statistics (standard normalization: mean and std)
    # obj_features is index [0], perm_features is index [3], tab_features is index [4]
    n_obj_features = train_events[0][0].shape[1]
    obj_means = np.zeros(n_obj_features)
    obj_stds = np.zeros(n_obj_features)
    for col in range(n_obj_features):
        vals = []
        for ev in train_events:
            vals.extend(ev[0][:, col])
        vals = np.array(vals)
        if col == 4: # Mass variable M
            vals = np.clip(vals, None, 240.0)
        obj_means[col] = float(np.mean(vals))
        obj_stds[col] = float(np.std(vals))
        
    n_perm_features = train_events[0][3].shape[1]
    perm_means = np.zeros(n_perm_features)
    perm_stds = np.zeros(n_perm_features)
    for col in range(n_perm_features):
        vals = []
        for ev in train_events:
            vals.extend(ev[3][:, col])
        vals = np.array(vals)
        if col < 6: # Mass variables: AWB_MASS, AW_MASS, A_MASS, W_MASS0, WB_MASS, W_MASS1
            vals = np.clip(vals, None, 240.0)
        perm_means[col] = float(np.mean(vals))
        perm_stds[col] = float(np.std(vals))
        
    n_tab_features = 39
    tab_means = np.zeros(n_tab_features)
    tab_stds = np.zeros(n_tab_features)
    for col in range(n_tab_features):
        if col < 37:
            vals = np.array([ev[4][col] for ev in train_events])
        elif col == 37:
            vals = np.array([ev[7] for ev in train_events])
        else:
            vals = np.array([ev[8] for ev in train_events])
        tab_means[col] = float(np.mean(vals))
        tab_stds[col] = float(np.std(vals))
        
    mass_means = tab_means[37:39]
    mass_stds = tab_stds[37:39]
        
    stats = ((obj_means, obj_stds), (perm_means, perm_stds), (tab_means, tab_stds))
    
    obj_feature_names = ["PT", "ETA", "COS_PHI", "SIN_PHI", "M", "BTAGGED"]
    print("Object Features Statistics (Clipped & Standard normalized):")
    for i, name in enumerate(obj_feature_names):
        print(f"  {name} mean: {obj_means[i]:.2f}, std: {obj_stds[i]:.2f}")
        
    perm_feature_names = ["AWB_MASS", "AW_MASS", "A_MASS", "W_MASS0", "WB_MASS", "W_MASS1", "A_DR", "AW_DR", "AWB_DR"]
    print("Permutation Features Statistics (Clipped & Standard normalized):")
    for i, name in enumerate(perm_feature_names):
        print(f"  {name} mean: {perm_means[i]:.2f}, std: {perm_stds[i]:.2f}")
        
    tab_feature_names = [
        "HT", "ST", "nJets", "nBJets",
        "bb_mass_01", "bb_mass_02", "bb_mass_12", "bb_mass_03", "bb_mass_13", "bb_mass_23",
        "bb_dr_01", "bb_dr_02", "bb_dr_12", "bb_dr_03", "bb_dr_13", "bb_dr_23",
        "bblnu_mass_01", "bblnu_mass_02", "bblnu_mass_12", "bblnu_mass_03", "bblnu_mass_13", "bblnu_mass_23",
        "bbjj_mass_01", "bbjj_mass_02", "bbjj_mass_12", "bbjj_mass_03", "bbjj_mass_13", "bbjj_mass_23",
        "bbbW_mass_012", "bbbW_mass_013", "bbbW_mass_023", "bbbW_mass_123",
        "bW_mass_013", "bW_mass_023", "bW_mass_123",
        "lnu_mass", "jj_mass",
        "mass_label_1", "mass_label_2"
    ]
    print("Tabular Features Statistics (Standard normalized):")
    for i, name in enumerate(tab_feature_names):
        print(f"  {name} mean: {tab_means[i]:.2f}, std: {tab_stds[i]:.2f}")
        
    stats_dict = {
        # Object features
        "pt_mean": float(obj_means[0]), "pt_std": float(obj_stds[0]),
        "eta_mean": float(obj_means[1]), "eta_std": float(obj_stds[1]),
        "cos_phi_mean": float(obj_means[2]), "cos_phi_std": float(obj_stds[2]),
        "sin_phi_mean": float(obj_means[3]), "sin_phi_std": float(obj_stds[3]),
        "m_mean": float(obj_means[4]), "m_std": float(obj_stds[4]),
        "btagged_mean": float(obj_means[5]), "btagged_std": float(obj_stds[5]),
        # Permutation features
        "awb_mass_mean": float(perm_means[0]), "awb_mass_std": float(perm_stds[0]),
        "aw_mass_mean": float(perm_means[1]), "aw_mass_std": float(perm_stds[1]),
        "a_mass_mean": float(perm_means[2]), "a_mass_std": float(perm_stds[2]),
        "w_mass0_mean": float(perm_means[3]), "w_mass0_std": float(perm_stds[3]),
        "wb_mass_mean": float(perm_means[4]), "wb_mass_std": float(perm_stds[4]),
        "w_mass1_mean": float(perm_means[5]), "w_mass1_std": float(perm_stds[5]),
        "a_dr_mean": float(perm_means[6]), "a_dr_std": float(perm_stds[6]),
        "aw_dr_mean": float(perm_means[7]), "aw_dr_std": float(perm_stds[7]),
        "awb_dr_mean": float(perm_means[8]), "awb_dr_std": float(perm_stds[8]),
        # Mass labels
        "mass_label_1_mean": float(mass_means[0]), "mass_label_1_std": float(mass_stds[0]),
        "mass_label_2_mean": float(mass_means[1]), "mass_label_2_std": float(mass_stds[1])
    }
    for i, name in enumerate(tab_feature_names):
        stats_dict[f"{name.lower()}_mean"] = float(tab_means[i])
        stats_dict[f"{name.lower()}_std"] = float(tab_stds[i])
        
    with open(STATS_PATH, "w") as f:
        json.dump(stats_dict, f)
        
    train_dataset = EventDataset(train_events)
    val_dataset = EventDataset(val_events)
    
    my_collate = make_collate_fn(stats)
    
    train_sampler = BucketBatchSampler(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_sampler = BucketBatchSampler(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, collate_fn=my_collate)
    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler, collate_fn=my_collate)
    
    model_kwargs = {}
    if args.dropout_rate is not None:
        if args.model in ["TwoTiered", "SingleTiered_perm", "SingleTiered_obj"]:
            model_kwargs["dropout"] = args.dropout_rate
        elif args.model == "FullyConnected":
            model_kwargs["dropout_rate"] = args.dropout_rate
        elif args.model == "FullyConnected_Transformer":
            model_kwargs["dropout"] = args.dropout_rate
            model_kwargs["fc_dropout_rate"] = args.dropout_rate

    if args.num_layers is not None:
        if args.model in ["SingleTiered_perm", "SingleTiered_obj", "FullyConnected_Transformer"]:
            model_kwargs["num_layers"] = args.num_layers
        elif args.model == "TwoTiered":
            model_kwargs["num_layers_t1"] = args.num_layers
            model_kwargs["num_layers_t2"] = args.num_layers

    if args.model == "TwoTiered":
        model = TwoTieredTransformer(obj_means=obj_means, obj_stds=obj_stds, mass_means=mass_means, mass_stds=mass_stds, **model_kwargs).to(DEVICE)
    elif args.model == "SingleTiered_perm":
        model = SingleTieredTransformer_perm(perm_means=perm_means, perm_stds=perm_stds, mass_means=mass_means, mass_stds=mass_stds, **model_kwargs).to(DEVICE)
    elif args.model == "SingleTiered_obj":
        model = SingleTieredTransformer_obj(obj_means=obj_means, obj_stds=obj_stds, mass_means=mass_means, mass_stds=mass_stds, **model_kwargs).to(DEVICE)
    elif args.model == "FullyConnected":
        model = FullyConnected(tab_means=tab_means, tab_stds=tab_stds, **model_kwargs).to(DEVICE)
    elif args.model == "FullyConnected_Transformer":
        model = FullyConnected_Transformer(obj_means=obj_means, obj_stds=obj_stds, tab_means=tab_means, tab_stds=tab_stds, mass_means=mass_means, mass_stds=mass_stds, **model_kwargs).to(DEVICE)
        
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss(reduction='none')
    
    scheduler = None
    if args.lr_decay_gamma is not None:
        num_warmup_epochs = int(0.1 * EPOCHS)
        print(f"Using learning rate decay gamma={args.lr_decay_gamma:.4f} with {num_warmup_epochs} warmup epochs (10% of total {EPOCHS} epochs)")
        def lr_lambda(epoch):
            if num_warmup_epochs > 0 and epoch < num_warmup_epochs:
                return float(epoch) / float(num_warmup_epochs)
            else:
                decay_epochs = epoch - num_warmup_epochs
                return float(args.lr_decay_gamma ** decay_epochs)
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    best_auc = 0.0
    
    print(f"Starting training loop for model type: {args.model}...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        epoch_weight_sum = 0.0
        
        optimizer.zero_grad()
        for step_idx, batch in enumerate(train_loader):
            targets = batch['label'].to(DEVICE)
            weights = batch['weight'].to(DEVICE)
            
            if args.model == "TwoTiered":
                obj_features = batch['obj_features'].to(DEVICE)
                obj_types = batch['obj_types'].to(DEVICE)
                obj_mask = batch['obj_mask'].to(DEVICE)
                perm_indices = batch['perm_indices'].to(DEVICE)
                perm_mask = batch['perm_mask'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(obj_features, obj_types, obj_mask, perm_indices, perm_mask, mass_labels)
            elif args.model == "SingleTiered_perm":
                perm_features = batch['perm_features'].to(DEVICE)
                perm_mask = batch['perm_mask'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(perm_features, perm_mask, mass_labels)
            elif args.model == "SingleTiered_obj":
                obj_features = batch['obj_features'].to(DEVICE)
                obj_types = batch['obj_types'].to(DEVICE)
                obj_mask = batch['obj_mask'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(obj_features, obj_types, obj_mask, mass_labels)
            elif args.model == "FullyConnected":
                tab_features = batch['tab_features'].to(DEVICE)
                outputs = model(tab_features)
            elif args.model == "FullyConnected_Transformer":
                obj_features = batch['obj_features'].to(DEVICE)
                obj_types = batch['obj_types'].to(DEVICE)
                obj_mask = batch['obj_mask'].to(DEVICE)
                tab_features = batch['tab_features'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(obj_features, obj_types, obj_mask, tab_features, mass_labels)
            
            loss = criterion(outputs, targets)
            loss_value = (loss * weights).sum() / (weights.sum() + 1e-8)
            
            scaled_loss = loss_value / ACCUMULATION_STEPS
            scaled_loss.backward()
            
            if (step_idx + 1) % ACCUMULATION_STEPS == 0 or (step_idx + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()
            
            epoch_loss += loss_value.item() * weights.sum().item()
            epoch_weight_sum += weights.sum().item()
            
        avg_train_loss = epoch_loss / (epoch_weight_sum + 1e-8)
        
        # Validation
        model.eval()
        val_preds = []
        val_targets = []
        val_weights = []
        
        with torch.no_grad():
            for batch in val_loader:
                targets = batch['label'].to(DEVICE)
                weights = batch['weight'].to(DEVICE)
                
                if args.model == "TwoTiered":
                    obj_features = batch['obj_features'].to(DEVICE)
                    obj_types = batch['obj_types'].to(DEVICE)
                    obj_mask = batch['obj_mask'].to(DEVICE)
                    perm_indices = batch['perm_indices'].to(DEVICE)
                    perm_mask = batch['perm_mask'].to(DEVICE)
                    mass_labels = batch['mass_labels'].to(DEVICE)
                    outputs = model(obj_features, obj_types, obj_mask, perm_indices, perm_mask, mass_labels)
                elif args.model == "SingleTiered_perm":
                    perm_features = batch['perm_features'].to(DEVICE)
                    perm_mask = batch['perm_mask'].to(DEVICE)
                    mass_labels = batch['mass_labels'].to(DEVICE)
                    outputs = model(perm_features, perm_mask, mass_labels)
                elif args.model == "SingleTiered_obj":
                    obj_features = batch['obj_features'].to(DEVICE)
                    obj_types = batch['obj_types'].to(DEVICE)
                    obj_mask = batch['obj_mask'].to(DEVICE)
                    mass_labels = batch['mass_labels'].to(DEVICE)
                    outputs = model(obj_features, obj_types, obj_mask, mass_labels)
                elif args.model == "FullyConnected":
                    tab_features = batch['tab_features'].to(DEVICE)
                    outputs = model(tab_features)
                elif args.model == "FullyConnected_Transformer":
                    obj_features = batch['obj_features'].to(DEVICE)
                    obj_types = batch['obj_types'].to(DEVICE)
                    obj_mask = batch['obj_mask'].to(DEVICE)
                    tab_features = batch['tab_features'].to(DEVICE)
                    mass_labels = batch['mass_labels'].to(DEVICE)
                    outputs = model(obj_features, obj_types, obj_mask, tab_features, mass_labels)
                    
                preds = torch.sigmoid(outputs)
                
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(targets.cpu().numpy())
                val_weights.extend(weights.cpu().numpy())
                
        val_preds = np.array(val_preds)
        val_targets = np.array(val_targets)
        val_weights = np.array(val_weights)
        
        fpr, tpr, _ = roc_curve(val_targets, val_preds, sample_weight=val_weights)
        val_auc = auc(fpr, tpr)
        
        print(f"Epoch {epoch+1:02d} | Train Loss: {avg_train_loss:.4f} | Val AUC: {val_auc:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if scheduler is not None:
            scheduler.step()
            
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print("--> Saved best model checkpoint!")
            
        # Release memory back to OS at the end of each epoch
        import ctypes
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        gc.collect()
        
    print("Evaluating best model...")
    model.load_state_dict(torch.load(CHECKPOINT_PATH))
    model.eval()
    
    val_preds = []
    val_targets = []
    val_weights = []
    
    with torch.no_grad():
        for batch in val_loader:
            targets = batch['label'].to(DEVICE)
            weights = batch['weight'].to(DEVICE)
            
            if args.model == "TwoTiered":
                obj_features = batch['obj_features'].to(DEVICE)
                obj_types = batch['obj_types'].to(DEVICE)
                obj_mask = batch['obj_mask'].to(DEVICE)
                perm_indices = batch['perm_indices'].to(DEVICE)
                perm_mask = batch['perm_mask'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(obj_features, obj_types, obj_mask, perm_indices, perm_mask, mass_labels)
            elif args.model == "SingleTiered_perm":
                perm_features = batch['perm_features'].to(DEVICE)
                perm_mask = batch['perm_mask'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(perm_features, perm_mask, mass_labels)
            elif args.model == "SingleTiered_obj":
                obj_features = batch['obj_features'].to(DEVICE)
                obj_types = batch['obj_types'].to(DEVICE)
                obj_mask = batch['obj_mask'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(obj_features, obj_types, obj_mask, mass_labels)
            elif args.model == "FullyConnected":
                tab_features = batch['tab_features'].to(DEVICE)
                outputs = model(tab_features)
            elif args.model == "FullyConnected_Transformer":
                obj_features = batch['obj_features'].to(DEVICE)
                obj_types = batch['obj_types'].to(DEVICE)
                obj_mask = batch['obj_mask'].to(DEVICE)
                tab_features = batch['tab_features'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(obj_features, obj_types, obj_mask, tab_features, mass_labels)
                
            preds = torch.sigmoid(outputs)
            
            val_preds.extend(preds.cpu().numpy())
            val_targets.extend(targets.cpu().numpy())
            val_weights.extend(weights.cpu().numpy())
            
    val_preds = np.array(val_preds)
    val_targets = np.array(val_targets)
    val_weights = np.array(val_weights)
    
    fpr, tpr, _ = roc_curve(val_targets, val_preds, sample_weight=val_weights)
    val_auc = auc(fpr, tpr)
    print(f"Validation AUC: {val_auc:.4f}")
    
    # Plot ROC Curve
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"Transformer (AUC = {val_auc:.4f})")
    plt.plot([0, 1], [0, 1], 'k--', label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{MODEL_DIR}/validation_roc.png", dpi=150)
    plt.close()
    
    # Plot Score Distributions
    plt.figure(figsize=(8, 6))
    plt.hist(val_preds[val_targets == 1], bins=50, range=(0, 1), weights=val_weights[val_targets == 1],
             alpha=0.5, label="Signal (AToBB)", density=True, color="blue")
    plt.hist(val_preds[val_targets == 0], bins=50, range=(0, 1), weights=val_weights[val_targets == 0],
             alpha=0.5, label="Background (TTLJ)", density=True, color="red")
    plt.xlabel("Classifier output score")
    plt.ylabel("Normalized density")
    plt.title("Classifier Output Score Distribution")
    plt.legend(loc="upper center")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{MODEL_DIR}/score_distribution.png", dpi=150)
    plt.close()
    
    # Evaluate best model on training set for train vs val comparison
    print("Evaluating best model on training set...")
    train_preds = []
    train_targets = []
    train_weights = []
    with torch.no_grad():
        for batch in train_loader:
            targets = batch['label'].to(DEVICE)
            weights = batch['weight'].to(DEVICE)
            
            if args.model == "TwoTiered":
                obj_features = batch['obj_features'].to(DEVICE)
                obj_types = batch['obj_types'].to(DEVICE)
                obj_mask = batch['obj_mask'].to(DEVICE)
                perm_indices = batch['perm_indices'].to(DEVICE)
                perm_mask = batch['perm_mask'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(obj_features, obj_types, obj_mask, perm_indices, perm_mask, mass_labels)
            elif args.model == "SingleTiered_perm":
                perm_features = batch['perm_features'].to(DEVICE)
                perm_mask = batch['perm_mask'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(perm_features, perm_mask, mass_labels)
            elif args.model == "SingleTiered_obj":
                obj_features = batch['obj_features'].to(DEVICE)
                obj_types = batch['obj_types'].to(DEVICE)
                obj_mask = batch['obj_mask'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(obj_features, obj_types, obj_mask, mass_labels)
            elif args.model == "FullyConnected":
                tab_features = batch['tab_features'].to(DEVICE)
                outputs = model(tab_features)
            elif args.model == "FullyConnected_Transformer":
                obj_features = batch['obj_features'].to(DEVICE)
                obj_types = batch['obj_types'].to(DEVICE)
                obj_mask = batch['obj_mask'].to(DEVICE)
                tab_features = batch['tab_features'].to(DEVICE)
                mass_labels = batch['mass_labels'].to(DEVICE)
                outputs = model(obj_features, obj_types, obj_mask, tab_features, mass_labels)
                
            preds = torch.sigmoid(outputs)
            
            train_preds.extend(preds.cpu().numpy())
            train_targets.extend(targets.cpu().numpy())
            train_weights.extend(weights.cpu().numpy())
            
    train_preds = np.array(train_preds)
    train_targets = np.array(train_targets)
    train_weights = np.array(train_weights)

    # Perform KS test using ROOT
    import ROOT
    ROOT.TH1.AddDirectory(False)
    
    def create_and_fill_th1(name, title, data, weights, bins=50, xmin=0.0, xmax=1.0):
        h = ROOT.TH1D(name, title, bins, xmin, xmax)
        h.Sumw2()
        data_np = np.asarray(data, dtype=np.float64)
        weights_np = np.asarray(weights, dtype=np.float64)
        h.FillN(len(data_np), data_np, weights_np)
        return h
        
    mask_train_bkg = (train_targets == 0)
    mask_val_bkg = (val_targets == 0)
    mask_train_sig = (train_targets == 1)
    mask_val_sig = (val_targets == 1)
    
    h_train_bkg = create_and_fill_th1("h_train_bkg", "Train TTLJ", train_preds[mask_train_bkg], train_weights[mask_train_bkg])
    h_val_bkg = create_and_fill_th1("h_val_bkg", "Val TTLJ", val_preds[mask_val_bkg], val_weights[mask_val_bkg])
    
    h_train_sig = create_and_fill_th1("h_train_sig", "Train AtoBB", train_preds[mask_train_sig], train_weights[mask_train_sig])
    h_val_sig = create_and_fill_th1("h_val_sig", "Val AtoBB", val_preds[mask_val_sig], val_weights[mask_val_sig])
    
    ks_pval_bkg = h_train_bkg.KolmogorovTest(h_val_bkg, "X")
    ks_pval_sig = h_train_sig.KolmogorovTest(h_val_sig, "X")
    
    print(f"ROOT KS test - Background (TTLJ) p-value: {ks_pval_bkg:.5f}")
    print(f"ROOT KS test - Signal (AtoBB) p-value: {ks_pval_sig:.5f}")
    
    # Plot train vs val comparison plots
    plt.figure(figsize=(8, 6))
    
    # Train histograms (stepfilled)
    plt.hist(train_preds[mask_train_bkg], bins=50, range=(0, 1), weights=train_weights[mask_train_bkg],
             histtype="stepfilled", density=True, alpha=0.15, label="train TTLJ", color="red", edgecolor="red")
    plt.hist(train_preds[mask_train_sig], bins=50, range=(0, 1), weights=train_weights[mask_train_sig],
             histtype="stepfilled", density=True, alpha=0.15, label="train AtoBB", color="blue", edgecolor="blue")
             
    # Validation histograms (dashed lines with KS p-value in label)
    plt.hist(val_preds[mask_val_bkg], bins=50, range=(0, 1), weights=val_weights[mask_val_bkg],
             histtype="step", density=True, linestyle="--", label=f"val TTLJ (KS: {ks_pval_bkg:.3f})", color="red", linewidth=1.5)
    plt.hist(val_preds[mask_val_sig], bins=50, range=(0, 1), weights=val_weights[mask_val_sig],
             histtype="step", density=True, linestyle="--", label=f"val AtoBB (KS: {ks_pval_sig:.3f})", color="blue", linewidth=1.5)
             
    plt.xlabel("Classifier output score")
    plt.ylabel("Normalized density")
    plt.title(f"Train vs Validation Overtraining Check ({args.model})")
    plt.legend(loc="upper center", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/train_val_comparison.png", dpi=150)
    plt.savefig(f"{MODEL_DIR}/overtraining_check.png", dpi=150)
    plt.close()
    
    print("Exporting model to ONNX...")
    dummy_batch = next(iter(val_loader))
    
    # Exporting is safer and more compatible on CPU to avoid MPS limitations
    model.to("cpu")
    model.eval()
    
    if args.model == "TwoTiered":
        dummy_obj_features = dummy_batch['obj_features'][:1].to("cpu")
        dummy_obj_types = dummy_batch['obj_types'][:1].to("cpu")
        dummy_obj_mask = dummy_batch['obj_mask'][:1].to("cpu")
        dummy_perm_indices = dummy_batch['perm_indices'][:1].to("cpu")
        dummy_perm_mask = dummy_batch['perm_mask'][:1].to("cpu")
        dummy_mass_labels = dummy_batch['mass_labels'][:1].to("cpu")
        
        torch.onnx.export(
            model, 
            (dummy_obj_features, dummy_obj_types, dummy_obj_mask, dummy_perm_indices, dummy_perm_mask, dummy_mass_labels),
            ONNX_PATH,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["obj_features", "obj_types", "obj_mask", "perm_indices", "perm_mask", "mass_labels"],
            output_names=["event_score"],
            dynamic_axes={
                "obj_features": {0: "batch_size", 1: "max_objects"},
                "obj_types": {0: "batch_size", 1: "max_objects"},
                "obj_mask": {0: "batch_size", 1: "max_objects"},
                "perm_indices": {0: "batch_size", 1: "max_permutations"},
                "perm_mask": {0: "batch_size", 1: "max_permutations"},
                "mass_labels": {0: "batch_size"},
                "event_score": {0: "batch_size"}
            }
        )
    elif args.model == "SingleTiered_perm":
        dummy_perm_features = dummy_batch['perm_features'][:1].to("cpu")
        dummy_perm_mask = dummy_batch['perm_mask'][:1].to("cpu")
        dummy_mass_labels = dummy_batch['mass_labels'][:1].to("cpu")
        
        torch.onnx.export(
            model, 
            (dummy_perm_features, dummy_perm_mask, dummy_mass_labels),
            ONNX_PATH,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["perm_features", "perm_mask", "mass_labels"],
            output_names=["event_score"],
            dynamic_axes={
                "perm_features": {0: "batch_size", 1: "max_permutations"},
                "perm_mask": {0: "batch_size", 1: "max_permutations"},
                "mass_labels": {0: "batch_size"},
                "event_score": {0: "batch_size"}
            }
        )
    elif args.model == "SingleTiered_obj":
        dummy_obj_features = dummy_batch['obj_features'][:1].to("cpu")
        dummy_obj_types = dummy_batch['obj_types'][:1].to("cpu")
        dummy_obj_mask = dummy_batch['obj_mask'][:1].to("cpu")
        dummy_mass_labels = dummy_batch['mass_labels'][:1].to("cpu")
        
        torch.onnx.export(
            model,
            (dummy_obj_features, dummy_obj_types, dummy_obj_mask, dummy_mass_labels),
            ONNX_PATH,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["obj_features", "obj_types", "obj_mask", "mass_labels"],
            output_names=["event_score"],
            dynamic_axes={
                "obj_features": {0: "batch_size", 1: "max_objects"},
                "obj_types": {0: "batch_size", 1: "max_objects"},
                "obj_mask": {0: "batch_size", 1: "max_objects"},
                "mass_labels": {0: "batch_size"},
                "event_score": {0: "batch_size"}
            }
        )
    elif args.model == "FullyConnected":
        dummy_tab_features = dummy_batch['tab_features'][:1].to("cpu")
        
        torch.onnx.export(
            model,
            (dummy_tab_features,),
            ONNX_PATH,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["tab_features"],
            output_names=["event_score"],
            dynamic_axes={
                "tab_features": {0: "batch_size"},
                "event_score": {0: "batch_size"}
            }
        )
    elif args.model == "FullyConnected_Transformer":
        dummy_obj_features = dummy_batch['obj_features'][:1].to("cpu")
        dummy_obj_types = dummy_batch['obj_types'][:1].to("cpu")
        dummy_obj_mask = dummy_batch['obj_mask'][:1].to("cpu")
        dummy_tab_features = dummy_batch['tab_features'][:1].to("cpu")
        dummy_mass_labels = dummy_batch['mass_labels'][:1].to("cpu")
        
        torch.onnx.export(
            model,
            (dummy_obj_features, dummy_obj_types, dummy_obj_mask, dummy_tab_features, dummy_mass_labels),
            ONNX_PATH,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["obj_features", "obj_types", "obj_mask", "tab_features", "mass_labels"],
            output_names=["event_score"],
            dynamic_axes={
                "obj_features": {0: "batch_size", 1: "max_objects"},
                "obj_types": {0: "batch_size", 1: "max_objects"},
                "obj_mask": {0: "batch_size", 1: "max_objects"},
                "tab_features": {0: "batch_size"},
                "mass_labels": {0: "batch_size"},
                "event_score": {0: "batch_size"}
            }
        )
    print(f"Exported model successfully to {ONNX_PATH}!")
    
    # Validate ONNX structure
    onnx_model = onnx.load(ONNX_PATH)
    onnx.checker.check_model(onnx_model)
    print("ONNX model checker successfully passed! The exported model structure is valid.")

if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    main()
