#!/usr/bin/env python3
import os
import gc
import pickle
import numpy as np
import ROOT

BASE_DIR = "/data9/Users/bhoh/SKNanoOutput/AtobbMLTree/2024"

SIG_FILES = [
    f"{BASE_DIR}/TTToHcToWAToBB-MHc160_MA155.root",
    f"{BASE_DIR}/TTToHcToWAToBB-MHc130_MA90.root",
    f"{BASE_DIR}/TTToHcToWAToBB-MHc70_MA15.root",
    f"{BASE_DIR}/TTToHcToWAToBB-MHc100_MA60.root",
]

BKG_FILES = [
    f"{BASE_DIR}/TTLJ_powheg.root",
]

N_BKG = 150000
CACHE_PATH_V3 = "/home/bhoh/test/transformer_preprocessed_cache_v3.pkl.gz"

def load_and_preprocess(files, label, max_events=None):
    events = []
    cols = [
        'vec_pt', 'vec_eta', 'vec_cos_phi', 'vec_sin_phi', 'vec_M', 'vec_btagged', 
        'vec_AWb_mass', 'vec_AW_mass', 'vec_A_mass', 'vec_W_mass0', 'vec_Wb_mass', 'vec_W_mass1',
        'vec_A_dr', 'vec_AW_dr', 'vec_AWb_dr',
        'A_cands', 'W_signal_cands', 'top_b_signal_cands', 'W_cands', 'top_b_cands',
        'weight_train',
        # Tabular variables
        'HT', 'ST', 'nJets', 'nBJets',
        'bb_mass_01', 'bb_mass_02', 'bb_mass_12', 'bb_mass_03', 'bb_mass_13', 'bb_mass_23',
        'bb_dr_01', 'bb_dr_02', 'bb_dr_12', 'bb_dr_03', 'bb_dr_13', 'bb_dr_23',
        'bblnu_mass_01', 'bblnu_mass_02', 'bblnu_mass_12', 'bblnu_mass_03', 'bblnu_mass_13', 'bblnu_mass_23',
        'bbjj_mass_01', 'bbjj_mass_02', 'bbjj_mass_12', 'bbjj_mass_03', 'bbjj_mass_13', 'bbjj_mass_23',
        'bbbW_mass_012', 'bbbW_mass_013', 'bbbW_mass_023', 'bbbW_mass_123',
        'bW_mass_013', 'bW_mass_023', 'bW_mass_123',
        'lnu_mass', 'jj_mass'
    ]
    
    for filepath in files:
        if not os.path.exists(filepath):
            raise FileNotFoundError(filepath)
        print(f"Opening {filepath}...")
        
        if label == 1:
            import re
            filename = os.path.basename(filepath)
            mhc_match = re.search(r'MHc(\d+)', filename)
            ma_match = re.search(r'MA(\d+)', filename)
            if mhc_match and ma_match:
                file_mhc = float(mhc_match.group(1))
                file_ma = float(ma_match.group(1))
            else:
                raise ValueError(f"Could not parse MHc/MA from filename: {filename}")
        else:
            file_mhc = 0.0
            file_ma = 0.0

        f = ROOT.TFile.Open(filepath, "READ")
        tree = f.Get("Training_Tree")
        rdf = ROOT.RDataFrame(tree)
        
        total_entries = tree.GetEntries()
        if max_events is not None and total_entries > max_events:
            print(f"Limiting to {max_events} events (total entries: {total_entries})")
            rdf = rdf.Range(0, max_events)
            
        arr = rdf.AsNumpy(cols)
        f.Close()
        
        n_events = len(arr['vec_pt'])
        print(f"Processing {n_events} events...")
        for idx in range(n_events):
            pt = np.array(arr['vec_pt'][idx], dtype=np.float32)
            eta = np.array(arr['vec_eta'][idx], dtype=np.float32)
            cos_phi = np.array(arr['vec_cos_phi'][idx], dtype=np.float32)
            sin_phi = np.array(arr['vec_sin_phi'][idx], dtype=np.float32)
            m = np.array(arr['vec_M'][idx], dtype=np.float32)
            btagged = np.array(arr['vec_btagged'][idx], dtype=np.float32)
            
            awb_mass = np.array(arr['vec_AWb_mass'][idx], dtype=np.float32)
            aw_mass = np.array(arr['vec_AW_mass'][idx], dtype=np.float32)
            a_mass = np.array(arr['vec_A_mass'][idx], dtype=np.float32)
            w_mass0 = np.array(arr['vec_W_mass0'][idx], dtype=np.float32)
            wb_mass = np.array(arr['vec_Wb_mass'][idx], dtype=np.float32)
            w_mass1 = np.array(arr['vec_W_mass1'][idx], dtype=np.float32)
            a_dr = np.array(arr['vec_A_dr'][idx], dtype=np.float32)
            aw_dr = np.array(arr['vec_AW_dr'][idx], dtype=np.float32)
            awb_dr = np.array(arr['vec_AWb_dr'][idx], dtype=np.float32)
            
            a_cands = np.array(arr['A_cands'][idx], dtype=np.int64)
            w_sig = np.array(arr['W_signal_cands'][idx], dtype=np.int64)
            tb_sig = np.array(arr['top_b_signal_cands'][idx], dtype=np.int64)
            w_cands = np.array(arr['W_cands'][idx], dtype=np.int64)
            tb_cands = np.array(arr['top_b_cands'][idx], dtype=np.int64)
            
            weight = float(arr['weight_train'][idx])
            
            L = len(pt)
            if L < 8:
                continue
                
            N_perms = len(tb_cands)
            if N_perms == 0:
                continue
                
            a_cands = a_cands.reshape(N_perms, 2)
            w_sig = w_sig.reshape(N_perms, 2)
            tb_sig = tb_sig.reshape(N_perms, 1)
            w_cands = w_cands.reshape(N_perms, 2)
            tb_cands = tb_cands.reshape(N_perms, 1)
            
            perm_indices = np.concatenate([a_cands, w_sig, tb_sig, w_cands, tb_cands], axis=-1).astype(np.int8)
            
            perm_features = np.stack([
                awb_mass, aw_mass, a_mass, w_mass0, wb_mass, w_mass1, a_dr, aw_dr, awb_dr
            ], axis=-1).astype(np.float32)
            
            obj_features = np.stack([pt, eta, cos_phi, sin_phi, m, btagged], axis=-1).astype(np.float32)
            obj_types = np.array([0, 1] + [2]*(L - 2), dtype=np.int8)
            
            tab_features = np.array([
                arr['HT'][idx], arr['ST'][idx], arr['nJets'][idx], arr['nBJets'][idx],
                arr['bb_mass_01'][idx], arr['bb_mass_02'][idx], arr['bb_mass_12'][idx],
                arr['bb_mass_03'][idx], arr['bb_mass_13'][idx], arr['bb_mass_23'][idx],
                arr['bb_dr_01'][idx], arr['bb_dr_02'][idx], arr['bb_dr_12'][idx],
                arr['bb_dr_03'][idx], arr['bb_dr_13'][idx], arr['bb_dr_23'][idx],
                arr['bblnu_mass_01'][idx], arr['bblnu_mass_02'][idx], arr['bblnu_mass_12'][idx],
                arr['bblnu_mass_03'][idx], arr['bblnu_mass_13'][idx], arr['bblnu_mass_23'][idx],
                arr['bbjj_mass_01'][idx], arr['bbjj_mass_02'][idx], arr['bbjj_mass_12'][idx],
                arr['bbjj_mass_03'][idx], arr['bbjj_mass_13'][idx], arr['bbjj_mass_23'][idx],
                arr['bbbW_mass_012'][idx], arr['bbbW_mass_013'][idx], arr['bbbW_mass_023'][idx], arr['bbbW_mass_123'][idx],
                arr['bW_mass_013'][idx], arr['bW_mass_023'][idx], arr['bW_mass_123'][idx],
                arr['lnu_mass'][idx], arr['jj_mass'][idx]
            ], dtype=np.float32)
            
            # Save as list (mutable) instead of dict/tuple to allow scaling weight in-place
            events.append([
                obj_features,
                obj_types,
                perm_indices,
                perm_features,
                tab_features,
                int(label),
                float(weight),
                file_mhc,
                file_ma
            ])
            
    return events

def main():
    print("Starting local preprocessing...")
    print("Preprocessing signal ROOT files...")
    sig_events = load_and_preprocess(SIG_FILES, label=1)
    gc.collect()
    
    print("Preprocessing background ROOT files...")
    bkg_events = load_and_preprocess(BKG_FILES, label=0, max_events=N_BKG)
    gc.collect()
    
    # Group signal events by (MHc, MA) and estimate sumw
    from collections import defaultdict
    sig_sums = defaultdict(float)
    for ev in sig_events:
        sig_sums[(ev[7], ev[8])] += ev[6]
        
    print("Signal mass points sumw:")
    for (mhc, ma), sumw in sorted(sig_sums.items()):
        print(f"  MHc={mhc}, MA={ma}: sumw={sumw:.4f}")
        
    total_sig_sumw = sum(sig_sums.values())
    if total_sig_sumw > 0:
        profiles = sorted(list(sig_sums.keys()))
        probabilities = [sig_sums[p] / total_sig_sumw for p in profiles]
        
        n_bkg = len(bkg_events)
        if n_bkg > 0:
            print(f"Assigning mass labels to {n_bkg} background events proportional to signal sumw...")
            counts = []
            current_sum = 0
            for idx, p in enumerate(profiles):
                if idx == len(profiles) - 1:
                    counts.append(n_bkg - current_sum)
                else:
                    c = int(round(sig_sums[p] / total_sig_sumw * n_bkg))
                    counts.append(c)
                    current_sum += c
            
            choices = []
            for idx, c in enumerate(counts):
                choices.extend([idx] * c)
                
            np.random.seed(42)
            np.random.shuffle(choices)
            
            for idx, choice in enumerate(choices):
                mhc, ma = profiles[choice]
                bkg_events[idx][7] = mhc
                bkg_events[idx][8] = ma
    else:
        print("Warning: Total signal sumw is 0. Background mass labels remain 0.0.")
        
    print(f"Saving preprocessed data to cache: {CACHE_PATH_V3}")
    os.makedirs(os.path.dirname(CACHE_PATH_V3), exist_ok=True)
    import gzip
    with gzip.open(CACHE_PATH_V3, "wb", compresslevel=3) as f:
        pickle.dump({"sig_events": sig_events, "bkg_events": bkg_events}, f, protocol=pickle.HIGHEST_PROTOCOL)
            
    print(f"Successfully saved {len(sig_events)} signal and {len(bkg_events)} background events.")

if __name__ == "__main__":
    main()
