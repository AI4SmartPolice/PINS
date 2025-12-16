import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import os
import sys
import h5py
from tqdm import tqdm
import random
import pickle
from rdkit import Chem 
from rdkit import RDLogger
from rdkit.Chem import rdMolDescriptors
from transformers import AutoTokenizer 
from datetime import datetime
import contextlib
import argparse 
import shutil
from scipy.spatial.distance import cosine
from collections import Counter
import csv
import time

# --- Import Model ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)
try:
    from chemt5_multitask_model import ChemT5MultitaskModel, D_MODEL, MAX_SMILES_LEN
except ImportError:
    raise ImportError("Error: ChemT5MultitaskModel not found.")

# --- Evaluation Metrics ---
EVAL_DIR = os.path.join(SCRIPT_DIR, '..', 'evaluation')
sys.path.append(EVAL_DIR)
try:
    from mol_translation_metrics import mol_evaluate
    from fingerprint_metrics import molfinger_evaluate
    HAS_EVAL = True
except ImportError:
    HAS_EVAL = False

ROOT_DIR = ""
DATA_DIR = os.path.join(ROOT_DIR, 'data', 'spectrum_to_struct')
SUBSTRUCT_PKL_PATH = os.path.join(ROOT_DIR, 'data', 'substructures.pkl')
CHECKPOINT_DIR = os.path.join(ROOT_DIR, 'ckpts')
LOG_DIR = os.path.join(ROOT_DIR, 'log')
MODEL_NAME = os.path.join(ROOT_DIR, 'ckpts', 'ChemT5') 

# --- HYPERPARAMETERS ---
BATCH_SIZE = 32    
EVAL_BATCH_SIZE = 32
MAX_EPOCHS_STAGE1 = 50 
MAX_EPOCHS_STAGE2 = 30
PATIENCE = 3
LAMBDA_SUBSTRUCT = 1.0 
TOP_K_SAMPLES = 15 

# --- Utils ---
class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self): self.terminal.flush(); self.log.flush()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

def tokens_to_smiles(tokens, tokenizer):
    return tokenizer.decode(tokens, skip_special_tokens=True).replace(' ', '')

@contextlib.contextmanager
def suppress_rdkit_logs():
    RDLogger.DisableLog('rdApp.*')
    try: yield
    finally: RDLogger.EnableLog('rdApp.*')

# --- DATASET ---
class NMRSpectrumT5Dataset(Dataset):
    def __init__(self, data_path, tokenizer, max_len, mode='train'):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mode = mode 
        
        self.smiles = np.load(os.path.join(data_path, 'smiles.npy'), allow_pickle=True)
        self.spectra_file = h5py.File(os.path.join(data_path, 'spectra.h5'), 'r')
        self.spectra = self.spectra_file['spectra']
        self.substruct_file = h5py.File(os.path.join(data_path, 'substructures.h5'), 'r')
        self.substructures = self.substruct_file['substructure_labels'] 
        self.length = len(self.smiles)
        
    def __len__(self): return self.length

    def __getitem__(self, idx):
        spectrum = torch.tensor(self.spectra[idx], dtype=torch.float)
        sub_labels = torch.tensor(self.substructures[idx].astype(np.float32), dtype=torch.float)
        
        raw_smiles = self.smiles[idx]
        if isinstance(raw_smiles, bytes): raw_smiles = raw_smiles.decode('utf-8')
        
        target_smiles = raw_smiles 
        if self.mode == 'train':
            try:
                mol = Chem.MolFromSmiles(raw_smiles)
                if mol and random.random() > 0.5:
                    target_smiles = Chem.MolToSmiles(mol, canonical=False, doRandom=True)
            except: pass
        
        enc = self.tokenizer(target_smiles, max_length=self.max_len, truncation=True, padding='max_length', return_tensors="pt")
        labels = enc.input_ids.squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        try:
            mol_raw = Chem.MolFromSmiles(raw_smiles)
            if mol_raw: formula_text = f"Formula: {rdMolDescriptors.CalcMolFormula(mol_raw)}"
            else: formula_text = "Formula: Unknown"
        except: formula_text = "Formula: Unknown"
            
        f_enc = self.tokenizer(formula_text, max_length=32, truncation=True, padding='max_length', return_tensors="pt")
        
        return {
            "spectrum": spectrum, "sub_labels": sub_labels, "labels": labels, "raw_smiles": raw_smiles,
            "f_ids": f_enc.input_ids.squeeze(0), "f_mask": f_enc.attention_mask.squeeze(0)
        }

# --- Validation Logic ---
def validate_loss(model, dataloader, criterion_sub, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Val", leave=False, file=sys.stderr):
            spec = batch['spectrum'].to(device)
            sub = batch['sub_labels'].to(device)
            lbl = batch['labels'].to(device)
            fid = batch['f_ids'].to(device)
            fmk = batch['f_mask'].to(device)
            
            loss_gen, logits_sub = model(spec, fid, fmk, labels=lbl)
            loss_sub = criterion_sub(logits_sub, sub)
            loss = loss_gen + LAMBDA_SUBSTRUCT * loss_sub
            total_loss += loss.item() * spec.size(0)
    return total_loss / len(dataloader.dataset)


def evaluate_with_reranking(model, test_loader, tokenizer, device, k=TOP_K_SAMPLES, label="Eval"):

    N_POOL = 50  
    RESULTS_DIR = "../results"
    # ----------------
    
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_filename = os.path.join(RESULTS_DIR, f"eval_results_{label}_{timestamp}.csv")
    
    model.eval()
    print(f"\n>>> [{label}] Running Eval (Dual Top-K: Raw vs RR-Voting, N={N_POOL})...")
    print(f">>> Saving results to: {csv_filename}")
    

    all_targets = []
    all_top1_preds_rr = []      # RR (Voting) Top-1
    all_top1_preds_raw = []     # Raw (Greedy) Top-1

    correct_topk_rr = 0      
    correct_topk_raw = 0    
    correct_top1_rr = 0
    correct_top1_raw = 0
    total = 0
    
    csv_rows = []
    
    with suppress_rdkit_logs():
        tqdm_bar = tqdm(test_loader, desc=f"Eval {label}", file=sys.stderr)
        
        for batch in tqdm_bar:
            spec = batch['spectrum'].to(device)
            fid = batch['f_ids'].to(device)
            fmk = batch['f_mask'].to(device)
            targets = batch['raw_smiles']
            bs = len(targets)
            
            with torch.no_grad():
                
                greedy_ids = model.generate(spec, fid, fmk, num_samples=1, mode='greedy')
                
              
                sample_ids = model.generate(spec, fid, fmk, num_samples=N_POOL, mode='sample')
            
            for i in range(bs):
                # --- Target ---
                target_raw = targets[i]
                target_mol = Chem.MolFromSmiles(target_raw)
                target_canon = Chem.MolToSmiles(target_mol, canonical=True) if target_mol else "INVALID"
                all_targets.append(target_raw)
                
             
                heavy_atom_count = target_mol.GetNumHeavyAtoms() if target_mol else 0
                
                greedy_smi = tokens_to_smiles(greedy_ids[i, 0], tokenizer)
                greedy_mol = Chem.MolFromSmiles(greedy_smi)
                greedy_canon = ""
                if greedy_mol:
                    greedy_canon = Chem.MolToSmiles(greedy_mol, canonical=True)
                
                all_top1_preds_raw.append(greedy_canon)
                is_hit_raw_top1 = (greedy_canon == target_canon)
                if is_hit_raw_top1:
                    correct_top1_raw += 1
                
                sample_canons_all = [] 
                raw_list_canons = []   
                
                if greedy_canon:
                    raw_list_canons.append(greedy_canon)
                
                for j in range(N_POOL):
                    smi = tokens_to_smiles(sample_ids[i, j], tokenizer)
                    mol = Chem.MolFromSmiles(smi)
                    if mol:
                        canon = Chem.MolToSmiles(mol, canonical=True)
                        sample_canons_all.append(canon)
                        
                        if len(raw_list_canons) < k:
                            if canon != greedy_canon:
                                raw_list_canons.append(canon)
                
   
                is_hit_raw_topk = (target_canon in raw_list_canons)
                if is_hit_raw_topk:
                    correct_topk_raw += 1


                counts = Counter(sample_canons_all)
                
                ranked_candidates = counts.most_common()
                
                
                unique_sorted_candidates = [x[0] for x in ranked_candidates]
                
                
                rr_top_k_list = unique_sorted_candidates[:k]
                
          
                if greedy_canon:
                    if greedy_canon not in rr_top_k_list:
                        if len(rr_top_k_list) < k:
                            rr_top_k_list.append(greedy_canon)
                        else:
                            
                            rr_top_k_list = rr_top_k_list[:-1] + [greedy_canon]
                
        
                is_hit_rr_topk = (target_canon in rr_top_k_list)
                if is_hit_rr_topk:
                    correct_topk_rr += 1
                

                rr_pred_top1 = ""
                
                if rr_top_k_list:
                    
                    best_candidate = rr_top_k_list[0]
                    best_count = counts[best_candidate]
                    
                    
                    if best_count == 1 and greedy_canon:
                        rr_pred_top1 = greedy_canon
                    else:
                        rr_pred_top1 = best_candidate
                else:
                    rr_pred_top1 = greedy_canon

                all_top1_preds_rr.append(rr_pred_top1)
                is_hit_rr_top1 = (rr_pred_top1 == target_canon)
                if is_hit_rr_top1:
                    correct_top1_rr += 1
                

                csv_rows.append({
                    "target_smiles": target_canon,
                    "raw_top1_smiles": greedy_canon,
                    "rr_top1_smiles": rr_pred_top1,
                    "heavy_atom_count": heavy_atom_count,
                    "hit_raw_top1": 1 if is_hit_raw_top1 else 0,
                    "hit_rr_top1": 1 if is_hit_rr_top1 else 0,
                    "hit_raw_top15": 1 if is_hit_raw_topk else 0,
                    "hit_rr_top15": 1 if is_hit_rr_topk else 0
                })
                
                total += 1
            

            tqdm_bar.set_postfix(
                R_Rec=f"{correct_topk_rr/total:.3f}", 
                Raw1=f"{correct_top1_raw/total:.3f}", 
                RR1=f"{correct_top1_rr/total:.3f}"
            )


    print(f"\nWriting results to {csv_filename} ...")
    keys = csv_rows[0].keys() if csv_rows else []
    with open(csv_filename, 'w', newline='', encoding='utf-8') as f:
        dict_writer = csv.DictWriter(f, fieldnames=keys)
        dict_writer.writeheader()
        dict_writer.writerows(csv_rows)
    print("Done.")

    # --- Metrics Dict ---
    metrics = {
        "[Raw] Top-15 Acc": correct_topk_raw / total,
        "[RR] Top-15 Acc": correct_topk_rr / total,
    }
    
    if HAS_EVAL:
        print("\nCalculating detailed metrics...")
        with suppress_rdkit_logs():
            # RR Metrics (Voting)
            b_rr, em_rr, lev_rr, val_rr, _ = mol_evaluate(all_targets, all_top1_preds_rr, ['test']*total, verbose=False)
            _, maccs_rr, rdk_rr, morg_rr = molfinger_evaluate(all_targets, all_top1_preds_rr, morgan_r=2, verbose=False)
            
            # Raw Metrics (Greedy)
            b_raw, em_raw, lev_raw, val_raw, _ = mol_evaluate(all_targets, all_top1_preds_raw, ['test']*total, verbose=False)
            _, maccs_raw, rdk_raw, morg_raw = molfinger_evaluate(all_targets, all_top1_preds_raw, morgan_r=2, verbose=False)
            
        metrics.update({
            "[RR] Top-1 Acc": em_rr, "[RR] BLEU": b_rr, "[RR] Levenshtein": lev_rr, 
            "[RR] Validity": val_rr, "[RR] MACCS": maccs_rr, "[RR] RDK": rdk_rr, "[RR] Morgan": morg_rr,
            
            "[Raw] Top-1 Acc": em_raw, "[Raw] BLEU": b_raw, "[Raw] Levenshtein": lev_raw,
            "[Raw] Validity": val_raw, "[Raw] MACCS": maccs_raw, "[Raw] RDK": rdk_raw, "[Raw] Morgan": morg_raw
        })
    
    # Print
    print("\n" + "="*60)
    print(f"FINAL METRICS (Dual Eval: Raw vs RR): {label}")
    print("="*60)
    for k, v in metrics.items(): print(f"{k:<25} | {v:.4f}")
    print("="*60 + "\n")
    
    return metrics
    
# --- Early Stopper ---
class EarlyStopper:
    def __init__(self, patience=PATIENCE, checkpoint_path=None):
        self.patience = patience
        self.counter = 0
        self.min_val_loss = np.inf
        self.checkpoint_path = checkpoint_path

    def early_stop(self, val_loss, model):
        if val_loss < self.min_val_loss:
            self.min_val_loss = val_loss
            self.counter = 0
            if self.checkpoint_path:
                torch.save(model.state_dict(), self.checkpoint_path)
                print(f"  >>> [EarlyStop] Best Val Loss: {val_loss:.4f}. Model Saved.")
        elif val_loss >= self.min_val_loss:
            self.counter += 1
            if self.counter >= self.patience: return True
        return False

# --- GENERIC TRAINING STAGE FUNCTION ---
def run_training_stage(
    stage_name, model, train_loader, val_loader, 
    lr, max_epochs, patience, save_path, criterion_sub, device
):
    print(f"\n>>> Starting {stage_name} (Max Ep: {max_epochs}, LR: {lr:.1e})")
    
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-7)
    stopper = EarlyStopper(patience=patience, checkpoint_path=save_path)
    
    for epoch in range(max_epochs):
        model.train()
        total_loss = 0
        tqdm_bar = tqdm(train_loader, desc=f"{stage_name} Ep {epoch+1}", leave=True, file=sys.stderr)
        
        for batch in tqdm_bar:
            spec = batch['spectrum'].to(device)
            sub = batch['sub_labels'].to(device)
            lbl = batch['labels'].to(device)
            fid = batch['f_ids'].to(device)
            fmk = batch['f_mask'].to(device)
            
            optimizer.zero_grad()
            loss_gen, logits_sub = model(spec, fid, fmk, labels=lbl)
            loss_sub = criterion_sub(logits_sub, sub)
            loss = loss_gen + LAMBDA_SUBSTRUCT * loss_sub
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            tqdm_bar.set_postfix(Loss=f"{loss.item():.2f}")
            
        avg_train = total_loss / len(train_loader)
        avg_val = validate_loss(model, val_loader, criterion_sub, device)
        scheduler.step(avg_val)
        
        print(f"[{stage_name}] Ep {epoch+1} | Train: {avg_train:.4f} | Val: {avg_val:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if stopper.early_stop(avg_val, model):
            print(f"[{stage_name}] Early Stopping at Epoch {epoch+1}")
            break
            
    print(f"[{stage_name}] Finished. Best Checkpoint: {save_path}")
    return save_path

# --- MAIN CONTROLLER ---
def train_two_stage(seed, args):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    with open(os.path.join(DATA_DIR, 'split_indices.p'), 'rb') as f: split = pickle.load(f)
    
    model = ChemT5MultitaskModel(t5_model_name=MODEL_NAME, d_model=D_MODEL).to(device)
    criterion = nn.BCEWithLogitsLoss()
    
    path_stage1 = os.path.join(CHECKPOINT_DIR, f'stage1_aug_seed_{seed}.pth')
    path_stage2 = os.path.join(CHECKPOINT_DIR, f'stage2_canon_seed_{seed}.pth')
    
    # === STAGE 1 ===
    if args.start_stage <= 1:
        dset_train_aug = NMRSpectrumT5Dataset(DATA_DIR, tokenizer, MAX_SMILES_LEN, mode='train')
        dset_val = NMRSpectrumT5Dataset(DATA_DIR, tokenizer, MAX_SMILES_LEN, mode='canonical')
        loader_train_1 = DataLoader(Subset(dset_train_aug, split['train']), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
        loader_val_1 = DataLoader(Subset(dset_val, split['val']), batch_size=BATCH_SIZE, shuffle=False)
        
        run_training_stage("Stage 1 (Augmentation)", model, loader_train_1, loader_val_1, 1e-4, MAX_EPOCHS_STAGE1, PATIENCE, path_stage1, criterion, device)
    
    # === STAGE 2 ===
    if args.start_stage <= 2:
        load_path = args.resume_path if args.resume_path else path_stage1
        if args.start_stage == 2:
            if os.path.exists(load_path):
                print(f"Loading weights from: {load_path}")
                model.load_state_dict(torch.load(load_path))
            else:
                print(f"Error: Checkpoint {load_path} not found."); return

        dset_train_canon = NMRSpectrumT5Dataset(DATA_DIR, tokenizer, MAX_SMILES_LEN, mode='canonical')
        dset_val = NMRSpectrumT5Dataset(DATA_DIR, tokenizer, MAX_SMILES_LEN, mode='canonical')
        loader_train_2 = DataLoader(Subset(dset_train_canon, split['train']), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
        loader_val_2 = DataLoader(Subset(dset_val, split['val']), batch_size=BATCH_SIZE, shuffle=False)
        
        run_training_stage("Stage 2 (Canonical)", model, loader_train_2, loader_val_2, 1e-5, MAX_EPOCHS_STAGE2, PATIENCE, path_stage2, criterion, device)
        
        # Eval
        dset_test = NMRSpectrumT5Dataset(DATA_DIR, tokenizer, MAX_SMILES_LEN, mode='canonical')
        loader_test = DataLoader(Subset(dset_test, split['test']), batch_size=EVAL_BATCH_SIZE, shuffle=False)
        model.load_state_dict(torch.load(path_stage2))
        evaluate_with_reranking(model, loader_test, tokenizer, device, k=TOP_K_SAMPLES, label="Final")

# --- Eval Only ---
def evaluate_only(seed, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    dset = NMRSpectrumT5Dataset(DATA_DIR, tokenizer, MAX_SMILES_LEN, mode='canonical')
    with open(os.path.join(DATA_DIR, 'split_indices.p'), 'rb') as f: split = pickle.load(f)
    loader = DataLoader(Subset(dset, split['test']), batch_size=EVAL_BATCH_SIZE, shuffle=False)
    
    model = ChemT5MultitaskModel(t5_model_name=MODEL_NAME, d_model=D_MODEL).to(device)
    
    if args.resume_path:
        ckpt_path = args.resume_path
    elif os.path.exists(os.path.join(CHECKPOINT_DIR, f'stage2_canon_seed_{seed}.pth')):
        ckpt_path = os.path.join(CHECKPOINT_DIR, f'stage2_canon_seed_{seed}.pth')
    else:
        ckpt_path = os.path.join(CHECKPOINT_DIR, f'stage1_aug_seed_{seed}.pth')
    
    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path))
        evaluate_with_reranking(model, loader, tokenizer, device, k=TOP_K_SAMPLES, label="Eval Only")
    else:
        print(f"Error: No checkpoint found.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="train_eval", choices=["train", "eval", "train_eval"])
    parser.add_argument("--start_stage", type=int, default=1, choices=[1, 2])
    parser.add_argument("--resume_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(LOG_DIR, f"log_final_eval_{timestamp}.txt")
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    sys.stdout = Logger(log_filename)
    print(f"=== Final Eval Run | Seed={args.seed} ===")
    
    if args.mode in ["train", "train_eval"]:
        train_two_stage(args.seed, args)
    elif args.mode == "eval":
        evaluate_only(args.seed, args)

if __name__ == '__main__':
    main()