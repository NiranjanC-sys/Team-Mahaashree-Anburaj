# ICD-10 Classification - Python Script
# Converted from Jupyter notebook

import os, random, math
import numpy as np, pandas as pd
from pathlib import Path
from collections import Counter
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import fbeta_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.multioutput import ClassifierChain
import joblib
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from tqdm import tqdm
import lightgbm as lgb
from scipy.optimize import minimize

# Reproducibility
def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
seed_everything(42)

# Paths
INPUT_PATH = Path('/kaggle/input/icd-10-classification')
if not INPUT_PATH.exists():
    INPUT_PATH = Path('.')

# Micro-F2 metric
def micro_f2(y_true, y_pred):
    return fbeta_score(y_true, y_pred, beta=2, average='micro', zero_division=0)

# Focal Loss for handling class imbalance
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# Save/load helpers
def save_pickle(obj, path): joblib.dump(obj, path)
def load_pickle(path): return joblib.load(path)

def read_labels_file(path):
    out=[]
    with open(path, 'r') as f:
        for line in f:
            s=line.strip()
            if s=='': out.append([])
            else: out.append([c for c in s.split(';') if c!=''])
    return out

def train_logistic_ovr(X_tr, Y_tr):
    clf = OneVsRestClassifier(SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-4, max_iter=1000, n_jobs=-1, random_state=42), n_jobs=-1)
    clf.fit(X_tr, Y_tr)
    return clf

class EmbDataset(Dataset):
    def __init__(self, X, Y=None):
        self.X = X.astype('float32')
        self.Y = Y.astype('float32') if Y is not None else None
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        if self.Y is None:
            return self.X[idx], np.zeros(0,dtype=np.float32)
        return self.X[idx], self.Y[idx]

class MLP(nn.Module):
    def __init__(self, in_dim=1024, n_labels=1400, hidden=[2048,1024], p=0.3):
        super().__init__()
        layers=[]
        dim=in_dim
        for h in hidden:
            layers += [nn.Linear(dim,h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p)]
            dim=h
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(dim, n_labels)
    def forward(self, x):
        return self.head(self.encoder(x))

def train_mlp(X_tr, Y_tr, X_val, Y_val, out_model='mlp_best.pth', device=None,
              epochs=15, bs=512, lr=1e-4, hidden=[2048,1024], dropout=0.3, use_focal=True):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    model = MLP(in_dim=X_tr.shape[1], n_labels=Y_tr.shape[1], hidden=hidden, p=dropout).to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    
    # Use focal loss for better handling of class imbalance
    if use_focal:
        loss_fn = FocalLoss(alpha=1, gamma=2)
    else:
        # Calculate class weights for BCE loss
        pos_weight = torch.tensor((Y_tr.shape[0] - Y_tr.sum(axis=0)) / (Y_tr.sum(axis=0) + 1e-6), dtype=torch.float32).to(device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    tr_ds = EmbDataset(X_tr, Y_tr)
    val_ds = EmbDataset(X_val, Y_val)
    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)
    best_score = -1
    for ep in range(1, epochs+1):
        model.train()
        total_loss=0.0
        for xb, yb in tr_dl:
            xb = xb.to(device); yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward(); opt.step()
            total_loss += loss.item()*xb.size(0)
        model.eval()
        preds=[]; targs=[]
        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device)
                logits = model(xb)
                probs = torch.sigmoid(logits).cpu().numpy()
                preds.append(probs)
                targs.append(yb.numpy())
        preds = np.vstack(preds); targs = np.vstack(targs)
        val_bin = (preds>=0.5).astype(int)
        score = micro_f2(targs, val_bin)
        print(f"Epoch {ep} train_loss {total_loss/len(tr_ds):.4f} val_f2@0.5 {score:.4f}")
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), out_model)
    model.load_state_dict(torch.load(out_model))
    return model

def predict_mlp_probs(model, X_in, bs=512, device=None):
    if device is None: 
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Predicting on device: {device}")
    ds = EmbDataset(X_in, None)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    preds=[]
    model.eval()
    with torch.no_grad():
        for xb, _ in dl:
            xb = xb.to(device)
            logits = model(xb)
            preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.vstack(preds)

def tune_thresholds(y_true, y_prob, label_order, start=0.01, stop=0.9, step=0.02):
    n_labels = y_true.shape[1]
    thresholds = np.full(n_labels, 0.5)
    base_preds = (y_prob >= 0.5).astype(int)
    base_score = micro_f2(y_true, base_preds)
    print("Initial micro-F2@0.5", base_score)
    for idx in tqdm(label_order, desc="Tuning labels"):
        best_t = thresholds[idx]
        best_score = base_score
        probs = y_prob[:, idx]
        for t in np.arange(start, stop+1e-9, step):
            tmp = base_preds[:, idx].copy()
            newcol = (probs >= t).astype(int)
            if np.array_equal(tmp, newcol): continue
            base_preds[:, idx] = newcol
            sc = micro_f2(y_true, base_preds)
            if sc > best_score:
                best_score = sc
                best_t = t
        thresholds[idx] = best_t
        base_preds[:, idx] = (y_prob[:, idx] >= best_t).astype(int)
        base_score = best_score
    print("Final micro-F2 after tuning", base_score)
    return thresholds

def ensure_one_label(pred_bin, probs, label_freqs=None):
    """Smarter ensure_one_label that considers label frequencies"""
    for i in range(pred_bin.shape[0]):
        if pred_bin[i].sum() == 0:
            if label_freqs is not None:
                # Weight probabilities by label frequency
                weighted_probs = probs[i] * label_freqs
                j = weighted_probs.argmax()
            else:
                j = probs[i].argmax()
            pred_bin[i, j] = 1
    return pred_bin

def calibrate_probabilities(y_true, y_prob, method='isotonic'):
    """Calibrate probabilities using isotonic regression or Platt scaling"""
    n_labels = y_true.shape[1]
    calibrated_probs = np.zeros_like(y_prob)
    
    for i in tqdm(range(n_labels), desc="Calibrating probabilities"):
        if y_true[:, i].sum() < 5:  # Skip labels with too few positive samples
            calibrated_probs[:, i] = y_prob[:, i]
            continue
            
        if method == 'isotonic':
            calibrator = IsotonicRegression(out_of_bounds='clip')
        else:  # Platt scaling
            calibrator = LogisticRegression()
            
        try:
            calibrator.fit(y_prob[:, i].reshape(-1, 1), y_true[:, i])
            calibrated_probs[:, i] = calibrator.predict_proba(y_prob[:, i].reshape(-1, 1))[:, 1]
        except:
            calibrated_probs[:, i] = y_prob[:, i]
    
    return calibrated_probs

def optimize_ensemble_weights(val_probs_list, y_true, n_trials=100):
    """Optimize ensemble weights using validation predictions"""
    n_models = len(val_probs_list)
    
    def objective(weights):
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize
        ensemble_probs = sum(w * probs for w, probs in zip(weights, val_probs_list))
        pred_bin = (ensemble_probs >= 0.5).astype(int)
        return -micro_f2(y_true, pred_bin)  # Minimize negative F2
    
    # Random search for initial weights
    best_score = -1
    best_weights = np.ones(n_models) / n_models
    
    for _ in range(n_trials):
        weights = np.random.dirichlet(np.ones(n_models))
        score = -objective(weights)
        if score > best_score:
            best_score = score
            best_weights = weights
    
    print(f"Best ensemble weights: {best_weights}")
    print(f"Best validation F2: {best_score:.4f}")
    return best_weights

def main():
    print("Loading embeddings and labels...")
    try:
        X1 = np.load(INPUT_PATH / 'embeddings_1.npy')
        X2 = np.load(INPUT_PATH / 'embeddings_2.npy')
        X = np.vstack([X1, X2])
        labels1 = read_labels_file(INPUT_PATH / 'icd_codes_1.txt')
        labels2 = read_labels_file(INPUT_PATH / 'icd_codes_2.txt')
        labels = labels1 + labels2
        assert X.shape[0] == len(labels), "Embeddings and labels length mismatch!"

        testX = np.load(INPUT_PATH / 'test_data.npy')
        print("Train shape:", X.shape, "Test shape:", testX.shape)
    except FileNotFoundError as e:
        print(f"Error loading data files: {e}")
        print("Please ensure all required files are present:")
        print("- embeddings_1.npy, embeddings_2.npy")
        print("- icd_codes_1.txt, icd_codes_2.txt") 
        print("- test_data.npy")
        return

    # Label frequency analysis
    all_codes = [c for ls in labels for c in ls]
    freq = Counter(all_codes)
    freq_df = pd.DataFrame(freq.items(), columns=['code','count']).sort_values('count', ascending=False).reset_index(drop=True)
    freq_df['rank'] = np.arange(1, len(freq_df)+1)
    freq_df.to_csv('label_frequency.csv', index=False)
    print(freq_df.head())

    # Preprocessing
    mlb = MultiLabelBinarizer(sparse_output=False)
    Y = mlb.fit_transform(labels)
    n_labels = Y.shape[1]
    save_pickle(mlb, 'mlb_classes.joblib')

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    testX_scaled = scaler.transform(testX)
    save_pickle(scaler, 'scaler.joblib')

    # Set up GPU device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*50}")
    print("GPU SETUP")
    print(f"{'='*50}")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        # Clear GPU cache
        torch.cuda.empty_cache()
    else:
        print("CUDA not available, using CPU")
    
    # Full 5-fold Cross-validation
    n_splits = 5
    mskf = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = list(mskf.split(X_scaled, Y))
    
    print(f"\n{'='*50}")
    print("FULL 5-FOLD CROSS-VALIDATION")
    print(f"{'='*50}")
    
    # Initialize OOF predictions
    oof_log_probs = np.zeros_like(Y, dtype=float)
    oof_mlp_probs = np.zeros_like(Y, dtype=float)
    oof_lgb_probs = np.zeros_like(Y, dtype=float)
    
    # Store models for each fold
    log_models = []
    mlp_models = []
    lgb_models_list = []
    
    for fold, (tr_idx, val_idx) in enumerate(folds):
        print(f"\nFold {fold+1}/{n_splits}")
        pos_counts = Y[val_idx].sum(axis=0)
        nonzero = (pos_counts>0).sum()
        print(f"Train {len(tr_idx)} val {len(val_idx)} ; val covers {nonzero}/{n_labels} labels")
        
        X_tr = X_scaled[tr_idx]; Y_tr = Y[tr_idx]
        X_val = X_scaled[val_idx]; Y_val = Y[val_idx]
        
        # Train Logistic OVR
        print("Training Logistic OVR...")
        log_clf = train_logistic_ovr(X_tr, Y_tr)
        log_models.append(log_clf)
        log_val_probs = log_clf.predict_proba(X_val)
        if isinstance(log_val_probs, list):
            log_val_probs = np.vstack([p[:,1] for p in log_val_probs]).T
        oof_log_probs[val_idx] = log_val_probs
        
        # Train MLP with focal loss
        print("Training MLP...")
        # Optimize batch size for RTX 3050 (4GB VRAM)
        batch_size = 256 if torch.cuda.is_available() else 512
        print(f"Using batch size: {batch_size}")
        mlp_model = train_mlp(X_tr, Y_tr, X_val, Y_val, 
                             out_model=f'mlp_fold{fold}.pth', 
                             device=device, epochs=15, bs=batch_size, use_focal=True)
        mlp_models.append(mlp_model)
        mlp_val_probs = predict_mlp_probs(mlp_model, X_val, bs=batch_size, device=device)
        oof_mlp_probs[val_idx] = mlp_val_probs
        
        # Train LightGBM specialists for this fold
        print("Training LightGBM specialists...")
        label_freqs = Y_tr.sum(axis=0)
        label_order = np.argsort(-label_freqs)
        topK = min(500, len(label_order))  # Train more specialists
        top_labels = label_order[:topK]
        
        lgb_models = {}
        for idx in tqdm(top_labels, desc=f'LGB Fold {fold+1}'):
            y_tr_label = Y_tr[:, idx]
            y_val_label = Y_val[:, idx]
            if y_tr_label.sum() < 5:  # Lower threshold for more coverage
                continue
            dtrain = lgb.Dataset(X_tr, y_tr_label)
            dval = lgb.Dataset(X_val, y_val_label, reference=dtrain)
            params = {'objective':'binary','metric':'binary_logloss',
                     'learning_rate':0.05,'num_leaves':127,'verbosity':-1,
                     'class_weight': 'balanced'}
            m = lgb.train(params, dtrain, num_boost_round=1000, 
                         valid_sets=[dtrain,dval], callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
            lgb_models[idx] = m
        
        lgb_models_list.append(lgb_models)
        
        # Generate LGB predictions for this fold
        lgb_val_probs = np.zeros((len(val_idx), n_labels))
        for idx, m in lgb_models.items():
            lgb_val_probs[:, idx] = m.predict(X_val)
        oof_lgb_probs[val_idx] = lgb_val_probs
        
        # Calculate fold performance
        fold_ensemble = 0.4 * log_val_probs + 0.4 * mlp_val_probs + 0.2 * lgb_val_probs
        fold_pred = (fold_ensemble >= 0.5).astype(int)
        fold_f2 = micro_f2(Y_val, fold_pred)
        print(f"Fold {fold+1} F2: {fold_f2:.4f}")
        
        # Clear GPU memory between folds
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print(f"GPU memory cleared. Available: {torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated():.0f} bytes")
    
    # Calculate OOF performance
    print(f"\n{'='*50}")
    print("OUT-OF-FOLD PERFORMANCE")
    print(f"{'='*50}")
    
    # Basic ensemble
    oof_ensemble = 0.4 * oof_log_probs + 0.4 * oof_mlp_probs + 0.2 * oof_lgb_probs
    oof_pred = (oof_ensemble >= 0.5).astype(int)
    oof_f2 = micro_f2(Y, oof_pred)
    print(f"OOF F2 (basic ensemble): {oof_f2:.4f}")
    
    # Optimize ensemble weights
    print("\nOptimizing ensemble weights...")
    val_probs_list = [oof_log_probs, oof_mlp_probs, oof_lgb_probs]
    optimal_weights = optimize_ensemble_weights(val_probs_list, Y, n_trials=200)
    
    # Apply optimal weights
    oof_ensemble_opt = sum(w * probs for w, probs in zip(optimal_weights, val_probs_list))
    oof_pred_opt = (oof_ensemble_opt >= 0.5).astype(int)
    oof_f2_opt = micro_f2(Y, oof_pred_opt)
    print(f"OOF F2 (optimized ensemble): {oof_f2_opt:.4f}")
    
    # Calibrate probabilities
    print("\nCalibrating probabilities...")
    oof_ensemble_cal = calibrate_probabilities(Y, oof_ensemble_opt, method='isotonic')
    oof_pred_cal = (oof_ensemble_cal >= 0.5).astype(int)
    oof_f2_cal = micro_f2(Y, oof_pred_cal)
    print(f"OOF F2 (calibrated): {oof_f2_cal:.4f}")
    
    # Threshold tuning on OOF predictions
    print("\nTuning thresholds on OOF predictions...")
    label_freqs = Y.sum(axis=0)
    label_order = np.argsort(-label_freqs)
    top_labels_for_tuning = label_order[:200]  # Tune more labels
    thresholds = tune_thresholds(Y, oof_ensemble_cal, top_labels_for_tuning, 
                                start=0.1, stop=0.9, step=0.05)
    
    # Apply thresholds
    oof_pred_thresh = (oof_ensemble_cal >= thresholds).astype(int)
    oof_f2_thresh = micro_f2(Y, oof_pred_thresh)
    print(f"OOF F2 (threshold tuned): {oof_f2_thresh:.4f}")
    
    # Smart ensure_one_label with label frequencies
    oof_pred_final = ensure_one_label(oof_pred_thresh.copy(), oof_ensemble_cal, label_freqs)
    oof_f2_final = micro_f2(Y, oof_pred_final)
    print(f"OOF F2 (final): {oof_f2_final:.4f}")
    
    # Generate test predictions
    print(f"\n{'='*50}")
    print("GENERATING TEST PREDICTIONS")
    print(f"{'='*50}")
    
    # Average predictions across folds
    log_test_probs = np.zeros((testX_scaled.shape[0], n_labels))
    mlp_test_probs = np.zeros((testX_scaled.shape[0], n_labels))
    lgb_test_probs = np.zeros((testX_scaled.shape[0], n_labels))
    
    for fold in range(n_splits):
        print(f"Generating predictions for fold {fold+1}...")
        
        # Logistic predictions
        log_clf = log_models[fold]
        log_probs = log_clf.predict_proba(testX_scaled)
        if isinstance(log_probs, list):
            log_probs = np.vstack([p[:,1] for p in log_probs]).T
        log_test_probs += log_probs / n_splits
        
        # MLP predictions
        mlp_model = mlp_models[fold]
        batch_size = 256 if torch.cuda.is_available() else 512
        mlp_probs = predict_mlp_probs(mlp_model, testX_scaled, bs=batch_size, device=device)
        mlp_test_probs += mlp_probs / n_splits
        
        # LightGBM predictions
        lgb_models = lgb_models_list[fold]
        for idx, m in lgb_models.items():
            lgb_test_probs[:, idx] += m.predict(testX_scaled) / n_splits
    
    # Apply optimal ensemble
    test_ensemble = sum(w * probs for w, probs in zip(optimal_weights, 
                                                    [log_test_probs, mlp_test_probs, lgb_test_probs]))
    
    # Apply calibrated probabilities (use OOF calibrators)
    print("Applying probability calibration...")
    test_ensemble_cal = calibrate_probabilities(Y, test_ensemble, method='isotonic')
    
    # Apply thresholds
    test_pred = (test_ensemble_cal >= thresholds).astype(int)
    test_pred = ensure_one_label(test_pred, test_ensemble_cal, label_freqs)
    
    # Generate submission
    inv_map = {i:c for i,c in enumerate(mlb.classes_)}
    rows = []
    for i, v in enumerate(test_pred, start=1):
        labels = [inv_map[j] for j, val in enumerate(v) if val==1]
        labels = sorted(labels)
        rows.append((i, ';'.join(labels)))
    
    sub = pd.DataFrame(rows, columns=['id','labels'])
    sub.to_csv('submission_final.csv', index=False)
    print("Saved submission_final.csv")
    print(f"Submission shape: {sub.shape}")
    print(f"Sample predictions: {sub.head()}")
    
    # Save all artifacts
    save_pickle(thresholds, 'thresholds.joblib')
    save_pickle(optimal_weights, 'optimal_weights.joblib')
    save_pickle(log_models, 'log_models.joblib')
    save_pickle(mlp_models, 'mlp_models.joblib')
    save_pickle(lgb_models_list, 'lgb_models_list.joblib')
    
    # Final GPU cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"\nFinal GPU memory cleanup completed.")
    
    # Final summary
    print(f"\n{'='*50}")
    print("FINAL SUMMARY")
    print(f"{'='*50}")
    print(f"OOF F2 (final): {oof_f2_final:.4f}")
    print(f"Optimal weights: {optimal_weights}")
    print(f"Submission file: submission_final.csv")
    print("All artifacts saved successfully!")

if __name__ == "__main__":
    main()
