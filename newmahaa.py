import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.metrics import fbeta_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# GPU Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# -----------------------------
# 1. Load Data
# -----------------------------
try:
    X1 = np.load("embeddings_1.npy")
    with open("icd_codes_1.txt") as f:
        y1 = [line.strip().split(";") for line in f.readlines()]
    print("✅ Data loaded successfully")
except FileNotFoundError as e:
    print(f"❌ Error loading data: {e}")
    print("Please ensure these files exist:")
    print("- embeddings_1.npy")
    print("- icd_codes_1.txt")
    print("- test_data.npy")
    exit(1)

# Build label index
all_codes = sorted(set(c for row in y1 for c in row))
code_to_idx = {c: i for i, c in enumerate(all_codes)}
Y1 = np.zeros((len(y1), len(all_codes)), dtype=int)
for i, row in enumerate(y1):
    for c in row:
        Y1[i, code_to_idx[c]] = 1

print("Data:", X1.shape, Y1.shape)

# -----------------------------
# 2. Torch MLP (Simple)
# -----------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, out_dim)
        )
    def forward(self, x): return self.net(x)

def train_mlp(X_tr, Y_tr, X_val, Y_val, epochs=5, lr=1e-3):
    model = MLP(X_tr.shape[1], Y_tr.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss()

    # GPU-optimized batch size
    batch_size = 256 if device == 'cuda' else 512
    tr_dl = DataLoader(TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                                     torch.tensor(Y_tr, dtype=torch.float32)), batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                      torch.tensor(Y_val, dtype=torch.float32)), batch_size=batch_size*2)

    for e in range(epochs):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward(); opt.step()
    # return validation preds
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in val_dl:
            preds.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    return np.vstack(preds), model

# -----------------------------
# 3. CV + Ensemble
# -----------------------------
mskf = MultilabelStratifiedKFold(n_splits=3, shuffle=True, random_state=42)

oof_preds_mlp = np.zeros_like(Y1, dtype=float)
oof_preds_lr  = np.zeros_like(Y1, dtype=float)

for tr, val in mskf.split(X1, Y1):
    # Logistic Regression baseline
    lr = OneVsRestClassifier(LogisticRegression(max_iter=200))
    lr.fit(X1[tr], Y1[tr])
    oof_preds_lr[val] = lr.predict_proba(X1[val])

    # MLP
    preds_val, _ = train_mlp(X1[tr], Y1[tr], X1[val], Y1[val])
    oof_preds_mlp[val] = preds_val

# Blend
oof_blend = 0.5 * oof_preds_mlp + 0.5 * oof_preds_lr

# -----------------------------
# 4. Threshold tuning
# -----------------------------
def search_best_thresh(y_true, y_prob):
    best_t, best_f2 = 0.5, -1
    for t in np.linspace(0.1, 0.6, 20):
        f2 = fbeta_score(y_true, (y_prob > t).astype(int), beta=2, average="micro")
        if f2 > best_f2: best_t, best_f2 = t, f2
    return best_t, best_f2

best_t, best_f2 = search_best_thresh(Y1, oof_blend)
print("Best threshold:", best_t, "OOF micro-F2:", best_f2)

# -----------------------------
# 5. Final Train on Full Data
# -----------------------------
# Retrain logistic
lr_final = OneVsRestClassifier(LogisticRegression(max_iter=200))
lr_final.fit(X1, Y1)

# Retrain MLP
_, mlp_final = train_mlp(X1, Y1, X1, Y1, epochs=5)

# Predict on test
try:
    X_test = np.load("test_data.npy")
    print("✅ Test data loaded successfully")
except FileNotFoundError as e:
    print(f"❌ Error loading test data: {e}")
    exit(1)

lr_test = lr_final.predict_proba(X_test)
mlp_test = []
test_batch_size = 256 if device == 'cuda' else 512
test_dl = DataLoader(torch.tensor(X_test, dtype=torch.float32), batch_size=test_batch_size)
mlp_final.eval()
with torch.no_grad():
    for xb in test_dl:
        mlp_test.append(torch.sigmoid(mlp_final(xb.to(device))).cpu().numpy())
mlp_test = np.vstack(mlp_test)

test_preds = 0.5 * mlp_test + 0.5 * lr_test
test_bin = (test_preds > best_t).astype(int)

# -----------------------------
# 6. Save Submission
# -----------------------------
print("Generating submission...")
id2code = {i:c for c,i in code_to_idx.items()}
rows = []
for row in test_bin:
    codes = [id2code[i] for i,v in enumerate(row) if v==1]
    rows.append(";".join(codes) if codes else id2code[np.argmax(row)])

# Create submission with proper ID column
submission_df = pd.DataFrame({
    'id': range(1, len(rows) + 1),
    'labels': rows
})
submission_df.to_csv("submission.csv", index=False)

# Statistics
non_empty = len([p for p in rows if p])
avg_preds = np.mean([len(p.split(';')) if p else 0 for p in rows])

print("✅ submission.csv ready 🚀")
print(f"Submission shape: {submission_df.shape}")
print(f"Coverage: {non_empty}/{len(rows)} ({non_empty/len(rows)*100:.1f}%)")
print(f"Average predictions per sample: {avg_preds:.2f}")
print(f"Best threshold: {best_t:.3f}")
print(f"OOF F2 score: {best_f2:.4f}")
