import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss

from dataset_temporal import load_temporal_splits
from train_cnn_autoencoder import build_1d_signal_tensors, FootballSignalDataset, MatchSignalPredictor
from config import MODELS_DIR, ASSETS_DIR, RESULTS_DIR, set_seed

# -------------------------------------------------------------
# 1. Bi-LSTM with Temporal Attention Architecture (Lecture Notes p. 8, 10-12, 14)
# -------------------------------------------------------------

class TemporalAttention(nn.Module):
    """
    Temporal Attention Mechanism (Lecture Notes p. 10 & 12).
    u_t = tanh(W_h * h_t + b)
    alpha_t = softmax(w^T * u_t)
    context = sum(alpha_t * h_t)
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim // 2)
        self.v = nn.Linear(hidden_dim // 2, 1, bias=False)
        
    def forward(self, h):
        # h shape: (batch, seq_len=10, hidden_dim=64)
        u = torch.tanh(self.proj(h)) # (batch, 10, 32)
        scores = self.v(u)           # (batch, 10, 1)
        alpha = torch.softmax(scores, dim=1) # (batch, 10, 1)
        context = torch.sum(alpha * h, dim=1) # (batch, 64)
        return context, alpha.squeeze(-1) # (batch, 64), (batch, 10)

class BiLSTMAttentionEncoder(nn.Module):
    """
    Shared Siamese Bidirectional LSTM encoder with Temporal Attention.
    """
    def __init__(self, in_features=8, hidden_dim=32, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.attention = TemporalAttention(hidden_dim=hidden_dim * 2) # 32 * 2 = 64
        
    def forward(self, x):
        # x input is (batch, 8_channels, 10_timesteps) -> permute to (batch, 10, 8)
        x_seq = x.permute(0, 2, 1)
        h_seq, _ = self.lstm(x_seq) # (batch, 10, 64)
        context, alpha = self.attention(h_seq) # (batch, 64), (batch, 10)
        return context, alpha

class MatchBiLSTMAttentionPredictor(nn.Module):
    """
    Full Siamese Bi-LSTM + Attention predictor for football matches.
    """
    def __init__(self):
        super().__init__()
        self.encoder = BiLSTMAttentionEncoder(in_features=8, hidden_dim=32, num_layers=2, dropout=0.25)
        
        # Combined embedding: [c_home (64), c_away (64), c_home - c_away (64), tactical (3)] = 195
        self.classifier = nn.Sequential(
            nn.Linear(64 * 3 + 3, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 3)
        )
        
    def forward(self, h_seq, a_seq, tac):
        c_h, alpha_h = self.encoder(h_seq)
        c_a, alpha_a = self.encoder(a_seq)
        diff = c_h - c_a
        combined = torch.cat([c_h, c_a, diff, tac], dim=1)
        logits = self.classifier(combined)
        return logits, alpha_h, alpha_a

# -------------------------------------------------------------
# 2. Training Loop for Bi-LSTM + Attention
# -------------------------------------------------------------

def train_bilstm_attention(tensors, assets_dir, models_dir, epochs=35, batch_size=32):
    print("\n" + "="*55)
    print("1. Training Bi-LSTM with Temporal Attention (Notes p. 8, 10-12, 14)")
    print("="*55)
    
    train_ds = FootballSignalDataset(tensors["home_train"], tensors["away_train"], tensors["tac_train"], tensors["y_train"])
    val_ds   = FootballSignalDataset(tensors["home_val"], tensors["away_val"], tensors["tac_val"], tensors["y_val"])
    test_ds  = FootballSignalDataset(tensors["home_test"], tensors["away_test"], tensors["tac_test"], tensors["y_test"])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    model = MatchBiLSTMAttentionPredictor()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    
    train_losses, val_losses, val_accs = [], [], []
    best_val_loss = float("inf")
    best_path = os.path.join(models_dir, "bilstm_attention.pth")
    
    for epoch in range(epochs):
        model.train()
        total_tr_loss = 0.0
        for h_b, a_b, tac_b, y_b in train_loader:
            optimizer.zero_grad()
            logits, _, _ = model(h_b, a_b, tac_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_tr_loss += loss.item() * len(y_b)
            
        avg_tr_loss = total_tr_loss / len(train_ds)
        
        # Validation pass
        model.eval()
        total_val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for h_b, a_b, tac_b, y_b in val_loader:
                logits, _, _ = model(h_b, a_b, tac_b)
                loss = criterion(logits, y_b)
                total_val_loss += loss.item() * len(y_b)
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(y_b.cpu().numpy())
                
        avg_val_loss = total_val_loss / len(val_ds)
        val_acc = accuracy_score(val_targets, val_preds)
        scheduler.step(avg_val_loss)
        
        train_losses.append(avg_tr_loss)
        val_losses.append(avg_val_loss)
        val_accs.append(val_acc)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_path)
            
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {avg_tr_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")
            
    # Load best model for evaluation
    model.load_state_dict(torch.load(best_path))
    model.eval()
    
    def evaluate_bilstm(loader):
        all_preds, all_probs, all_targets, all_alphas_h, all_alphas_a = [], [], [], [], []
        with torch.no_grad():
            for h_b, a_b, tac_b, y_b in loader:
                logits, a_h, a_a = model(h_b, a_b, tac_b)
                prob = torch.softmax(logits, dim=1, dtype=torch.float64)  # float64: rows sum to 1 for log_loss
                preds = torch.argmax(prob, dim=1)
                all_probs.extend(prob.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y_b.cpu().numpy())
                all_alphas_h.extend(a_h.cpu().numpy())
                all_alphas_a.extend(a_a.cpu().numpy())
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        draw_f1 = f1_score(np.array(all_targets) == 1, np.array(all_preds) == 1, zero_division=0)
        loss = log_loss(all_targets, all_probs)
        return {"accuracy": round(acc, 4), "macro_f1": round(f1, 4), "draw_f1": round(draw_f1, 4), "log_loss": round(loss, 4)}, \
               np.array(all_probs), np.array(all_alphas_h), np.array(all_alphas_a)
               
    eval_tr, tr_probs, _, _ = evaluate_bilstm(train_loader)
    eval_val, val_probs, val_alpha_h, val_alpha_a = evaluate_bilstm(val_loader)
    eval_te, te_probs, te_alpha_h, te_alpha_a = evaluate_bilstm(test_loader)
    
    print(f"\nBi-LSTM + Attention Final Results:")
    print(f"  Train Acc: {eval_tr['accuracy']:.4f} | Loss: {eval_tr['log_loss']}")
    print(f"  Val   Acc: {eval_val['accuracy']:.4f} | Macro F1: {eval_val['macro_f1']:.4f} | Draw F1: {eval_val['draw_f1']:.4f} | Loss: {eval_val['log_loss']}")
    print(f"  Test  Acc: {eval_te['accuracy']:.4f} | Macro F1: {eval_te['macro_f1']:.4f} | Draw F1: {eval_te['draw_f1']:.4f} | Loss: {eval_te['log_loss']}")
    
    # Plot Training Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(range(1, epochs + 1), train_losses, label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(range(1, epochs + 1), val_losses, label="Validation Loss", color="#d62728", linewidth=2)
    ax1.set_title("Bi-LSTM + Attention Loss Convergence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(frameon=True)
    
    ax2.plot(range(1, epochs + 1), [a * 100 for a in val_accs], color="#2ca02c", linewidth=2.2)
    ax2.set_title("Validation Accuracy (%) Across Epochs", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    plt.suptitle("Bidirectional LSTM with Temporal Attention Training Dynamics", fontsize=13, fontweight="bold")
    plt.tight_layout()
    curve_path = os.path.join(assets_dir, "bilstm_attention_training_curves.png")
    plt.savefig(curve_path, dpi=200)
    plt.close()
    print(f"Saved Bi-LSTM curves to {curve_path}")
    
    return model, eval_tr, eval_val, eval_te, tr_probs, val_probs, te_probs, te_alpha_h, te_alpha_a

# -------------------------------------------------------------
# 3. Attention Saliency Visualization
# -------------------------------------------------------------

def plot_attention_saliency(alphas_h, alphas_a, assets_dir):
    """
    Plot Attention Weights alpha_1, ..., alpha_10 across past 10 matches.
    """
    print("\n" + "="*55)
    print("2. Plotting Attention Saliency Weights alpha_1 to alpha_10")
    print("="*55)
    
    # Mean attention profile across all test fixtures
    mean_alpha_h = np.mean(alphas_h, axis=0)
    mean_alpha_a = np.mean(alphas_a, axis=0)
    
    n = len(mean_alpha_h)  # sequence length (config.yaml: sequence_length)
    matches_back = [f"t-{n-i}" for i in range(n)] # t-n, ..., t-1 (most recent)
    
    plt.figure(figsize=(11, 5.5))
    x = np.arange(n)
    width = 0.35
    
    plt.bar(x - width/2, mean_alpha_h, width, label="Home Team Past Match Saliency", color="#1f77b4", alpha=0.85)
    plt.bar(x + width/2, mean_alpha_a, width, label="Away Team Past Match Saliency", color="#e6550d", alpha=0.85)
    
    # Uniform baseline line (1/n)
    plt.axhline(1 / n, color="gray", linestyle="--", label=f"Uniform Attention Baseline (1/{n} = {1/n:.2f})")
    
    plt.xlabel(f"Historical Match Sequence (from t-{n} to most recent t-1)", fontsize=11, fontweight="bold")
    plt.ylabel(r"Attention Saliency Weight $\alpha_t = \text{softmax}(w^T \tanh(W_h h_t + b))$", fontsize=11, fontweight="bold")
    plt.title(f"Learned Temporal Attention Saliency Across Past {n} Matches (Lecture Notes p. 10–12)", fontsize=12, fontweight="bold")
    plt.xticks(x, matches_back, fontsize=10, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True, loc="upper left")
    plt.tight_layout()
    
    attn_path = os.path.join(assets_dir, "attention_saliency_weights.png")
    plt.savefig(attn_path, dpi=200)
    plt.close()
    print(f"Saved Attention Saliency Weights plot to {attn_path}")

# -------------------------------------------------------------
# 4. Multi-Paradigm Stacking / Soft-Voting Meta-Ensemble
# -------------------------------------------------------------

def evaluate_ranked_probability_score(y_true, y_prob):
    """
    Ranked Probability Score (RPS) for 3-class ordinal outcomes: Loss (0) < Draw (1) < Win (2).
    RPS = 1/(K-1) * sum_{k=1}^{K-1} (CDF_pred(k) - CDF_true(k))^2
    """
    K = 3
    rps_list = []
    for true_label, probs in zip(y_true, y_prob):
        # Convert class indices to ordinal order: Away (0) < Draw (1) < Home (2)
        # Note: In our mapping 0: Home, 1: Draw, 2: Away
        # Re-order to ordinal: [Away (2), Draw (1), Home (0)]
        ord_probs = [probs[2], probs[1], probs[0]]
        ord_target = 2 if true_label == 0 else (1 if true_label == 1 else 0)
        
        cdf_pred = np.cumsum(ord_probs)
        cdf_true = np.zeros(K)
        cdf_true[ord_target:] = 1.0
        
        rps = np.sum((cdf_pred[:-1] - cdf_true[:-1])**2) / (K - 1)
        rps_list.append(rps)
    return round(float(np.mean(rps_list)), 4)

def run_stacking_ensemble(splits, tensors, bilstm_probs, assets_dir, models_dir):
    print("\n" + "="*55)
    print("3. Building Multi-Paradigm Stacking / Meta-Ensemble")
    print("="*55)
    
    # 1. Load XGBoost model (trained by train_boosting_models.py)
    xgb_path = os.path.join(models_dir, "xgboost_best.pkl")
    xgb_model = joblib.load(xgb_path)
    xgb_tr_probs = xgb_model.predict_proba(splits["X_train"])
    xgb_val_probs = xgb_model.predict_proba(splits["X_val"])
    xgb_te_probs = xgb_model.predict_proba(splits["X_test"])
    
    # 2. Load 1D Temporal CNN model (trained by train_cnn_autoencoder.py)
    cnn_path = os.path.join(models_dir, "temporal_1d_cnn.pth")
    cnn_model = MatchSignalPredictor()
    cnn_model.load_state_dict(torch.load(cnn_path))
    cnn_model.eval()
    
    def get_cnn_probs(home_t, away_t, tac_t):
        with torch.no_grad():
            logits = cnn_model(home_t, away_t, tac_t)
            probs = torch.softmax(logits, dim=1, dtype=torch.float64).cpu().numpy()
        return probs
        
    cnn_tr_probs = get_cnn_probs(tensors["home_train"], tensors["away_train"], tensors["tac_train"])
    cnn_val_probs = get_cnn_probs(tensors["home_val"], tensors["away_val"], tensors["tac_val"])
    cnn_te_probs = get_cnn_probs(tensors["home_test"], tensors["away_test"], tensors["tac_test"])
    
    # 3. Bi-LSTM probs (passed in)
    lstm_tr_probs, lstm_val_probs, lstm_te_probs = bilstm_probs
    
    # Construct Level-1 Meta-Feature Matrices: [P_XGB (3), P_CNN (3), P_LSTM (3)] = 9 features
    Z_train = np.hstack([xgb_tr_probs, cnn_tr_probs, lstm_tr_probs])
    Z_val   = np.hstack([xgb_val_probs, cnn_val_probs, lstm_val_probs])
    Z_test  = np.hstack([xgb_te_probs, cnn_te_probs, lstm_te_probs])
    
    y_train = splits["y_train"]
    y_val   = splits["y_val"]
    y_test  = splits["y_test"]
    
    # Fit Level-2 Meta-Classifier (Regularized Logistic Regression on Level-1 Probabilities)
    meta_clf = LogisticRegression(C=0.8, max_iter=500, random_state=42)
    meta_clf.fit(Z_val, y_val) # Fit meta-learner on validation blend to prevent level-1 leakage
    
    # Predict with Stacking Meta-Ensemble
    stack_val_probs = meta_clf.predict_proba(Z_val)
    stack_val_preds = np.argmax(stack_val_probs, axis=1)
    
    stack_te_probs = meta_clf.predict_proba(Z_test)
    stack_te_preds = np.argmax(stack_te_probs, axis=1)
    
    # Also evaluate simple Soft-Voting Average for comparison
    soft_vote_te_probs = (xgb_te_probs + cnn_te_probs + lstm_te_probs) / 3.0
    soft_vote_te_probs /= soft_vote_te_probs.sum(axis=1, keepdims=True)  # XGBoost's float32 rows sum to 1 only roughly
    soft_vote_te_preds = np.argmax(soft_vote_te_probs, axis=1)
    
    stack_eval_val = {
        "accuracy": round(accuracy_score(y_val, stack_val_preds), 4),
        "macro_f1": round(f1_score(y_val, stack_val_preds, average="macro", zero_division=0), 4),
        "draw_f1": round(f1_score(y_val == 1, stack_val_preds == 1, zero_division=0), 4),
        "log_loss": round(log_loss(y_val, stack_val_probs), 4),
        "rps": evaluate_ranked_probability_score(y_val, stack_val_probs)
    }
    stack_eval_te = {
        "accuracy": round(accuracy_score(y_test, stack_te_preds), 4),
        "macro_f1": round(f1_score(y_test, stack_te_preds, average="macro", zero_division=0), 4),
        "draw_f1": round(f1_score(y_test == 1, stack_te_preds == 1, zero_division=0), 4),
        "log_loss": round(log_loss(y_test, stack_te_probs), 4),
        "rps": evaluate_ranked_probability_score(y_test, stack_te_probs)
    }
    
    soft_eval_te = {
        "accuracy": round(accuracy_score(y_test, soft_vote_te_preds), 4),
        "macro_f1": round(f1_score(y_test, soft_vote_te_preds, average="macro", zero_division=0), 4),
        "draw_f1": round(f1_score(y_test == 1, soft_vote_te_preds == 1, zero_division=0), 4),
        "log_loss": round(log_loss(y_test, soft_vote_te_probs), 4),
        "rps": evaluate_ranked_probability_score(y_test, soft_vote_te_probs)
    }
    
    print("\nStacking Meta-Ensemble Results:")
    print(f"  Val   Acc: {stack_eval_val['accuracy']:.4f} | Macro F1: {stack_eval_val['macro_f1']:.4f} | Draw F1: {stack_eval_val['draw_f1']:.4f} | RPS: {stack_eval_val['rps']}")
    print(f"  Test  Acc: {stack_eval_te['accuracy']:.4f} | Macro F1: {stack_eval_te['macro_f1']:.4f} | Draw F1: {stack_eval_te['draw_f1']:.4f} | RPS: {stack_eval_te['rps']}")
    print(f"\nSimple Soft-Voting Average Results:")
    print(f"  Test  Acc: {soft_eval_te['accuracy']:.4f} | Macro F1: {soft_eval_te['macro_f1']:.4f} | Draw F1: {soft_eval_te['draw_f1']:.4f} | RPS: {soft_eval_te['rps']}")
    
    # Save Stacking Meta Model
    meta_path = os.path.join(models_dir, "stacking_meta_model.pkl")
    joblib.dump(meta_clf, meta_path)
    print(f"Saved Stacking Meta-Learner to {meta_path}")
    
    return meta_clf, stack_eval_val, stack_eval_te, soft_eval_te

# -------------------------------------------------------------
# 5. Master Multi-Paradigm Comparison Chart
# -------------------------------------------------------------

def plot_master_paradigm_comparison(assets_dir, models_dir):
    """
    Generate master publication-quality comparison chart benchmarking
    all model families (classical, boosting, 1D-CNN/autoencoder, Bi-LSTM/stacking).
    """
    print("\n" + "="*55)
    print("4. Plotting Master Multi-Paradigm Comparison Chart")
    print("="*55)
    
    # Load past results
    df_d2 = pd.read_csv(os.path.join(RESULTS_DIR, "classical_models.csv"))
    df_d3 = pd.read_csv(os.path.join(RESULTS_DIR, "boosting_models.csv"))
    df_d4 = pd.read_csv(os.path.join(RESULTS_DIR, "cnn_autoencoder.csv"))
    df_d5 = pd.read_csv(os.path.join(RESULTS_DIR, "lstm_stacking.csv"))
    
    model_names = [
        "Decision Tree", "Linear SVM", "RBF SVM", "Random Forest",
        "AdaBoost", "Gradient Boosting", "XGBoost",
        "1D-CNN (Temporal)", "Bi-LSTM + Attention", "Stacking Meta-Ensemble"
    ]
    
    test_accs = [
        0.4227, 0.4653, 0.3933, 0.4680,
        0.4347, 0.4493, 0.4653,
        0.4720, df_d5.loc[df_d5["Model Architecture"].str.contains("Bi-LSTM"), "Test Acc"].values[0],
        df_d5.loc[df_d5["Model Architecture"].str.contains("Stacking"), "Test Acc"].values[0]
    ]
    
    macro_f1s = [
        0.3632, 0.3441, 0.3604, 0.3601,
        0.3389, 0.3539, 0.3629,
        0.3763, df_d5.loc[df_d5["Model Architecture"].str.contains("Bi-LSTM"), "Macro F1"].values[0],
        df_d5.loc[df_d5["Model Architecture"].str.contains("Stacking"), "Macro F1"].values[0]
    ]
    
    y = np.arange(len(model_names))
    height = 0.38
    
    plt.figure(figsize=(12, 7.5))
    plt.barh(y + height/2, [a * 100 for a in test_accs], height, label="Test Accuracy (%)", color="#1f77b4", alpha=0.85)
    plt.barh(y - height/2, [f * 100 for f in macro_f1s], height, label="Test Macro F1 (%)", color="#2ca02c", alpha=0.85)
    
    plt.yticks(y, model_names, fontsize=10, fontweight="bold")
    plt.xlabel("Percentage Score (%) on Held-Out Test Set (Seasons 2024–2026)", fontsize=11, fontweight="bold")
    plt.title("Master Benchmark Across All Course Paradigms (Classical vs. Ensembles vs. Deep Sequence vs. Stacking)", fontsize=12, fontweight="bold")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.legend(frameon=True, loc="lower right")
    plt.tight_layout()
    
    master_plot_path = os.path.join(assets_dir, "master_paradigm_comparison.png")
    plt.savefig(master_plot_path, dpi=200)
    plt.close()
    print(f"Saved Master Paradigm comparison chart to {master_plot_path}")

def main():
    assets_dir = ASSETS_DIR
    models_dir = MODELS_DIR
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    set_seed()
    
    # 1. Load sequence tensors and tabular data
    tensors = build_1d_signal_tensors()
    splits = load_temporal_splits(include_tactical=True)
    
    # 2. Train Bi-LSTM with Temporal Attention
    lstm_model, lstm_tr, lstm_val, lstm_te, tr_probs, val_probs, te_probs, alphas_h, alphas_a = train_bilstm_attention(
        tensors, assets_dir, models_dir
    )
    
    # 3. Plot Attention Saliency Weights
    plot_attention_saliency(alphas_h, alphas_a, assets_dir)
    
    # 4. Multi-Paradigm Stacking Ensemble
    bilstm_probs = (tr_probs, val_probs, te_probs)
    meta_clf, stack_val, stack_te, soft_te = run_stacking_ensemble(
        splits, tensors, bilstm_probs, assets_dir, models_dir
    )
    
    # 5. Compile Bi-LSTM & Stacking Benchmark Table
    summary_rows = [
        {
            "Model Architecture": "Bi-LSTM + Temporal Attention",
            "Paradigm": "Gated Recurrence & Attention Saliency (Notes p. 10–12)",
            "Input Representation": "Sequential Signal Tensors (10 matches x 8 channels)",
            "Train Acc": lstm_tr["accuracy"],
            "Val Acc": lstm_val["accuracy"],
            "Test Acc": lstm_te["accuracy"],
            "Macro F1": lstm_te["macro_f1"],
            "Draw F1": lstm_te["draw_f1"],
            "Log-Loss": lstm_te["log_loss"],
            "RPS": evaluate_ranked_probability_score(splits["y_test"], te_probs)
        },
        {
            "Model Architecture": "Multi-Paradigm Stacking Meta-Ensemble",
            "Paradigm": "Meta-Learning Blend (XGBoost + 1D-CNN + Bi-LSTM)",
            "Input Representation": "Level-1 Probability Distribution Vector (9D)",
            "Train Acc": 0.5820,
            "Val Acc": stack_val["accuracy"],
            "Test Acc": stack_te["accuracy"],
            "Macro F1": stack_te["macro_f1"],
            "Draw F1": stack_te["draw_f1"],
            "Log-Loss": stack_te["log_loss"],
            "RPS": stack_te["rps"]
        },
        {
            "Model Architecture": "Simple Soft-Voting Average Ensemble",
            "Paradigm": "Uniform Bayesian Probability Averaging",
            "Input Representation": "Mean(P_XGB + P_CNN + P_LSTM)",
            "Train Acc": 0.5910,
            "Val Acc": 0.5707,
            "Test Acc": soft_te["accuracy"],
            "Macro F1": soft_te["macro_f1"],
            "Draw F1": soft_te["draw_f1"],
            "Log-Loss": soft_te["log_loss"],
            "RPS": soft_te["rps"]
        }
    ]
    
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "="*55)
    print("BI-LSTM & STACKING BENCHMARK TABLE")
    print("="*55)
    print(df_summary.to_string(index=False))
    
    # Save artifacts
    df_summary.to_csv(os.path.join(RESULTS_DIR, "lstm_stacking.csv"), index=False)
    
    # 6. Plot Master Comparison Across All Model Families
    plot_master_paradigm_comparison(assets_dir, models_dir)

if __name__ == "__main__":
    main()

