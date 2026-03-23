# ================================================================
# SINGLE PERCEPTRON + BACKPROPAGATION
# Dataset: AI Sustainability Score (2,30,000 rows)
# ================================================================
# HOW TO RUN IN VS CODE:
#   1. Place this file inside sustainability_project folder
#   2. Open terminal in VS Code
#   3. Activate venv: venv\Scripts\activate
#   4. Run: python perceptron_backpropagation.py
# ================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
from sklearn.linear_model import LogisticRegression
import os, warnings
warnings.filterwarnings("ignore")

os.makedirs("reports", exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#1a1d27",
    "axes.edgecolor":   "#3a3d4d",
    "axes.labelcolor":  "#e0e0e0",
    "xtick.color":      "#e0e0e0",
    "ytick.color":      "#e0e0e0",
    "text.color":       "#e0e0e0",
    "grid.color":       "#2a2d3d",
    "grid.alpha":       0.4,
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
})

# ================================================================
# STEP 1 — LOAD DATASET
# ================================================================

print("=" * 58)
print("  SINGLE PERCEPTRON + BACKPROPAGATION")
print("  Dataset: AI Sustainability Score (2,30,000 rows)")
print("=" * 58)

df = pd.read_csv("data/sustainability_master_dataset.csv")
print(f"\n  Dataset loaded : {len(df):,} rows x {df.shape[1]} columns")

# ================================================================
# STEP 2 — PREPARE FEATURES AND TARGET
# ================================================================

FEATURES = [
    "carbon_norm",
    "energy_norm",
    "water_norm",
    "transport_norm",
    "waste_norm",
    "lifespan_norm",
    "recycle_norm",
    "material_eco_score",
    "packaging_eco_score",
]

# Binary target:
# 1 = Sustainable or Highly Sustainable
# 0 = Moderate or Unsustainable
df["binary_label"] = df["sustainability_label"].apply(
    lambda x: 1 if x in ["Sustainable", "Highly Sustainable"] else 0
)

print(f"\n  Target classes:")
print(f"    1 (Sustainable)   : {df['binary_label'].sum():,}")
print(f"    0 (Unsustainable) : {(df['binary_label']==0).sum():,}")

X = df[FEATURES].values
y = df["binary_label"].values

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=42, stratify=y_train)

print(f"\n  Train  : {len(X_tr):,}")
print(f"  Val    : {len(X_val):,}")
print(f"  Test   : {len(X_test):,}")
print(f"  Features: {len(FEATURES)}")

# ================================================================
# STEP 3 — SINGLE PERCEPTRON CLASS
# ================================================================

class SinglePerceptron:
    """
    Single Perceptron with Sigmoid + Backpropagation

    Architecture:
        x1..x9 → [Σ weights + bias] → [sigmoid σ] → ŷ

    Forward Pass:
        z  = w1*x1 + w2*x2 + ... + w9*x9 + b
        yhat = 1 / (1 + e^(-z))

    Loss:
        L = -[y*log(yhat) + (1-y)*log(1-yhat)]

    Backpropagation:
        error    = yhat - y
        dL/dw    = error * x
        dL/db    = error

    Weight Update:
        w = w - lr * dL/dw
        b = b - lr * dL/db
    """

    def __init__(self, n_features, learning_rate=0.05,
                 epochs=100, batch_size=256, random_state=42):
        self.lr         = learning_rate
        self.epochs     = epochs
        self.batch_size = batch_size

        np.random.seed(random_state)
        self.W = np.random.randn(n_features) * np.sqrt(2.0 / n_features)
        self.b = 0.0

        self.loss_history     = []
        self.acc_history      = []
        self.val_loss_history = []
        self.val_acc_history  = []
        self.weight_history   = []

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def forward(self, X):
        z    = X @ self.W + self.b
        yhat = self.sigmoid(z)
        return yhat

    def compute_loss(self, y, yhat):
        eps = 1e-9
        return -np.mean(
            y * np.log(yhat + eps) +
            (1 - y) * np.log(1 - yhat + eps)
        )

    def backward(self, X, y, yhat):
        n     = X.shape[0]
        error = yhat - y
        dW    = (X.T @ error) / n
        db    = np.mean(error)
        return dW, db

    def update_weights(self, dW, db):
        self.W -= self.lr * dW
        self.b -= self.lr * db

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        n = X_train.shape[0]
        print(f"\n{'='*58}")
        print(f"  Training   Epochs={self.epochs}  LR={self.lr}  Batch={self.batch_size}")
        print(f"{'='*58}")

        for epoch in range(self.epochs):
            idx       = np.random.permutation(n)
            X_sh, y_sh = X_train[idx], y_train[idx]
            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, n, self.batch_size):
                end      = min(start + self.batch_size, n)
                X_b      = X_sh[start:end]
                y_b      = y_sh[start:end]
                yhat_b   = self.forward(X_b)           # Forward
                loss_b   = self.compute_loss(y_b, yhat_b)
                epoch_loss += loss_b
                n_batches  += 1
                dW, db   = self.backward(X_b, y_b, yhat_b)  # Backward
                self.update_weights(dW, db)            # Update

            avg_loss  = epoch_loss / n_batches
            train_acc = accuracy_score(y_train, self.predict(X_train))
            self.loss_history.append(avg_loss)
            self.acc_history.append(train_acc)

            if X_val is not None:
                vl = self.compute_loss(y_val, self.forward(X_val))
                va = accuracy_score(y_val, self.predict(X_val))
                self.val_loss_history.append(vl)
                self.val_acc_history.append(va)

            if epoch % 10 == 0:
                self.weight_history.append(self.W.copy())

            if epoch % 10 == 0 or epoch == self.epochs - 1:
                vs = ""
                if X_val is not None:
                    vs = (f"  val_loss:{self.val_loss_history[-1]:.4f}"
                          f"  val_acc:{self.val_acc_history[-1]:.4f}")
                print(f"  Epoch {epoch+1:>3}/{self.epochs}"
                      f"  loss:{avg_loss:.4f}  acc:{train_acc:.4f}{vs}")

        print(f"{'='*58}")
        print(f"  Done! Final loss:{self.loss_history[-1]:.4f}"
              f"  acc:{self.acc_history[-1]:.4f}")
        print(f"{'='*58}")
        return self

# ================================================================
# STEP 4 — TRAIN
# ================================================================

model = SinglePerceptron(
    n_features    = len(FEATURES),
    learning_rate = 0.05,
    epochs        = 100,
    batch_size    = 256,
    random_state  = 42
)
model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)

# ================================================================
# STEP 5 — EVALUATE
# ================================================================

y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)
acc     = accuracy_score(y_test, y_pred)
f1      = f1_score(y_test, y_pred, average="weighted")

print(f"\n{'='*58}")
print(f"  TEST RESULTS")
print(f"{'='*58}")
print(f"  Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  F1-Score : {f1:.4f}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Unsustainable/Moderate','Sustainable/HigSus.'])}")

# ================================================================
# STEP 6 — CHART 1: Training Curves
# ================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Perceptron Training — Sustainability Dataset", color="white")

axes[0].plot(model.loss_history,     color="#ff6b6b", lw=2, label="Train Loss")
axes[0].plot(model.val_loss_history, color="#ffa94d", lw=2, linestyle="--", label="Val Loss")
axes[0].set_title("Loss (Binary Cross-Entropy)")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].legend(); axes[0].grid(True)

axes[1].plot(model.acc_history,     color="#00d4aa", lw=2, label="Train Accuracy")
axes[1].plot(model.val_acc_history, color="#74c0fc", lw=2, linestyle="--", label="Val Accuracy")
axes[1].axhline(acc, color="#a9e34b", lw=1.5, linestyle=":", label=f"Test Acc: {acc:.4f}")
axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
axes[1].set_ylim(0, 1); axes[1].legend(); axes[1].grid(True)

plt.tight_layout()
plt.savefig("reports/1_training_curves.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("  Saved: reports/1_training_curves.png")

# ================================================================
# STEP 7 — CHART 2: Confusion Matrix
# ================================================================

cm     = confusion_matrix(y_test, y_pred)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
labels = ["Unsustainable\n/Moderate", "Sustainable\n/Highly Sus."]

fig, ax = plt.subplots(figsize=(7, 6))
fig.suptitle("Confusion Matrix — Perceptron", color="white")
im = ax.imshow(cm_pct, cmap="RdYlGn", vmin=0, vmax=100)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(labels); ax.set_yticklabels(labels)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)",
                ha="center", va="center", fontsize=12,
                color="white" if cm_pct[i,j] < 60 else "black")
plt.colorbar(im, ax=ax, label="%")
plt.tight_layout()
plt.savefig("reports/2_confusion_matrix.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("  Saved: reports/2_confusion_matrix.png")

# ================================================================
# STEP 8 — CHART 3: Learned Weights
# ================================================================

wdf = pd.DataFrame({
    "Feature": FEATURES,
    "Weight":  model.W,
    "AbsW":    np.abs(model.W)
}).sort_values("AbsW", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle("Learned Weights — What the Perceptron Thinks Matters", color="white")
colors = ["#ff6b6b" if w < 0 else "#00d4aa" for w in wdf["Weight"]]
bars   = ax.barh(wdf["Feature"], wdf["Weight"], color=colors, alpha=0.85)
ax.axvline(0, color="white", lw=0.8, linestyle="--", alpha=0.5)
for bar, val in zip(bars, wdf["Weight"]):
    ax.text(val + (0.02 if val >= 0 else -0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center",
            ha="left" if val >= 0 else "right",
            fontsize=9, color="white")
gp = mpatches.Patch(color="#00d4aa", label="Positive → Sustainable")
rp = mpatches.Patch(color="#ff6b6b", label="Negative → Unsustainable")
ax.legend(handles=[gp, rp], fontsize=9)
ax.set_xlabel("Weight"); ax.grid(True, axis="x")
plt.tight_layout()
plt.savefig("reports/3_learned_weights.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("  Saved: reports/3_learned_weights.png")

print(f"\n  Weights ranked by importance:")
print(f"  {'Feature':<25} {'Weight':>10}  Direction")
print(f"  {'-'*50}")
for _, row in wdf.sort_values("AbsW", ascending=False).iterrows():
    d = "Sustainable" if row["Weight"] > 0 else "Unsustainable"
    print(f"  {row['Feature']:<25} {row['Weight']:>+10.4f}  → {d}")

# ================================================================
# STEP 9 — CHART 4: Weight Evolution
# ================================================================

weight_arr  = np.array(model.weight_history)
epoch_snaps = list(range(0, model.epochs, 10))
colors_w    = ["#00d4aa","#7b61ff","#ff6b6b","#ffa94d",
               "#74c0fc","#a9e34b","#f783ac","#e599f7","#63e6be"]

fig, ax = plt.subplots(figsize=(13, 6))
fig.suptitle("Weight Evolution During Backpropagation", color="white")
for i, feat in enumerate(FEATURES):
    ax.plot(epoch_snaps, weight_arr[:, i],
            label=feat, color=colors_w[i], lw=2, marker="o", markersize=4)
ax.axhline(0, color="white", lw=0.5, linestyle="--", alpha=0.3)
ax.set_xlabel("Epoch"); ax.set_ylabel("Weight Value")
ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
ax.grid(True)
plt.tight_layout()
plt.savefig("reports/4_weight_evolution.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("  Saved: reports/4_weight_evolution.png")

# ================================================================
# STEP 10 — BACKPROPAGATION: Step by Step for One Real Sample
# ================================================================

print(f"\n{'='*58}")
print(f"  BACKPROPAGATION — Full Calculation for Sample #0")
print(f"{'='*58}")

xs = X_test[0:1]
yt = y_test[0]

z    = float(xs @ model.W + model.b)
yhat = model.sigmoid(np.array([z]))[0]
L    = model.compute_loss(np.array([yt]), np.array([yhat]))

print(f"\n  INPUTS (scaled):")
for i, feat in enumerate(FEATURES):
    print(f"    x{i+1}={xs[0,i]:+.4f}  w{i+1}={model.W[i]:+.4f}"
          f"  product={xs[0,i]*model.W[i]:+.6f}  [{feat}]")

print(f"\n  FORWARD PASS:")
print(f"    z    = sum(xi*wi) + b = {z:.4f}")
print(f"    yhat = sigmoid({z:.4f}) = {yhat:.4f}")
print(f"    y    = {yt}  ({'Sustainable' if yt==1 else 'Unsustainable'})")
print(f"    Loss = {L:.4f}")

error = yhat - yt
dW    = error * xs[0]
db    = error

print(f"\n  BACKPROPAGATION:")
print(f"    error = yhat - y = {yhat:.4f} - {yt} = {error:.4f}")
print(f"    dL/db = {db:.4f}")
print(f"\n    Gradients:")
for i, feat in enumerate(FEATURES):
    print(f"    dL/dw{i+1} = {error:.4f} x {xs[0,i]:+.4f} = {dW[i]:+.6f}  [{feat}]")

print(f"\n  WEIGHT UPDATE (lr={model.lr}):")
for i, feat in enumerate(FEATURES):
    new_w = model.W[i] - model.lr * dW[i]
    print(f"    w{i+1}: {model.W[i]:+.4f} - {model.lr}*({dW[i]:+.6f}) = {new_w:+.4f}")

correct = (yhat >= 0.5) == bool(yt)
print(f"\n  Prediction : {'Sustainable' if yhat>=0.5 else 'Unsustainable'}")
print(f"  True label : {'Sustainable' if yt==1 else 'Unsustainable'}")
print(f"  Result     : {'CORRECT' if correct else 'WRONG'}")
print(f"{'='*58}")

# ================================================================
# STEP 11 — COMPARE WITH SKLEARN
# ================================================================

skm    = LogisticRegression(max_iter=500, random_state=42)
skm.fit(X_train, y_train)
sk_acc = accuracy_score(y_test, skm.predict(X_test))
sk_f1  = f1_score(y_test, skm.predict(X_test), average="weighted")

print(f"\n{'='*58}")
print(f"  COMPARISON WITH SKLEARN")
print(f"{'='*58}")
print(f"  {'Model':<32} {'Accuracy':>9} {'F1':>8}")
print(f"  {'-'*51}")
print(f"  {'Our Perceptron (NumPy scratch)':<32} {acc:>9.4f} {f1:>8.4f}")
print(f"  {'Sklearn LogisticRegression':<32} {sk_acc:>9.4f} {sk_f1:>8.4f}")
print(f"{'='*58}")
print(f"  Same algorithm — nearly identical results!")

# ================================================================
# STEP 12 — PREDICT ANY CUSTOM PRODUCT
# ================================================================

def predict_product(name, carbon_norm, energy_norm, water_norm,
                    transport_norm, waste_norm, lifespan_norm,
                    recycle_norm, material_eco_score, packaging_eco_score):
    raw  = np.array([[carbon_norm, energy_norm, water_norm,
                      transport_norm, waste_norm, lifespan_norm,
                      recycle_norm, material_eco_score, packaging_eco_score]])
    xs   = scaler.transform(raw)
    prob = model.predict_proba(xs)[0]
    pred = int(prob >= 0.5)
    lbl  = "Sustainable" if pred == 1 else "Unsustainable"
    print(f"\n  {name}")
    print(f"  Probability : {prob:.4f}")
    print(f"  Prediction  : {lbl}")
    print(f"  Confidence  : {max(prob,1-prob)*100:.1f}%")
    contribs = xs[0] * model.W
    for i, feat in enumerate(FEATURES):
        bar = ("+" if contribs[i]>=0 else "-") * int(abs(contribs[i])*12)
        print(f"    {feat:<25} {contribs[i]:+.4f}  {bar}")

print(f"\n{'='*58}")
print(f"  PREDICT YOUR OWN PRODUCTS")
print(f"{'='*58}")

predict_product("Plastic Water Bottle",
    carbon_norm=0.30, energy_norm=0.25, water_norm=0.50,
    transport_norm=0.20, waste_norm=0.30, lifespan_norm=0.05,
    recycle_norm=0.22, material_eco_score=10, packaging_eco_score=8)

predict_product("Bamboo Toothbrush",
    carbon_norm=0.95, energy_norm=0.98, water_norm=0.97,
    transport_norm=0.90, waste_norm=0.99, lifespan_norm=0.20,
    recycle_norm=0.88, material_eco_score=92, packaging_eco_score=75)

predict_product("Reusable Steel Straw",
    carbon_norm=0.80, energy_norm=0.75, water_norm=0.85,
    transport_norm=0.70, waste_norm=0.95, lifespan_norm=0.40,
    recycle_norm=0.80, material_eco_score=60, packaging_eco_score=75)

print(f"\n{'='*58}")
print(f"  ALL DONE!")
print(f"  4 charts saved in reports/ folder")
print(f"{'='*58}")
