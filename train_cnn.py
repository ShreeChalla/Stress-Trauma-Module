
"""
train_cnn.py
============
Train a neural network on 10 extracted audio features
for Stress / No-Stress classification.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
COMBINED_DIR = DATA_DIR / "combined"
MODEL_DIR = COMBINED_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 12

NUM_FEATURES = 10
NUM_CLASSES = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT = MODEL_DIR / "best_stress_model.pt"

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print(f"[INFO] Using device: {DEVICE}")


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data(name):
    path = COMBINED_DIR / name

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    arr = np.load(path)

    print(
        f"[INFO] {name}: "
        f"shape={arr.shape}, dtype={arr.dtype}"
    )

    return arr


print("\n[INFO] Loading dataset...")

X_train = load_data("X_train.npy")
X_val = load_data("X_val.npy")
X_test = load_data("X_test.npy")

y_train = load_data("y_train.npy")
y_val = load_data("y_val.npy")
y_test = load_data("y_test.npy")


# ============================================================
# 3. VALIDATE DATA
# ============================================================

for name, X, y in [
    ("Train", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Test", X_test, y_test)
]:

    if X.ndim != 2 or X.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"{name}: Expected (samples, 10), got {X.shape}"
        )

    if len(X) != len(y):
        raise ValueError(
            f"{name}: Number of features and labels do not match"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            f"{name}: Features contain NaN or infinite values"
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            f"{name}: Labels must be 0 or 1"
        )

print("\n[INFO] Dataset validation successful.")

print(f"Training samples:   {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Testing samples:    {len(X_test)}")

print("\n[INFO] Training class distribution:")
print("No-stress (0):", np.sum(y_train == 0))
print("Stress (1):   ", np.sum(y_train == 1))


# ============================================================
# 4. NORMALIZE FEATURES
# ============================================================

# Calculate mean and standard deviation using TRAINING data only.

feature_mean = X_train.mean(axis=0)
feature_std = X_train.std(axis=0)

# Avoid division by zero for constant features.
feature_std[feature_std == 0] = 1.0

X_train = (X_train - feature_mean) / feature_std
X_val = (X_val - feature_mean) / feature_std
X_test = (X_test - feature_mean) / feature_std

print("\n[INFO] Feature normalization completed.")


# ============================================================
# 5. CONVERT TO PYTORCH TENSORS
# ============================================================

def create_dataset(X, y):

    X_tensor = torch.tensor(
        X, dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y, dtype=torch.long
    )

    return TensorDataset(X_tensor, y_tensor)


train_ds = create_dataset(X_train, y_train)
val_ds = create_dataset(X_val, y_val)
test_ds = create_dataset(X_test, y_test)


train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 6. BUILD NEURAL NETWORK
# ============================================================

class StressMLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(NUM_FEATURES, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),

            nn.Linear(32, NUM_CLASSES)

        )

    def forward(self, x):

        return self.network(x)


model = StressMLP().to(DEVICE)

print("\n[INFO] Model created successfully.")

print(
    "[INFO] Trainable parameters:",
    sum(p.numel() for p in model.parameters()
        if p.requires_grad)
)


# ============================================================
# 7. LOSS, OPTIMIZER AND SCHEDULER
# ============================================================

class_counts = np.bincount(
    y_train.astype(int),
    minlength=NUM_CLASSES
)

if np.any(class_counts == 0):
    raise ValueError(
        "Training data must contain both classes (0 and 1)."
    )

class_weights = len(y_train) / (
    NUM_CLASSES * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=4
)


# ============================================================
# 8. TRAINING AND EVALUATION FUNCTION
# ============================================================

def run_epoch(loader, training=False):

    model.train() if training else model.eval()

    total_loss = 0.0
    all_preds = []
    all_targets = []

    for data, target in loader:

        data = data.to(DEVICE)
        target = target.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            logits = model(data)

            loss = criterion(logits, target)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(data)

        predictions = logits.argmax(dim=1)

        all_preds.extend(predictions.cpu().tolist())
        all_targets.extend(target.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)

    accuracy = np.mean(
        np.array(all_preds) == np.array(all_targets)
    )

    macro_f1 = f1_score(
        all_targets,
        all_preds,
        average="macro",
        zero_division=0
    )

    return avg_loss, accuracy, macro_f1


# ============================================================
# 9. MAIN TRAINING LOOP
# ============================================================

def main():

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0

    print("\n" + "=" * 60)
    print("STARTING STRESS CLASSIFICATION TRAINING")
    print("=" * 60)

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_acc, train_f1 = run_epoch(
            train_loader,
            training=True
        )

        val_loss, val_acc, val_f1 = run_epoch(
            val_loader,
            training=False
        )

        scheduler.step(val_f1)

        print(f"\nEpoch [{epoch}/{EPOCHS}]")

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Accuracy: {train_acc * 100:.2f}% | "
            f"F1: {train_f1:.4f}"
        )

        print(
            f"Val Loss:   {val_loss:.4f} | "
            f"Accuracy: {val_acc * 100:.2f}% | "
            f"F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            best_epoch = epoch
            no_improve = 0

            torch.save({

                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_f1": best_val_f1,
                "feature_mean": feature_mean,
                "feature_std": feature_std

            }, CHECKPOINT)

            print("[INFO] Best model checkpoint saved.")

        else:

            no_improve += 1

            print(
                f"[INFO] No improvement: "
                f"{no_improve}/{PATIENCE}"
            )

        if no_improve >= PATIENCE:

            print("\n[INFO] Early stopping triggered.")
            break

    # ========================================================
    # 10. LOAD BEST MODEL
    # ========================================================

    print("\n[INFO] Loading best model...")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        f"[INFO] Best epoch: {best_epoch}"
    )

    print(
        f"[INFO] Best validation F1: {best_val_f1:.4f}"
    )

    # ========================================================
    # 11. TEST EVALUATION
    # ========================================================

    test_loss, test_acc, test_f1 = run_epoch(
        test_loader,
        training=False
    )

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Macro-F1: {test_f1:.4f}")

    all_preds = []
    all_targets = []

    with torch.no_grad():

        for data, target in test_loader:

            data = data.to(DEVICE)

            predictions = model(data).argmax(dim=1)

            all_preds.extend(predictions.cpu().tolist())
            all_targets.extend(target.tolist())

    print("\nClassification Report:")

    print(
        classification_report(
            all_targets,
            all_preds,
            labels=[0, 1],
            target_names=["No-Stress", "Stress"],
            zero_division=0
        )
    )

    # ========================================================
    # 12. SAVE FINAL MODEL AND METADATA
    # ========================================================

    model_path = MODEL_DIR / "stress_mlp.pt"

    torch.save(
        model.state_dict(),
        model_path
    )

    metadata = {

        "model_type": "MLP",
        "num_features": NUM_FEATURES,
        "num_classes": NUM_CLASSES,
        "hidden_layers": [64, 32],
        "dropout": [0.3, 0.2],
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "best_epoch": best_epoch,
        "best_val_f1": float(best_val_f1),
        "test_accuracy": float(test_acc),
        "test_f1": float(test_f1),
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist()
    }

    meta_path = MODEL_DIR / "mlp_model_metadata.json"

    meta_path.write_text(
        json.dumps(metadata, indent=2)
    )

    print("\n[INFO] Training completed successfully.")

    print(f"[INFO] Model saved: {model_path}")
    print(f"[INFO] Metadata saved: {meta_path}")


# ============================================================
# 13. RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
