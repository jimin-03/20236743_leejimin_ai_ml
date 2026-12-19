
from pathlib import Path
import json
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR = ROOT / "results"

sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import split_video_paths   # template split function (unchanged)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# [E1] split the videos with several seeds (template split = seed 42 = E0).
# These 5 seeds put every video into validation exactly once.
SPLIT_SEEDS = [42, 0, 8, 12, 18]
EXP_NAME = "E3"     # final model (best mean macro F1, smallest std over the 5 splits)
TEMPLATE_SEED = 42

MODEL = "mlp"       # [E5] "mlp" = provided baseline MLP (E0~E4), "lstm" = Week 10 LSTM
LSTM_HIDDEN = 64


# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionLSTM(nn.Module):
    """[E5] LSTM (Week 10). Input (B, 30, F): reads the 30 frames in order.
    The last hidden state h_n summarizes the whole window -> one Linear layer -> class scores.
    (Same use as nn.RNN in Week 9: output, h_n = rnn(x); last_hidden = h_n[-1])"""
    def __init__(self, n_features=99, hidden_size=LSTM_HIDDEN, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        output, (h_n, c_n) = self.lstm(x)
        return self.fc(h_n[-1])


def build_model(X_train, num_classes):
    """[E5] MODEL decides which classifier is used."""
    if MODEL == "lstm":
        return ActionLSTM(n_features=X_train.shape[2], num_classes=num_classes)
    return ActionMLP(input_size=X_train.shape[1] * X_train.shape[2],   # 30*99 or 30*198 [E4]
                     num_classes=num_classes)


def split_by_seed(videos, class_names, vid, seed):
    """[E1] Same as the template p2 split, but with any seed.
    Returns window indices (train, val) in the same order the template appends them."""
    rng = np.random.default_rng(seed)
    train_ids, val_ids = [], []
    for c in class_names:
        ids = [v["id"] for v in sorted(videos, key=lambda v: v["order"]) if v["class"] == c]
        tr, va = split_video_paths(ids, rng)
        train_ids += tr
        val_ids += va
    to_idx = lambda ids: np.concatenate([np.where(vid == v)[0] for v in ids])
    return to_idx(train_ids), to_idx(val_ids), val_ids


def train_one_split(X_train, y_train, X_val, y_val, num_classes, device, save_path=None):
    """Template training loop (unchanged). Returns best val acc, best epoch,
    the train acc at that epoch and the validation predictions of the best model."""
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create model (MLP or LSTM, see MODEL)
    model = build_model(X_train, num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_state, best_epoch, best_train_acc = None, 0, 0.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch, best_train_acc = epoch + 1, train_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

            if save_path is not None:
                torch.save(
                    model.state_dict(),
                    save_path
                )

    # predictions of the best epoch's model (for F1 / confusion matrix)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_val, dtype=torch.float32).to(device))
        y_pred = logits.argmax(dim=1).cpu().numpy()

    return best_val_acc, best_epoch, best_train_acc, y_pred


def save_confusion_matrix(y_true, y_pred, class_names, path, title):
    """Week 14: confusion matrix."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    ids = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print("Saved:", path)


def main():
    from sklearn.metrics import f1_score, classification_report

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    RESULT_DIR.mkdir(exist_ok=True)

    # Load dataset: every window + its video id (made by p2)
    d = np.load(DATA_DIR / "windows.npz")
    X_all, y_all, vid = d["X"], d["y"], d["video"]
    with open(DATA_DIR / "videos.json", encoding="utf-8") as f:
        videos = json.load(f)
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [name for name, i in sorted(labels.items(), key=lambda kv: kv[1])]
    ids = list(range(len(class_names)))

    results = []
    all_true, all_pred = [], []

    for seed in SPLIT_SEEDS:
        tr, va, val_ids = split_by_seed(videos, class_names, vid, seed)
        X_train, y_train = X_all[tr], y_all[tr]
        X_val, y_val = X_all[va], y_all[va]

        if seed == TEMPLATE_SEED:
            # check: the seed-42 split is exactly the template's X_train / X_val (p2)
            assert np.array_equal(X_train, np.load(DATA_DIR / "X_train.npy"))
            assert np.array_equal(X_val, np.load(DATA_DIR / "X_val.npy"))

        print(f"\n===== split seed {seed} | val videos: "
              f"{[videos[v]['name'][:15] for v in val_ids]} =====")
        print(f"X_train {X_train.shape} | X_val {X_val.shape}")

        torch.manual_seed(seed)   # template: torch.manual_seed(42)
        save_path = MODEL_DIR / f"best_{MODEL}.pth" if seed == TEMPLATE_SEED else None
        best_val_acc, best_epoch, train_acc, y_pred = train_one_split(
            X_train, y_train, X_val, y_val, len(class_names), device, save_path)

        macro_f1 = f1_score(y_val, y_pred, labels=ids, average="macro", zero_division=0)
        results.append({"seed": seed, "val_acc": best_val_acc, "macro_f1": macro_f1,
                        "train_acc": train_acc, "best_epoch": best_epoch})
        all_true += y_val.tolist()
        all_pred += y_pred.tolist()
        print(f"Best validation accuracy: {best_val_acc:.3f} (epoch {best_epoch}) "
              f"| macro F1: {macro_f1:.3f}")

        if seed == TEMPLATE_SEED and EXP_NAME == "E1":
            # E0 = the template split alone
            print("\n[E0] template split (seed 42)")
            print(classification_report(y_val, y_pred, labels=ids, target_names=class_names,
                                        digits=3, zero_division=0))
            save_confusion_matrix(y_val, y_pred, class_names,
                                  RESULT_DIR / "E0_confusion_matrix.png",
                                  "E0 baseline (validation, seed 42)")

    # E1 = mean ± std over the 5 splits
    print(f"\n================ [{EXP_NAME}] 5 splits ================")
    for r in results:
        print(f"  seed {r['seed']:2d} | val acc {r['val_acc']:.3f} | macro F1 {r['macro_f1']:.3f} "
              f"| train acc {r['train_acc']:.3f} | best epoch {r['best_epoch']}")
    for key in ["val_acc", "macro_f1", "train_acc"]:
        v = np.array([r[key] for r in results])
        print(f"  {key:9s} mean {v.mean():.3f} ± {v.std():.3f}")
    print(classification_report(all_true, all_pred, labels=ids, target_names=class_names,
                                digits=3, zero_division=0))
    save_confusion_matrix(all_true, all_pred, class_names,
                          RESULT_DIR / f"{EXP_NAME}_confusion_matrix.png",
                          f"{EXP_NAME} (validation, 5 splits summed)")
    with open(RESULT_DIR / f"{EXP_NAME}_result.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nModel saved (template split, seed 42): {MODEL_DIR / f'best_{MODEL}.pth'}")


if __name__ == "__main__":
    main()
