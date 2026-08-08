"""
train_action_classifier.py — Exercise classifier training and honest evaluation.
================================================================================

THE BUG THIS SCRIPT WAS WRITTEN TO FIX
──────────────────────────────────────
The previous version split the data with::

    train_test_split(X, y, test_size=0.15, stratify=y)

drawn over *frames*.  Consecutive frames of a video are near-identical,
so nearly every validation frame had a near-duplicate in training.  The
resulting "validation accuracy" measured memorisation, not
generalisation, and would have read in the high 90s for a model that had
learned nothing transferable.  Any reviewer who looked at the split
would have stopped reading there.

This version splits by GROUP (``subject_id``, falling back to
``video_id``), so no frame of a held-out clip is ever seen in training.
Expect the honest number to be substantially lower than the leaked one.
That drop is the point: it is the difference between a real measurement
and an artefact.

Additionally reports what a single number cannot show:
  * per-class precision / recall / F1  (a 6-class mean hides one dead class)
  * a confusion matrix                 (which exercises are confusable)
  * a majority-class baseline          (accuracy is meaningless without it)
  * grouped k-fold cross-validation    (single splits are high-variance
                                        when there are few clips per class)

Run:
    python scripts/train_action_classifier.py
    python scripts/train_action_classifier.py --cv-folds 5
    python scripts/train_action_classifier.py --normalise pose

Outputs:
    models/exercise_classifier.pth       checkpoint + metadata
    results/classifier/metrics.json      full metric set
    results/classifier/report.md         human-readable write-up
    results/classifier/confusion.csv     confusion matrix
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CSV_PATH = PROJECT_ROOT / "datasets" / "pose_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
SAVE_PATH = MODEL_DIR / "exercise_classifier.pth"
RESULTS_DIR = PROJECT_ROOT / "results" / "classifier"

NUM_LANDMARKS = 33
NUM_FEATURES = NUM_LANDMARKS * 3
HIDDEN_DIMS = [256, 128, 64]
DROPOUT = 0.25
BATCH_SIZE = 512
EPOCHS = 120
LR = 1e-3
WEIGHT_DECAY = 1e-4
VAL_FRACTION = 0.20
SEED = 42

META_COLS = {"video_id", "subject_id", "frame_idx", "mean_visibility", "label"}

# Splitting lives in utils.splits so it is unit-testable without torch.
from utils.splits import assert_no_leakage, group_split, grouped_kfold  # noqa: E402


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Model
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class ExerciseClassifier(nn.Module):
    """MLP with BatchNorm + Dropout over per-frame landmark features."""

    def __init__(
        self,
        n_features: int = NUM_FEATURES,
        n_classes: int = 6,
        hidden_dims: list[int] | None = None,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        dims = hidden_dims or HIDDEN_DIMS
        layers: list[nn.Module] = []
        in_dim = n_features
        for h in dims:
            layers.extend([
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_dim = h
        layers.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PoseDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Feature normalisation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def normalise_pose(X: np.ndarray) -> np.ndarray:
    """Translation- and scale-invariant landmark features.

    MediaPipe world landmarks are already roughly hip-centred, but their
    scale still varies with body size.  Without this the classifier can
    key on how tall someone is — which correlates with *who* is in the
    clip, and therefore with the label whenever one person recorded most
    of one exercise.  Dividing by torso length removes that shortcut.
    """
    pts = X.reshape(-1, NUM_LANDMARKS, 3)

    mid_hip = (pts[:, 23] + pts[:, 24]) / 2.0
    mid_shoulder = (pts[:, 11] + pts[:, 12]) / 2.0

    centred = pts - mid_hip[:, None, :]
    torso = np.linalg.norm(mid_shoulder - mid_hip, axis=1)
    torso = np.where(torso < 1e-6, 1.0, torso)

    return (centred / torso[:, None, None]).reshape(len(X), -1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Metrics
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_metrics(cm: np.ndarray, labels: list[str]) -> dict:
    out = {}
    for i, name in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[name] = {
            "support": int(cm[i, :].sum()),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    return out


def macro_f1(per_class: dict) -> float:
    vals = [m["f1"] for m in per_class.values()]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Data loading
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def load_data(csv_path: Path, group_col: str, normalise: str):
    if not csv_path.is_file():
        print(f"[ERROR] Dataset not found: {csv_path}", file=sys.stderr)
        print("        Run scripts/extract_pose_data.py first.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} frames from {csv_path}")

    feature_cols = [c for c in df.columns if c not in META_COLS]
    if len(feature_cols) != NUM_FEATURES:
        print(f"[ERROR] Expected {NUM_FEATURES} feature columns, "
              f"got {len(feature_cols)}", file=sys.stderr)
        sys.exit(1)

    # -- grouping column -------------------------------------------------
    if group_col not in df.columns:
        if "video_id" in df.columns:
            print(f"[WARN] No '{group_col}' column; falling back to 'video_id'.")
            group_col = "video_id"
        else:
            print(
                "\n[FATAL] This CSV has no video_id/subject_id column, so a\n"
                "        leak-free split is impossible. It was produced by an\n"
                "        old version of extract_pose_data.py.\n\n"
                "        Re-run: python scripts/extract_pose_data.py\n\n"
                "        Refusing to train on a split that would report\n"
                "        inflated accuracy.\n",
                file=sys.stderr,
            )
            sys.exit(2)

    groups = df[group_col].astype(str).values
    if group_col == "subject_id" and (df["subject_id"] == df.get("video_id")).all():
        print("[WARN] subject_id == video_id for every row: the split will be\n"
              "       VIDEO-disjoint but not SUBJECT-disjoint. If one person\n"
              "       appears in multiple clips, accuracy remains optimistic.")

    X = df[feature_cols].values.astype(np.float32)
    if normalise == "pose":
        X = normalise_pose(X)
        print("Applied translation/scale normalisation (hip-centred, torso-scaled).")

    raw_labels = df["label"].values
    unique_labels = sorted(set(raw_labels))
    label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
    idx_to_label = {i: lbl for lbl, i in label_to_idx.items()}
    y = np.array([label_to_idx[l] for l in raw_labels], dtype=np.int64)

    print(f"\nClasses ({len(unique_labels)}):")
    for lbl in unique_labels:
        n_frames = int((raw_labels == lbl).sum())
        n_groups = df.loc[df["label"] == lbl, group_col].nunique()
        print(f"  {lbl:<28} {n_frames:>7,} frames  across {n_groups:>3} {group_col}s")
        if n_groups < 2:
            print(f"      [WARN] only {n_groups} {group_col} — this class cannot "
                  f"be evaluated group-disjointly.")

    return X, y, groups, unique_labels, idx_to_label, group_col


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Training
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def train_one(
    X_tr, y_tr, X_va, y_va, n_classes, device, epochs, save_to: Path | None,
    extra_meta: dict | None = None,
):
    """Train one model; return (best_val_acc, best_preds, mean, std)."""
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0) + 1e-8
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std

    train_dl = DataLoader(PoseDataset(X_tr, y_tr), batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=0, drop_last=True)
    val_dl = DataLoader(PoseDataset(X_va, y_va), batch_size=BATCH_SIZE * 2,
                        shuffle=False, num_workers=0)

    model = ExerciseClassifier(NUM_FEATURES, n_classes, HIDDEN_DIMS, DROPOUT).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc, best_preds = 0.0, None

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, correct, total = [], 0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                p = model(xb).argmax(dim=1)
                preds.append(p.cpu().numpy())
                correct += (p == yb).sum().item()
                total += len(yb)

        acc = correct / total if total else 0.0
        if acc > best_acc:
            best_acc = acc
            best_preds = np.concatenate(preds) if preds else np.array([])
            if save_to is not None:
                save_to.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "n_features": NUM_FEATURES,
                    "n_classes": n_classes,
                    "hidden_dims": HIDDEN_DIMS,
                    "dropout": DROPOUT,
                    "norm_mean": mean.tolist(),
                    "norm_std": std.tolist(),
                    "val_accuracy": acc,
                    "epoch": epoch,
                    **(extra_meta or {}),
                }, save_to)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"  epoch {epoch:3d}/{epochs}  val_acc={acc:.4f}"
                  f"{'  <- best' if acc == best_acc else ''}")

    return best_acc, best_preds, mean, std


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the exercise classifier")
    ap.add_argument("--csv", default=str(CSV_PATH))
    ap.add_argument("--group-col", default="subject_id",
                    choices=["subject_id", "video_id"])
    ap.add_argument("--normalise", default="pose", choices=["none", "pose"])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--cv-folds", type=int, default=0,
                    help="Run grouped k-fold CV instead of a single split")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--compare-leaky", action="store_true",
                    help="Also report the OLD random-frame split, to quantify "
                         "how much the leak was inflating accuracy")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    X, y, groups, labels, idx_to_label, group_col = load_data(
        Path(args.csv), args.group_col, args.normalise,
    )
    n_classes = len(labels)

    # -- baseline ------------------------------------------------------
    majority = Counter(y).most_common(1)[0][1] / len(y)
    print(f"\nMajority-class baseline: {majority:.4f}")
    print("(An accuracy near this number means the model learned nothing.)\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"idx_to_label": idx_to_label,
            "label_to_idx": {v: k for k, v in idx_to_label.items()},
            "group_col": group_col, "normalise": args.normalise}

    results: dict = {
        "n_frames": int(len(y)),
        "n_groups": int(len(np.unique(groups))),
        "group_col": group_col,
        "normalise": args.normalise,
        "classes": labels,
        "majority_baseline": round(majority, 4),
    }

    # -- grouped k-fold ------------------------------------------------
    if args.cv_folds > 1:
        print(f"── Grouped {args.cv_folds}-fold cross-validation " + "─" * 20)
        folds = grouped_kfold(groups, args.cv_folds, args.seed)

        accs, f1s = [], []
        for k, fold_groups in enumerate(folds, 1):
            va = np.isin(groups, fold_groups)
            tr = ~va
            if va.sum() == 0 or tr.sum() == 0:
                continue
            print(f"\n Fold {k}/{args.cv_folds}: "
                  f"{tr.sum():,} train / {va.sum():,} val frames")
            acc, preds, _, _ = train_one(
                X[tr], y[tr], X[va], y[va], n_classes, device,
                args.epochs, None,
            )
            cm = confusion_matrix(y[va], preds, n_classes)
            pc = per_class_metrics(cm, labels)
            accs.append(acc)
            f1s.append(macro_f1(pc))
            print(f"  fold acc={acc:.4f}  macro-F1={f1s[-1]:.4f}")

        results["cross_validation"] = {
            "folds": args.cv_folds,
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "accuracy_std": round(float(np.std(accs)), 4),
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
            "macro_f1_std": round(float(np.std(f1s)), 4),
            "per_fold_accuracy": [round(a, 4) for a in accs],
        }
        print(f"\n  CV accuracy: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
        print(f"  CV macro-F1: {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")

    # -- single group-disjoint split -----------------------------------
    print(f"\n── Group-disjoint holdout ({group_col}) " + "─" * 24)
    tr, va, val_groups = group_split(groups, y, VAL_FRACTION, args.seed)
    print(f"Train: {tr.sum():,} frames / {len(np.unique(groups[tr]))} groups")
    print(f"Val:   {va.sum():,} frames / {len(val_groups)} groups")

    assert_no_leakage(groups, tr, va)
    print("Leak check: no group appears in both splits. OK\n")

    acc, preds, mean, std = train_one(
        X[tr], y[tr], X[va], y[va], n_classes, device, args.epochs,
        SAVE_PATH, meta,
    )

    cm = confusion_matrix(y[va], preds, n_classes)
    pc = per_class_metrics(cm, labels)

    results["holdout"] = {
        "accuracy": round(acc, 4),
        "macro_f1": macro_f1(pc),
        "per_class": pc,
        "n_train_frames": int(tr.sum()),
        "n_val_frames": int(va.sum()),
        "n_val_groups": len(val_groups),
    }

    print(f"\nGroup-disjoint accuracy : {acc:.4f}")
    print(f"Macro-F1                : {macro_f1(pc):.4f}")
    print(f"Majority baseline       : {majority:.4f}")

    print("\nPer class:")
    print(f"  {'class':<28} {'prec':>7} {'rec':>7} {'f1':>7} {'n':>7}")
    for name, m in pc.items():
        print(f"  {name:<28} {m['precision']:>7.3f} {m['recall']:>7.3f} "
              f"{m['f1']:>7.3f} {m['support']:>7}")

    # -- optional leaky comparison -------------------------------------
    if args.compare_leaky:
        print("\n── Old random-frame split (LEAKY — for comparison only) ──")
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(y))
        cut = int(len(y) * (1 - VAL_FRACTION))
        tr_l, va_l = idx[:cut], idx[cut:]
        leak_acc, _, _, _ = train_one(
            X[tr_l], y[tr_l], X[va_l], y[va_l], n_classes, device,
            args.epochs, None,
        )
        results["leaky_random_frame_split"] = {
            "accuracy": round(leak_acc, 4),
            "inflation_vs_group_split": round(leak_acc - acc, 4),
            "note": "Reported only to quantify the bias of the old protocol. "
                    "Not a valid measure of generalisation.",
        }
        print(f"\n  Leaky accuracy       : {leak_acc:.4f}")
        print(f"  Group-disjoint       : {acc:.4f}")
        print(f"  Inflation from leak  : {leak_acc - acc:+.4f}")

    # -- write artefacts -----------------------------------------------
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(RESULTS_DIR / "confusion.csv")

    _write_report(RESULTS_DIR / "report.md", results, cm_df)

    print(f"\nCheckpoint : {SAVE_PATH}")
    print(f"Metrics    : {RESULTS_DIR / 'metrics.json'}")
    print(f"Confusion  : {RESULTS_DIR / 'confusion.csv'}")
    print(f"Report     : {RESULTS_DIR / 'report.md'}")


def _write_report(path: Path, r: dict, cm_df: "pd.DataFrame") -> None:
    L = ["# Exercise classifier — evaluation", "",
         f"- Frames: {r['n_frames']:,}",
         f"- Groups ({r['group_col']}): {r['n_groups']}",
         f"- Normalisation: `{r['normalise']}`",
         f"- Classes: {len(r['classes'])}", ""]

    L += ["## Headline", "",
          "| Metric | Value |", "|---|---|",
          f"| Group-disjoint accuracy | {r['holdout']['accuracy']:.4f} |",
          f"| Macro-F1 | {r['holdout']['macro_f1']:.4f} |",
          f"| Majority-class baseline | {r['majority_baseline']:.4f} |", ""]

    if "cross_validation" in r:
        cv = r["cross_validation"]
        L += [f"| Grouped {cv['folds']}-fold accuracy | "
              f"{cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f} |",
              f"| Grouped {cv['folds']}-fold macro-F1 | "
              f"{cv['macro_f1_mean']:.4f} ± {cv['macro_f1_std']:.4f} |", ""]

    if "leaky_random_frame_split" in r:
        lk = r["leaky_random_frame_split"]
        L += ["## Effect of the leak", "",
              "The previous protocol split randomly over frames, so "
              "near-duplicate frames appeared in both sides.", "",
              "| Split | Accuracy |", "|---|---|",
              f"| Random-frame (leaky, old) | {lk['accuracy']:.4f} |",
              f"| Group-disjoint (correct) | {r['holdout']['accuracy']:.4f} |",
              f"| **Inflation** | **{lk['inflation_vs_group_split']:+.4f}** |", ""]

    L += ["## Per-class", "",
          "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for name, m in r["holdout"]["per_class"].items():
        L.append(f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} "
                 f"| {m['f1']:.3f} | {m['support']} |")
    L += ["", "## Confusion matrix", "", "Rows = true, columns = predicted.", "",
          cm_df.to_markdown(), ""]

    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
