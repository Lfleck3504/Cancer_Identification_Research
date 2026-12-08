"""Three-class MRI research prototype. Run this file directly in PyCharm.
Requires: pip install torch torchvision pillow numpy matplotlib scikit-learn
Validation is stratified by image label. If patient IDs are available, use a
patient-grouped split instead so scans from one patient never cross splits.
"""
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)

# SETTINGS: keep the existing path until you actually move the dataset.
DATASET_PATH = r"C:\Users\lflec\PycharmProjects\School\.venv\Scripts\MengiomaData"
IMAGE_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 16
LEARNING_RATE = 0.001
NUM_POOLS = 7
# Set True to compare depths; select the winner by validation loss only.
COMPARE_DEPTHS = False
POOL_OPTIONS = [3, 4, 5, 6, 7]
VALIDATION_FRACTION = 0.20  # fraction of Training; Testing stays separate
SEED = 42
EARLY_STOPPING_PATIENCE = 5  # None disables early stopping
MENINGIOMA_THRESHOLD = 0.70  # separate exploratory flag, NOT the class prediction
SHOW_PLOTS = True
OUTPUT_ROOT = Path(__file__).resolve().parent / "capstone_results"
CLASS_NAMES = ["non_tumor", "meningioma", "other_tumor"]
CLASS_IDS = list(range(len(CLASS_NAMES)))


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Reproducibility is best effort across hardware and library versions.


def discover_samples(split):
    root = Path(DATASET_PATH) / split
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder missing: {root}. Check DATASET_PATH.")
    labels = {"notumor": 0, "nontumor": 0, "meningioma": 1,
              "glioma": 2, "pituitary": 2, "othertumor": 2}
    samples = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        name = folder.name.lower().replace("_", "").replace(" ", "").replace("-", "")
        if name not in labels:
            print(f"Skipping unrecognized class folder: {folder}")
            continue
        samples.extend((str(p), labels[name]) for p in sorted(folder.iterdir())
                       if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not samples:
        raise ValueError(f"No supported images found in {root}")
    if set(label for _, label in samples) != set(CLASS_IDS):
        raise ValueError(f"{split} must contain all three mapped classes.")
    return samples


class BrainMRIDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        return self.transform(image), label


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=3, num_pools=7, input_size=128):
        super().__init__()
        channels = [32, 64, 128, 256, 512, 1024, 2048, 4096]
        if not isinstance(num_pools, int) or not 1 <= num_pools <= len(channels):
            raise ValueError("NUM_POOLS must be an integer from 1 to 8.")
        final_size = input_size // (2 ** num_pools)
        if final_size < 1:
            raise ValueError("Too many pooling layers for IMAGE_SIZE.")
        layers, in_channels = [], 3
        for out_channels in channels[:num_pools]:
            layers.extend([nn.Conv2d(in_channels, out_channels, 3, padding=1),
                           nn.LeakyReLU(0.01), nn.MaxPool2d(2)])
            in_channels = out_channels
        self.conv_layers = nn.Sequential(*layers)
        self.fc_layers = nn.Sequential(
            nn.Flatten(), nn.Linear(in_channels * final_size * final_size, 128),
            nn.LeakyReLU(0.01), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.fc_layers(self.conv_layers(x))  # logits for CrossEntropyLoss


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    totalLoss = 0.0
    correct = 0
    count = 0

    with torch.set_grad_enabled(training):
        for batchIndex, (images, labels) in enumerate(loader):
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            size = labels.size(0)
            totalLoss += loss.item() * size
            correct += (logits.argmax(1) == labels).sum().item()
            count += size

            if batchIndex == 0 or (batchIndex + 1) % 10 == 0:
                print(
                    f"{'Training' if training else 'Validation'} "
                    f"Batch {batchIndex + 1}/{len(loader)} | "
                    f"Loss: {totalLoss / count:.4f} | "
                    f"Accuracy: {correct / count:.4f}",
                    flush=True
                )

    return totalLoss / count, correct / count

def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def plot_history(history, path, pools):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot([r["epoch"] for r in history], [r[f"train_{metric}"] for r in history], label="Training")
        ax.plot([r["epoch"] for r in history], [r[f"validation_{metric}"] for r in history], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=metric.title())
        ax.legend()
        ax.grid(alpha=0.25)
    fig.suptitle(f"Learning curves — {pools} pooling layers")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    if not SHOW_PLOTS:
        plt.close(fig)


def main():
    if IMAGE_SIZE < 1 or BATCH_SIZE < 1 or EPOCHS < 1 or LEARNING_RATE <= 0:
        raise ValueError("Image size, batch size, epochs and learning rate must be positive.")
    if not 0 < VALIDATION_FRACTION < 1:
        raise ValueError("VALIDATION_FRACTION must be between 0 and 1.")
    if EARLY_STOPPING_PATIENCE is not None and EARLY_STOPPING_PATIENCE < 1:
        raise ValueError("Early stopping patience must be positive or None.")
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10), transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor()])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor()])
    original_training = discover_samples("Training")
    test_samples = discover_samples("Testing")
    indices = np.arange(len(original_training))
    train_indices, val_indices = train_test_split(
        indices, test_size=VALIDATION_FRACTION, random_state=SEED,
        stratify=[label for _, label in original_training])
    training = [original_training[i] for i in sorted(train_indices)]
    validation = [original_training[i] for i in sorted(val_indices)]
    datasets = {"training": BrainMRIDataset(training, train_transform),
                "validation": BrainMRIDataset(validation, eval_transform),
                "testing": BrainMRIDataset(test_samples, eval_transform)}
    depths = POOL_OPTIONS if COMPARE_DEPTHS else [NUM_POOLS]
    if not depths or len(set(depths)) != len(depths):
        raise ValueError("POOL_OPTIONS must be nonempty and contain no duplicates.")
    config = dict(dataset_path=DATASET_PATH, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
                  epochs=EPOCHS, learning_rate=LEARNING_RATE, pooling_depths=depths,
                  validation_fraction=VALIDATION_FRACTION, seed=SEED,
                  patience=EARLY_STOPPING_PATIENCE, class_names=CLASS_NAMES,
                  device=str(device), torch_version=str(torch.__version__),
                  meningioma_threshold=MENINGIOMA_THRESHOLD)
    save_json(run_dir / "configuration.json", config)
    print(json.dumps(config, indent=2))
    total = sum(len(d) for d in datasets.values())
    for name, ds in datasets.items():
        counts = np.bincount([label for _, label in ds.samples], minlength=3)
        print(f"{name.title()} images: {len(ds)} ({100 * len(ds) / total:.2f}%), class counts: {counts.tolist()}")
    with (run_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image_path", "label", "class_name"])
        for name, ds in datasets.items():
            writer.writerows((name, p, label, CLASS_NAMES[label]) for p, label in ds.samples)
    criterion = nn.CrossEntropyLoss()
    results = []
    for pools in depths:
        seed_everything()
        folder = run_dir / f"pools_{pools}"
        folder.mkdir()
        model = SimpleCNN(len(CLASS_NAMES), pools, IMAGE_SIZE).to(device)
        print(f"\nPooling layers: {pools}; parameters: {sum(p.numel() for p in model.parameters()):,}")
        generator = torch.Generator().manual_seed(SEED)
        train_loader = DataLoader(datasets["training"], batch_size=BATCH_SIZE,
                                  shuffle=True, generator=generator, num_workers=0)
        val_loader = DataLoader(datasets["validation"], batch_size=BATCH_SIZE, num_workers=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        best_loss, best_epoch, stale, history = float("inf"), 0, 0, []
        checkpoint = folder / "best_model.pt"
        for epoch in range(1, EPOCHS + 1):
            train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
            if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                raise RuntimeError("Non-finite loss encountered; check images and learning rate.")
            row = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                       validation_loss=val_loss, validation_accuracy=val_acc)
            history.append(row)
            save_json(folder / "history.json", history)
            print(f"Epoch {epoch}/{EPOCHS}: train loss={train_loss:.4f}, accuracy={train_acc:.4f}; validation loss={val_loss:.4f}, accuracy={val_acc:.4f}")
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                torch.save(dict(model_state_dict=model.state_dict(), epoch=epoch,
                                validation_loss=val_loss, num_pools=pools,
                                configuration=config), checkpoint)
            else:
                stale += 1
            if EARLY_STOPPING_PATIENCE is not None and stale >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping; best epoch: {best_epoch}")
                break
        plot_history(history, folder / "learning_curves.png", pools)
        results.append(dict(num_pools=pools, best_epoch=best_epoch,
                            validation_loss=best_loss, checkpoint=str(checkpoint)))
        del optimizer, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    save_json(run_dir / "depth_comparison.json", results)
    winner = min(results, key=lambda r: r["validation_loss"])
    print(f"\nSelected {winner['num_pools']} pools by validation loss. Evaluating Testing once.")
    model = SimpleCNN(len(CLASS_NAMES), winner["num_pools"], IMAGE_SIZE).to(device)
    state = torch.load(winner["checkpoint"], map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    test_loader = DataLoader(datasets["testing"], batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    all_labels, all_predictions, all_probabilities = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            all_predictions.extend(logits.argmax(1).cpu().tolist())
            all_labels.extend(labels.tolist())
            all_probabilities.extend(torch.softmax(logits, 1).cpu().tolist())
    metrics = dict(accuracy=accuracy_score(all_labels, all_predictions),
                   precision_weighted=precision_score(all_labels, all_predictions, average="weighted", zero_division=0),
                   recall_weighted=recall_score(all_labels, all_predictions, average="weighted", zero_division=0),
                   f1_weighted=f1_score(all_labels, all_predictions, average="weighted", zero_division=0),
                   f1_macro=f1_score(all_labels, all_predictions, average="macro", zero_division=0))
    report = classification_report(all_labels, all_predictions, labels=CLASS_IDS,
                                   target_names=CLASS_NAMES, zero_division=0)
    report_dict = classification_report(all_labels, all_predictions, labels=CLASS_IDS,
                                        target_names=CLASS_NAMES, zero_division=0, output_dict=True)
    save_json(run_dir / "test_metrics.json", dict(selected_model=winner, metrics=metrics, classification_report=report_dict))
    text = "Final test results\n" + json.dumps(metrics, indent=2) + "\n\n" + report
    print(text)
    (run_dir / "results.txt").write_text(text, encoding="utf-8")
    with (run_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "true_class", "predicted_class", *[f"prob_{c}" for c in CLASS_NAMES], "meningioma_above_threshold"])
        for (path, _), label, prediction, probs in zip(test_samples, all_labels, all_predictions, all_probabilities):
            writer.writerow([path, CLASS_NAMES[label], CLASS_NAMES[prediction], *probs,
                             probs[1] > MENINGIOMA_THRESHOLD])
    # Softmax scores are model probabilities, not calibrated clinical confidence.
    # Choose any future decision threshold using validation, never Testing.
    cm = confusion_matrix(all_labels, all_predictions, labels=CLASS_IDS)
    np.savetxt(run_dir / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Test confusion matrix — {winner['num_pools']} pools")
    fig.tight_layout()
    fig.savefig(run_dir / "confusion_matrix.png", dpi=200)
    print(f"\nSaved results to: {run_dir}")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
