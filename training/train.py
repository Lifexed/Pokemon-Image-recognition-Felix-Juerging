"""
Zweiphasiges Fine-Tuning (Head -> Backbone) von MobileNetV2 + ONNX-Export.

    python train.py --phase head       # Phase 1: nur Classifier-Head
    python train.py --phase finetune   # Phase 2: Backbone aufgetaut
    Optionen: --epochs N, --export-only, --no-copy

Ausgabe: models/pokemon_classifier.onnx, label_map.json, best_*.pth
         (ONNX + Label-Map werden nach resources kopiert)
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import onnx
import onnxruntime

# Konfiguration
DATA_DIR    = Path(__file__).parent / "data" / "PokemonData"
MODEL_DIR   = Path(__file__).parent / "models"
LABELS_FILE = Path(__file__).parent.parent / "src/main/resources/labels/gen1_labels.txt"
RESOURCES_MODEL_DIR = Path(__file__).parent.parent / "src/main/resources/models"

INPUT_SIZE   = 224
BATCH_SIZE   = 32
VAL_SPLIT    = 0.2
SEED         = 42           # fester Split in beiden Phasen

# Phase 1 — Head-Warmup (Backbone eingefroren)
EPOCHS_HEAD     = 8
LR_HEAD_WARMUP  = 1e-3

# Phase 2 — Fine-Tuning (Backbone aufgetaut)
EPOCHS_FINETUNE = 20
LR_HEAD         = 1e-4
LR_BACKBONE     = 1e-5      # 10x kleiner -> kein Catastrophic Forgetting

# ImageNet-Norm (MobileNetV2-Vortraining)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser(description="Pokemon Gen 1 Training (zweiphasig)")
    p.add_argument("--phase", choices=["head", "finetune"], default="head",
                   help="head = nur Head; finetune = Backbone aufgetaut (lädt best_head.pth)")
    p.add_argument("--epochs", type=int, default=None, help="Epochenzahl überschreiben")
    p.add_argument("--no-copy", action="store_true", help="nicht nach resources kopieren")
    p.add_argument("--export-only", action="store_true",
                   help="kein Training: Checkpoint der Phase laden und nur exportieren")
    return p.parse_args()


def load_gen1_labels(path: Path) -> set[str]:
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def build_folder_to_label_map(data_dir: Path, gen1_labels: set[str]) -> dict[str, str]:
    # Ordnernamen == offizielle Labels -> direkte 1:1-Zuordnung
    return {
        folder.name: folder.name
        for folder in data_dir.iterdir()
        if folder.is_dir() and folder.name in gen1_labels
    }


class RemappedDataset(Dataset):
    # filtert Indizes + remappt Klassenindizes auf 0-basiert (sonst CUDA-Assertion)
    def __init__(self, base_dataset, indices: list[int], old_to_new: dict[int, int]):
        self.base    = base_dataset
        self.indices = indices
        self.old_to_new = old_to_new

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, old_label = self.base[self.indices[idx]]
        new_label = self.old_to_new[old_label]
        return img, new_label


def build_model(num_classes: int, device):
    # MobileNetV2 (ImageNet) + frischer Head
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model.to(device)


def set_backbone_frozen(model, frozen: bool):
    for p in model.features.parameters():
        p.requires_grad = not frozen


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


def run_training(model, train_loader, val_loader, criterion, optimizer,
                 scheduler, epochs, ckpt_path, device):
    # Schleife; speichert bestes Modell, gibt beste Val-Acc zurück
    best_val_acc = 0.0

    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | "
          f"{'Val Loss':>8} | {'Val Acc':>7} | {'LR':>9}")
    print("-" * 68)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = eval_epoch (model, val_loader,   criterion,            device)
        scheduler.step()
        elapsed = time.time() - t0

        lr = optimizer.param_groups[-1]["lr"]
        marker = " ← best" if val_acc > best_val_acc else ""
        print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.1%} | "
              f"{val_loss:>8.4f} | {val_acc:>6.1%} | {lr:>9.2e}{marker}  [{elapsed:.0f}s]")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

    return best_val_acc


def export_onnx(model, num_classes: int, output_path: Path, device):
    model.eval()
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)

    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = onnxruntime.InferenceSession(str(output_path), providers=providers)
    out = sess.run(None, {"input": dummy.cpu().numpy()})
    assert out[0].shape == (1, num_classes), "ONNX-Ausgabeform unerwartet"

    print(f"\n  ONNX-Modell validiert: {output_path}")
    print(f"  Providers: {sess.get_providers()}")


def copy_to_resources(onnx_path: Path, label_map_path: Path):
    RESOURCES_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path,      RESOURCES_MODEL_DIR / "pokemon_classifier.onnx")
    shutil.copy2(label_map_path, RESOURCES_MODEL_DIR / "label_map.json")
    print(f"  → kopiert nach: {RESOURCES_MODEL_DIR}")


def main():
    args = parse_args()
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  Pokemon Gen 1 Recognizer — Training")
    print(f"  Phase  : {args.phase.upper()}")
    print(f"  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"{'='*60}\n")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Labels + Ordner-Mapping
    gen1_labels   = load_gen1_labels(LABELS_FILE)
    folder_map    = build_folder_to_label_map(DATA_DIR, gen1_labels)
    valid_folders = set(folder_map.keys())

    print(f"  Gen-1-Labels in labels.txt   : {len(gen1_labels)}")
    print(f"  Ordner im Dataset gefunden   : {len(folder_map)}")
    missing = gen1_labels - set(folder_map.values())
    if missing:
        print(f"  Fehlende Klassen (kein Daten): {sorted(missing)}")

    # 2. Dataset + Augmentierung
    train_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE + 32, INPUT_SIZE + 32)),
        transforms.RandomCrop(INPUT_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.1),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    full_dataset = datasets.ImageFolder(str(DATA_DIR), transform=train_tf)
    val_dataset  = datasets.ImageFolder(str(DATA_DIR), transform=val_tf)

    all_indices = [
        i for i, (_, cls_idx) in enumerate(full_dataset.samples)
        if full_dataset.classes[cls_idx] in valid_folders
    ]

    orig_class_ids = sorted({full_dataset.samples[i][1] for i in all_indices})
    old_to_new     = {old: new for new, old in enumerate(orig_class_ids)}
    unique_classes = [full_dataset.classes[i] for i in orig_class_ids]
    num_classes    = len(unique_classes)
    label_names    = [folder_map[cls] for cls in unique_classes]

    print(f"  Trainingsklassen             : {num_classes}")
    print(f"  Bilder gesamt (gefiltert)    : {len(all_indices)}\n")

    # 3. Train/Val-Split (deterministisch)
    targets = [full_dataset.samples[i][1] for i in all_indices]
    train_idx, val_idx = train_test_split(
        range(len(all_indices)), test_size=VAL_SPLIT,
        stratify=targets, random_state=SEED
    )
    train_indices = [all_indices[i] for i in train_idx]
    val_indices   = [all_indices[i] for i in val_idx]

    train_set = RemappedDataset(full_dataset, train_indices, old_to_new)
    val_set   = RemappedDataset(val_dataset,  val_indices,   old_to_new)

    # num_workers=0 auf Windows (Deadlock-Bug)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)

    print(f"  Trainingsbilder : {len(train_set)}")
    print(f"  Validierbilder  : {len(val_set)}\n")

    # 4. Modell + Checkpoint-Pfad
    model = build_model(num_classes, device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    ckpt_path = MODEL_DIR / ("best_head.pth" if args.phase == "head" else "best_finetune.pth")

    # 5. Training (oder nur Export)
    if args.export_only:
        if not ckpt_path.exists():
            print(f"  FEHLER: {ckpt_path} nicht gefunden — erst trainieren "
                  f"(python train.py --phase {args.phase}).")
            return
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        best_val_acc = None
        print(f"  Export-Only: Checkpoint geladen ({ckpt_path.name}), Training übersprungen\n")
    else:
        if args.phase == "head":
            set_backbone_frozen(model, True)
            epochs    = args.epochs or EPOCHS_HEAD
            optimizer = optim.Adam(model.classifier.parameters(), lr=LR_HEAD_WARMUP)
            print(f"  Phase 1 — Head-Warmup: Backbone EINGEFROREN, {epochs} Epochen\n")
        else:  # finetune
            head_ckpt = MODEL_DIR / "best_head.pth"
            if head_ckpt.exists():
                model.load_state_dict(torch.load(head_ckpt, map_location=device))
                print("  Head-Checkpoint geladen — fahre mit Backbone-Fine-Tuning fort")
            else:
                print("  WARNUNG: kein best_head.pth gefunden → Fine-Tuning startet "
                      "mit zufälligem Head (führe besser zuerst --phase head aus)")
            set_backbone_frozen(model, False)
            epochs    = args.epochs or EPOCHS_FINETUNE
            optimizer = optim.Adam([
                {"params": model.features.parameters(),   "lr": LR_BACKBONE},
                {"params": model.classifier.parameters(), "lr": LR_HEAD},
            ])
            print(f"  Phase 2 — Fine-Tuning: Backbone AUFGETAUT, {epochs} Epochen\n")

        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        best_val_acc = run_training(model, train_loader, val_loader, criterion,
                                    optimizer, scheduler, epochs, ckpt_path, device)
        print(f"\n  Beste Val-Accuracy ({args.phase}): {best_val_acc:.1%}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

    print(f"  Checkpoint: {ckpt_path}\n")

    # 6. ONNX-Export
    onnx_path = MODEL_DIR / "pokemon_classifier.onnx"
    export_onnx(model, num_classes, onnx_path, device)

    # 7. Label-Map (Index -> Name)
    label_map = {str(i): label_names[i] for i in range(num_classes)}
    label_map_path = MODEL_DIR / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)
    print(f"  Label-Map gespeichert: {label_map_path}")

    # 8. nach resources kopieren
    if not args.no_copy:
        copy_to_resources(onnx_path, label_map_path)

    # 9. Zusammenfassung
    print(f"\n{'='*60}")
    print(f"  Phase '{args.phase}' abgeschlossen!")
    print(f"  Klassen      : {num_classes}")
    if best_val_acc is not None:
        print(f"  Val-Accuracy : {best_val_acc:.1%}")
    if args.phase == "head":
        print(f"\n  Nächste Schritte:")
        print(f"  1) Testen : mvn compile exec:java   (im Projekt-Hauptverzeichnis)")
        print(f"  2) Phase 2: python train.py --phase finetune")
    else:
        print(f"\n  Nächster Schritt:")
        print(f"  → Erneut testen: mvn compile exec:java")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
