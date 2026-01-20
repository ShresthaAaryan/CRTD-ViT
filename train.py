import yaml
import torch
import torchvision
import torchvision.transforms as T
from torchvision.transforms import RandAugment
from tqdm import tqdm
from torch.amp import autocast, GradScaler

from models.cnn_teacher import CNNTeacher
from models.vit_pruned import PrunedViT
from utils.losses import distillation_loss


def validate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            logits, _ = model(imgs)
            preds = logits.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


def main():
    # --------------------------------------------------
    # Load config
    # --------------------------------------------------
    with open("configs/cifar100.yaml") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    use_amp = device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    # --------------------------------------------------
    # Data transforms (strong ViT augmentation)
    # --------------------------------------------------
    train_transform = T.Compose([
        T.Resize(224),
        T.RandomResizedCrop(224, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        RandAugment(num_ops=2, magnitude=9),
        T.ToTensor(),
        T.Normalize(
            mean=(0.5071, 0.4867, 0.4408),
            std=(0.2675, 0.2565, 0.2761)
        )
    ])

    val_transform = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(
            mean=(0.5071, 0.4867, 0.4408),
            std=(0.2675, 0.2565, 0.2761)
        )
    ])

    # --------------------------------------------------
    # Dataset & split
    # --------------------------------------------------
    full_train = torchvision.datasets.CIFAR100(
        root="./data",
        train=True,
        download=True,
        transform=train_transform
    )

    val_size = int(cfg["dataset"]["val_split"] * len(full_train))
    train_size = len(full_train) - val_size

    train_set, val_set = torch.utils.data.random_split(
        full_train, [train_size, val_size]
    )

    # override transform for validation set
    val_set.dataset.transform = val_transform

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=cfg["dataset"]["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=cfg["dataset"]["batch_size"],
        shuffle=False,
        num_workers=0
    )

    # --------------------------------------------------
    # Models
    # --------------------------------------------------
    teacher = CNNTeacher().to(device)
    student = PrunedViT(
        keep_ratio=cfg["training"]["keep_ratio"],
        num_classes=cfg["dataset"]["num_classes"]
    ).to(device)

    for p in teacher.parameters():
        p.requires_grad = False

    # Freeze patch embedding initially (important)
    for p in student.vit.patch_embed.parameters():
        p.requires_grad = False

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"]
    )

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------
    best_acc = 0.0
    best_epoch = 0

    epochs = cfg["training"]["epochs"]

    for epoch in range(epochs):
        student.train()
        total_loss = 0.0

        # Unfreeze patch embedding after 5 epochs
        if epoch == 5:
            for p in student.vit.patch_embed.parameters():
                p.requires_grad = True
            print("Unfroze ViT patch embedding")

        for imgs, labels in tqdm(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.no_grad():
                cnn_fmap, cnn_feat = teacher(imgs)

            with autocast(device_type="cuda", enabled=use_amp):
                logits, cls_feat = student(imgs, cnn_fmap)
                loss = distillation_loss(
                    student_feat=cls_feat,
                    teacher_feat=cnn_feat,
                    logits=logits,
                    labels=labels,
                    alpha=cfg["training"]["alpha_kd"]
                )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_acc = validate(student, val_loader, device)

        print(
            f"Epoch {epoch+1}: "
            f"Loss={avg_loss:.4f}, "
            f"Val Acc={val_acc:.2f}%"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            torch.save(student.state_dict(), "best_model.pth")
            print(
                f"New best model at epoch {best_epoch} "
                f"(Val Acc={best_acc:.2f}%)"
            )

    print(
        f"Training complete. Best Val Acc={best_acc:.2f}% "
        f"at epoch {best_epoch}"
    )


if __name__ == "__main__":
    main()
