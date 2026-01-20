import torch
import torchvision
import torchvision.transforms as transforms
from models.vit_pruned import PrunedViT
from tqdm import tqdm

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ---------- Correct CIFAR-100 TEST TRANSFORM ----------
    transform_test = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])

    testset = torchvision.datasets.CIFAR100(
        root="./data",
        train=False,
        download=True,
        transform=transform_test
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=128,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # ---------- Load model EXACTLY as trained ----------
    model = PrunedViT(
        num_classes=100,
        keep_ratio=0.85
    ).to(device)

    checkpoint = torch.load(
        "best_model.pth",
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint)
    model.eval()

    # ---------- Evaluation ----------
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in tqdm(testloader):
            imgs = imgs.to(device)
            labels = labels.to(device)

            logits, _ = model(imgs)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100.0 * correct / total
    print(f"\n Test Accuracy: {acc:.2f}%")

if __name__ == "__main__":
    main()
