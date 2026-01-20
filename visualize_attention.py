import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

from models.vit_pruned import PrunedViT


class ViTGradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None

        # Hook the output of the last transformer block
        self.model.vit.blocks[-1].register_forward_hook(self.save_activation)
        self.model.vit.blocks[-1].register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, inp, out):
        # out: [B, N, C]
        self.activations = out.detach()

    def save_gradient(self, module, grad_in, grad_out):
        # grad_out[0]: [B, N, C]
        self.gradients = grad_out[0].detach()

    def generate(self):
        """
        Returns patch-level CAM of shape [num_patches]
        """
        # Remove CLS token
        activations = self.activations[:, 1:, :]   # [B, 196, C]
        gradients = self.gradients[:, 1:, :]       # [B, 196, C]

        # Global average pooling over channels
        weights = gradients.mean(dim=2)             # [B, 196]

        # Weighted sum of activations
        cam = (weights.unsqueeze(-1) * activations).sum(dim=2)  # [B, 196]

        cam = torch.relu(cam)
        cam = cam / (cam.max() + 1e-6)

        return cam


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = PrunedViT(num_classes=100, keep_ratio=0.85).to(device)
    model.load_state_dict(
        torch.load("best_model.pth", map_location=device, weights_only=True)
    )
    model.eval()

    cam_extractor = ViTGradCAM(model)

    transform = transforms.Compose([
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
        transform=transform
    )

    img, _ = testset[0]
    img_tensor = img.unsqueeze(0).to(device)

    logits = model(img_tensor)
    pred = logits.argmax(dim=1)

    model.zero_grad()
    logits[0, pred].backward()

    cam = cam_extractor.generate()[0].cpu().numpy()  # [196]

    # Reshape patches → 14×14
    cam = cam.reshape(14, 14)

    plt.figure(figsize=(5, 5))
    plt.imshow(cam, cmap="jet")
    plt.colorbar()
    plt.title("ViT Grad-CAM (Patch Tokens)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("attention_map.png", dpi=300)
    plt.show()

    print("Saved attention map to attention_map.png")


if __name__ == "__main__":
    main()
