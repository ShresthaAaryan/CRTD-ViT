import matplotlib.pyplot as plt

def extract_last_attention(vit, x):
    attn = None

    def hook(_, __, output):
        nonlocal attn
        attn = output[1]

    h = vit.blocks[-1].attn.register_forward_hook(hook)
    vit(x)
    h.remove()
    return attn

def save_attention(attn, path):
    attn = attn.mean(dim=1)[0, 0, 1:]
    size = int(attn.shape[0] ** 0.5)
    attn = attn.reshape(size, size).cpu().numpy()

    plt.imshow(attn, cmap="jet")
    plt.axis("off")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
