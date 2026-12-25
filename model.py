"""Modèle CNN et fonctions partagées entre le notebook et la démo webcam."""
import string

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Sign Language MNIST : étiquettes 0 à 24 pour A à Y, sans J (9) ni Z (25), qui demandent un mouvement
LABELS = [c for c in string.ascii_uppercase if c not in "JZ"]          # 24 lettres
RAW_TO_IDX = {ord(c) - ord("A"): i for i, c in enumerate(LABELS)}      # étiquette du dataset -> indice 0..23


class LetterCNN(nn.Module):
    """3 blocs convolution + normalisation + pooling, puis 2 couches denses."""

    def __init__(self, n_classes=24, drop=0.4):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))  # 28 -> 14 -> 7 -> 3
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(64 * 3 * 3, 256), nn.ReLU(),
                                  nn.Dropout(drop), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def preprocess(gray28):
    """Image (28, 28) uint8 en niveaux de gris -> tenseur (1, 1, 28, 28) dans [0, 1]."""
    return torch.from_numpy(np.asarray(gray28, np.float32) / 255.0)[None, None]


def augment(x):
    """Augmentation sur un batch (B, 1, 28, 28) :
    miroir (main gauche), rotation ±10°, zoom ±10 %, décalage ±2 px, luminosité, flou et bruit gaussien."""
    B = x.shape[0]
    flip = torch.rand(B) < 0.5
    x = torch.where(flip[:, None, None, None], torch.flip(x, [3]), x)
    ang = (torch.rand(B) - 0.5) * 2 * np.deg2rad(10)
    sc = 1 + (torch.rand(B) - 0.5) * 0.2
    tx, ty = [(torch.rand(B) - 0.5) * 2 * (2 / 14) for _ in range(2)]
    theta = torch.stack([torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
                         torch.stack([torch.sin(ang) / sc, torch.cos(ang) / sc, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = x * (0.8 + 0.4 * torch.rand(B, 1, 1, 1)) + (torch.rand(B, 1, 1, 1) - 0.5) * 0.2
    blur = torch.rand(B) < 0.2
    x = torch.where(blur[:, None, None, None], F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1), x)
    x = x + torch.randn_like(x) * torch.rand(B, 1, 1, 1) * 0.15
    return x.clamp(0, 1)


def perturb(X, kind, seed=1):
    """Perturbations du test de robustesse (plus fortes que l'augmentation, sauf miroir et bruit)."""
    g = torch.Generator().manual_seed(seed)
    B = len(X)

    def affine(deg=0.0, shift=0.0, scale=1.0):
        a = torch.full((B,), np.deg2rad(deg)) * torch.sign(torch.rand(B, generator=g) - 0.5)
        th = torch.stack([torch.stack([torch.cos(a) / scale, -torch.sin(a) / scale, torch.full((B,), shift)], 1),
                          torch.stack([torch.sin(a) / scale, torch.cos(a) / scale, torch.full((B,), shift)], 1)], 1)
        return F.grid_sample(X, F.affine_grid(th, X.shape, align_corners=False), padding_mode="border",
                             align_corners=False)

    if kind == "rotation_20deg":
        return affine(deg=20)
    if kind == "decalage_4px":
        return affine(shift=4 / 14)
    if kind == "zoom_0.8":
        return affine(scale=0.8)
    if kind == "flou":
        return F.avg_pool2d(F.pad(X, (1, 1, 1, 1), mode="replicate"), 3, 1)
    if kind == "bruit_gaussien_0.1":
        return (X + 0.1 * torch.randn(X.shape, generator=g)).clamp(0, 1)
    if kind == "miroir_main_gauche":
        return torch.flip(X, [3])
    return X


def gradcam(model, x, cls=None):
    """Carte Grad-CAM (28, 28) : zones de l'image qui ont le plus pesé dans la décision."""
    model.eval()
    f = model.features
    h = f[1](f[0](x))
    b3 = f[2]
    for layer in list(b3)[:-1]:          # dernier bloc sans le pooling : activations 7 x 7
        h = layer(h)
    h.retain_grad()
    out = model.head(b3[-1](h))
    cls = int(out.argmax()) if cls is None else cls
    model.zero_grad()
    out[0, cls].backward()
    w = h.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * h).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().numpy(), cls


def load_model(path="models/letter_cnn.pt"):
    ckpt = torch.load(path, map_location="cpu")
    m = LetterCNN(len(ckpt["labels"]))
    m.load_state_dict(ckpt["state_dict"])
    return m.eval(), ckpt["labels"]


@torch.no_grad()
def predict(model, labels, gray28):
    p = torch.softmax(model(preprocess(gray28)), -1)[0]
    i = int(p.argmax())
    return labels[i], float(p[i])
