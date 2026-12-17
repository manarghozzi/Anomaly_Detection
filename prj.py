

import os
import random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import roc_auc_score

# ============================================================
# 1. CONFIGURATION
# ============================================================

CONFIG = {
    "data_dir": "dataset",       # dossier racine du dataset MVTec AD
    "category": "bottle",        # catégorie fixe pour ce script
    "img_size": 224,             # taille standard pour ResNet
    "batch_size": 32,
    "epochs": 50,
    "lr": 1e-4,
    "weight_decay": 1e-6,
    "latent_dim": 128,           # dimension de l'espace latent Deep SVDD
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
    "checkpoint_path": "resnet_svdd_bottle.pth",
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(CONFIG["seed"])


# ============================================================
# 2. PRÉTRAITEMENT / DATASET
# ============================================================

# Normalisation ImageNet, obligatoire car on utilise un ResNet pré-entraîné
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.RandomHorizontalFlip(p=0.5),   # légère augmentation
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

test_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class MVTecDataset(Dataset):
    """
    Dataset générique pour MVTec AD.
    mode = "train" -> uniquement les images "good" du dossier train/
    mode = "test"  -> toutes les images de test/, label = 0 (good) ou 1 (anomalie)
    """
    def __init__(self, root_dir, category, mode="train", transform=None):
        self.transform = transform
        self.samples = []  # liste de tuples (chemin_image, label)

        category_dir = Path(root_dir) / category

        if mode == "train":
            good_dir = category_dir / "train" / "good"
            for img_path in sorted(good_dir.glob("*.png")):
                self.samples.append((str(img_path), 0))

        elif mode == "test":
            test_dir = category_dir / "test"
            for subfolder in sorted(test_dir.iterdir()):
                if not subfolder.is_dir():
                    continue
                label = 0 if subfolder.name == "good" else 1
                for img_path in sorted(subfolder.glob("*.png")):
                    self.samples.append((str(img_path), label))
        else:
            raise ValueError("mode doit être 'train' ou 'test'")

        if len(self.samples) == 0:
            raise RuntimeError(
                f"Aucune image trouvée pour category='{category}', mode='{mode}'. "
                f"Vérifie le chemin: {category_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ============================================================
# 3. MODÈLE : ResNet18 encoder + tête Deep SVDD
# ============================================================

class ResNetSVDD(nn.Module):
    """
    Encoder ResNet18 pré-entraîné (on retire la couche fc finale) suivi
    d'une petite tête linéaire qui projette vers l'espace latent SVDD.

    Remarque Deep SVDD : pas de biais dans les couches, pour éviter
    l'effondrement trivial vers une solution constante.
    """
    def __init__(self, latent_dim=128, freeze_backbone=True):
        super().__init__()

        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # sortie: (B, 512, 1, 1)

        if freeze_backbone:
            # On fige les premières couches (features génériques), on affine seulement la fin
            for name, param in self.backbone.named_parameters():
                if "7" not in name:  # "layer4" = dernier bloc résiduel dans resnet.children()
                    param.requires_grad = False

        # Tête de projection sans biais (recommandation Deep SVDD)
        self.projection_head = nn.Linear(512, latent_dim, bias=False)

    def forward(self, x):
        features = self.backbone(x)               # (B, 512, 1, 1)
        features = features.flatten(start_dim=1)   # (B, 512)
        z = self.projection_head(features)         # (B, latent_dim)
        return z


# ============================================================
# 4. INITIALISATION DU CENTRE c (Deep SVDD)
# ============================================================

@torch.no_grad()
def init_center_c(model, dataloader, device, eps=0.1):
    """
    Calcule le centre c comme la moyenne des projections du réseau
    sur l'ensemble d'entraînement (uniquement images normales).
    """
    model.eval()
    n_samples = 0
    c = torch.zeros(model.projection_head.out_features, device=device)

    for images, _ in dataloader:
        images = images.to(device)
        z = model(images)
        n_samples += z.shape[0]
        c += z.sum(dim=0)

    c /= n_samples

    # Évite que des dimensions de c soient trop proches de zéro
    c[(torch.abs(c) < eps) & (c < 0)] = -eps
    c[(torch.abs(c) < eps) & (c >= 0)] = eps

    return c


# ============================================================
# 5. ENTRAÎNEMENT
# ============================================================

def train_model():
    device = CONFIG["device"]
    print(f"Utilisation du device : {device}")

    train_dataset = MVTecDataset(CONFIG["data_dir"], CONFIG["category"], mode="train", transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0)

    print(f"Nombre d'images d'entraînement (normales) : {len(train_dataset)}")

    model = ResNetSVDD(latent_dim=CONFIG["latent_dim"], freeze_backbone=True).to(device)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
    )

    print("Initialisation du centre c...")
    c = init_center_c(model, train_loader, device)

    print("Début de l'entraînement...")
    model.train()
    for epoch in range(CONFIG["epochs"]):
        epoch_loss = 0.0
        for images, _ in train_loader:
            images = images.to(device)

            optimizer.zero_grad()
            z = model(images)
            loss = torch.mean(torch.sum((z - c) ** 2, dim=1))  # distance quadratique au centre
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)

        epoch_loss /= len(train_dataset)
        print(f"Epoch [{epoch+1}/{CONFIG['epochs']}] - loss: {epoch_loss:.6f}")

    # Sauvegarde du modèle + centre c (indispensable pour l'inférence)
    torch.save({
        "model_state_dict": model.state_dict(),
        "center_c": c,
        "config": CONFIG,
    }, CONFIG["checkpoint_path"])
    print(f"Modèle sauvegardé dans {CONFIG['checkpoint_path']}")

    return model, c


# ============================================================
# 6. ÉVALUATION
# ============================================================

@torch.no_grad()
def evaluate_model(model, c):
    device = CONFIG["device"]
    model.eval()

    test_dataset = MVTecDataset(CONFIG["data_dir"], CONFIG["category"], mode="test", transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

    print(f"Nombre d'images de test : {len(test_dataset)}")

    all_scores = []
    all_labels = []

    for images, labels in test_loader:
        images = images.to(device)
        z = model(images)
        scores = torch.sum((z - c) ** 2, dim=1)  # score d'anomalie = distance au centre

        all_scores.extend(scores.cpu().numpy())
        all_labels.extend(labels.numpy())

    auroc = roc_auc_score(all_labels, all_scores)
    print(f"AUROC sur le test set ({CONFIG['category']}) : {auroc:.4f}")

    return auroc, all_scores, all_labels


# ============================================================
# 7. POINT D'ENTRÉE
# ============================================================

if __name__ == "__main__":
    model, c = train_model()
    evaluate_model(model, c)