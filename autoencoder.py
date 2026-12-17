

import random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import roc_auc_score

# ============================================================
# 1. CONFIGURATION
# ============================================================

CONFIG = {
    "data_dir": "dataset",
    "category": "bottle",
    "img_size": 128,           # plus petit que pour ResNet (128 suffit, entraînement plus rapide)
    "batch_size": 32,
    "epochs": 50,
    "lr": 1e-3,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
    "checkpoint_path": "autoencoder_bottle.pth",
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
# Contrairement au ResNet, l'autoencoder n'est PAS pré-entraîné sur ImageNet
# (on le construit et l'entraîne entièrement à partir de zéro).
# On n'a donc pas besoin de la normalisation ImageNet : on ramène simplement
# les pixels dans l'intervalle [0, 1], ce qui est standard pour ce type de modèle.

train_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),   # convertit l'image en tenseur avec valeurs dans [0, 1]
])

test_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
])


class MVTecDataset(Dataset):
    """
    Identique aux scripts précédents : charge les images normales pour
    l'entraînement, et toutes les images (normales + défectueuses) pour le test.
    """
    def __init__(self, root_dir, category, mode="train", transform=None):
        self.transform = transform
        self.samples = []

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
# 3. MODÈLE : Autoencoder convolutionnel
# ============================================================

class ConvAutoencoder(nn.Module):
    """
    Encoder : compresse progressivement l'image (128x128x3) vers une
              représentation compacte (goulot d'étranglement / "bottleneck").
    Decoder : miroir de l'encoder, reconstruit l'image à partir de cette
              représentation compacte.

    L'idée du "goulot d'étranglement" est cruciale : en forçant l'information
    à passer par un espace réduit, le modèle est obligé d'apprendre les
    caractéristiques essentielles d'une bouteille normale, et ne peut pas
    simplement "recopier" l'image telle quelle.
    """
    def __init__(self):
        super().__init__()

        # ---------- ENCODER ----------
        # Chaque Conv2d avec stride=2 divise la taille de l'image par 2
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),   # 128 -> 64
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 32 -> 16
            nn.ReLU(True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),# 16 -> 8
            nn.ReLU(True),
        )
        # A ce stade : tenseur (B, 256, 8, 8) -> c'est le "goulot d'étranglement"

        # ---------- DECODER ----------
        # ConvTranspose2d fait l'inverse : elle agrandit l'image progressivement
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # 8 -> 16
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 16 -> 32
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 32 -> 64
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),    # 64 -> 128
            nn.Sigmoid(),  # ramène les valeurs de sortie dans [0, 1], comme les pixels d'entrée
        )

    def forward(self, x):
        z = self.encoder(x)          # compression
        reconstruction = self.decoder(z)  # reconstruction
        return reconstruction


# ============================================================
# 4. ENTRAÎNEMENT
# ============================================================

def train_model():
    device = CONFIG["device"]
    print(f"Utilisation du device : {device}")

    train_dataset = MVTecDataset(CONFIG["data_dir"], CONFIG["category"], mode="train", transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0)

    print(f"Nombre d'images d'entraînement (normales) : {len(train_dataset)}")

    model = ConvAutoencoder().to(device)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    criterion = nn.MSELoss()  # erreur quadratique moyenne entre image originale et reconstruite

    print("Début de l'entraînement...")
    model.train()
    for epoch in range(CONFIG["epochs"]):
        epoch_loss = 0.0
        for images, _ in train_loader:
            images = images.to(device)

            optimizer.zero_grad()
            reconstructions = model(images)
            loss = criterion(reconstructions, images)  # compare pixel par pixel
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)

        epoch_loss /= len(train_dataset)
        print(f"Epoch [{epoch+1}/{CONFIG['epochs']}] - loss (MSE): {epoch_loss:.6f}")

    torch.save({
        "model_state_dict": model.state_dict(),
        "config": CONFIG,
    }, CONFIG["checkpoint_path"])
    print(f"Modèle sauvegardé dans {CONFIG['checkpoint_path']}")

    return model


# ============================================================
# 5. ÉVALUATION
# ============================================================

@torch.no_grad()
def evaluate_model(model):
    device = CONFIG["device"]
    model.eval()

    test_dataset = MVTecDataset(CONFIG["data_dir"], CONFIG["category"], mode="test", transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

    print(f"Nombre d'images de test : {len(test_dataset)}")

    all_scores = []
    all_labels = []

    for images, labels in test_loader:
        images = images.to(device)
        reconstructions = model(images)

        # Erreur de reconstruction par image = score d'anomalie
        # On moyenne l'erreur sur tous les pixels/canaux de chaque image (dim 1,2,3)
        errors = torch.mean((reconstructions - images) ** 2, dim=[1, 2, 3])

        all_scores.extend(errors.cpu().numpy())
        all_labels.extend(labels.numpy())

    auroc = roc_auc_score(all_labels, all_scores)
    print(f"AUROC sur le test set ({CONFIG['category']}) : {auroc:.4f}")

    return auroc, all_scores, all_labels


# ============================================================
# 6. POINT D'ENTRÉE
# ============================================================

if __name__ == "__main__":
    model = train_model()
    evaluate_model(model)