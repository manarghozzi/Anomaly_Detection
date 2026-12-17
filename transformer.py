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
    "data_dir": "dataset",
    "category": "bottle",
    "img_size": 224,            # taille imposée par ViT-B/16 pré-entraîné
    "batch_size": 16,           # plus petit que ResNet: le ViT est plus lourd en mémoire
    "epochs": 50,
    "lr": 1e-4,
    "weight_decay": 1e-6,
    "latent_dim": 128,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
    "checkpoint_path": "vit_svdd_bottle.pth",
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
# Comme pour ResNet, le ViT utilisé est pré-entraîné sur ImageNet :
# on doit donc reprendre EXACTEMENT la même normalisation (mean/std
# ImageNet), pour rester cohérent avec ce qu'il a vu à l'entraînement.
 
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
 
train_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
 
test_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
 
 
class MVTecDataset(Dataset):
    """Identique aux scripts précédents."""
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
# 3. MODÈLE : ViT-B/16 encoder + tête Deep SVDD
# ============================================================
 
class ViTSVDD(nn.Module):
    """
    Encoder ViT-B/16 pré-entraîné sur ImageNet.
 
    Fonctionnement interne du ViT (rappel) :
      1. L'image 224x224 est découpée en 196 patchs de 16x16 pixels
      2. Chaque patch est projeté en un vecteur (embedding)
      3. Un token spécial [CLS] est ajouté au début de la séquence :
         c'est lui qui, après avoir "vu" tous les patchs via l'auto-
         attention, résume l'information globale de l'image.
      4. On récupère ce token [CLS] final (dimension 768) comme
         représentation de l'image entière.
 
    On projette ensuite ce vecteur de 768 valeurs vers l'espace latent
    Deep SVDD de dimension 128, comme pour le ResNet (sans biais, pour
    éviter l'effondrement trivial).
    """
    def __init__(self, latent_dim=128, freeze_backbone=True):
        super().__init__()
 
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1
        vit = models.vit_b_16(weights=weights)
 
        # On retire la tête de classification d'origine (1000 classes ImageNet) :
        # le forward du ViT renverra alors directement le token [CLS] (768-d)
        vit.heads = nn.Identity()
        self.backbone = vit
 
        if freeze_backbone:
            # On fige tout le backbone sauf le DERNIER bloc d'attention
            # (équivalent de "layer4" dans le script ResNet)
            for name, param in self.backbone.named_parameters():
                if "encoder.layers.encoder_layer_11" not in name:  # dernier des 12 blocs de ViT-B/16
                    param.requires_grad = False
 
        self.projection_head = nn.Linear(768, latent_dim, bias=False)
 
    def forward(self, x):
        cls_token = self.backbone(x)         # (B, 768) — résumé global de l'image
        z = self.projection_head(cls_token)  # (B, latent_dim)
        return z
 
 
# ============================================================
# 4. INITIALISATION DU CENTRE c (Deep SVDD)
# ============================================================
 
@torch.no_grad()
def init_center_c(model, dataloader, device, eps=0.1):
    model.eval()
    n_samples = 0
    c = torch.zeros(model.projection_head.out_features, device=device)
 
    for images, _ in dataloader:
        images = images.to(device)
        z = model(images)
        n_samples += z.shape[0]
        c += z.sum(dim=0)
 
    c /= n_samples
 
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
 
    model = ViTSVDD(latent_dim=CONFIG["latent_dim"], freeze_backbone=True).to(device)
 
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
            loss = torch.mean(torch.sum((z - c) ** 2, dim=1))
            loss.backward()
            optimizer.step()
 
            epoch_loss += loss.item() * images.size(0)
 
        epoch_loss /= len(train_dataset)
        print(f"Epoch [{epoch+1}/{CONFIG['epochs']}] - loss: {epoch_loss:.6f}")
 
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
        scores = torch.sum((z - c) ** 2, dim=1)
 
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
     