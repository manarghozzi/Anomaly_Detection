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
    "img_size": 64,             # les GAN sont plus lourds à entraîner -> taille réduite
    "batch_size": 32,
    "latent_dim": 100,          # taille du vecteur aléatoire z en entrée du Générateur
    "epochs": 100,               # entraînement adversarial : demande souvent plus d'epochs
    "lr": 2e-4,
    "beta1": 0.5,                # paramètre Adam recommandé pour les GAN (DCGAN)
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
    "checkpoint_path": "gan_bottle.pth",
    # Paramètres de la phase de détection (optimisation de z par image de test)
    "anomaly_opt_steps": 200,    # nombre d'itérations pour retrouver le meilleur z
    "anomaly_opt_lr": 0.01,
    "lambda_feature": 0.1,       # poids de l'erreur de features du Discriminateur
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
# Le Générateur se termine par une activation Tanh (sortie dans [-1, 1]).
# On normalise donc les images d'entrée dans le MÊME intervalle [-1, 1],
# pour que les vraies images et les images générées soient comparables.
 
train_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),                      # [0, 1]
    transforms.Normalize([0.5]*3, [0.5]*3),     # (x - 0.5) / 0.5 -> ramène dans [-1, 1]
])
 
test_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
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
# 3. MODÈLES : Générateur et Discriminateur (DCGAN)
# ============================================================
 
class Generator(nn.Module):
    """
    Prend un vecteur latent z (100 nombres aléatoires) et le transforme
    progressivement en image 64x64x3, via des convolutions transposées
    (chaque étape double la taille spatiale).
    """
    def __init__(self, latent_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            # z: (B, latent_dim, 1, 1)
            nn.ConvTranspose2d(latent_dim, 512, kernel_size=4, stride=1, padding=0), # 1 -> 4
            nn.BatchNorm2d(512),
            nn.ReLU(True),
 
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),  # 4 -> 8
            nn.BatchNorm2d(256),
            nn.ReLU(True),
 
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # 8 -> 16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
 
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 16 -> 32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
 
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),    # 32 -> 64
            nn.Tanh(),  # sortie dans [-1, 1], cohérent avec la normalisation des images réelles
        )
 
    def forward(self, z):
        return self.net(z)
 
 
class Discriminator(nn.Module):
    """
    Prend une image 64x64x3 (vraie ou générée) et prédit si elle est
    réelle (1) ou fausse (0). Chaque Conv2d avec stride=2 réduit la
    taille spatiale de moitié.
 
    On garde aussi un accès aux features intermédiaires (avant la
    dernière couche), utilisées plus tard pour le score d'anomalie.
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),    # 64 -> 32
            nn.LeakyReLU(0.2, inplace=True),
 
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
 
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), # 16 -> 8
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
 
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1), # 8 -> 4
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0)  # 4 -> 1
 
    def forward(self, x, return_features=False):
        feats = self.features(x)
        out = self.classifier(feats).view(-1)  # score brut (avant sigmoid)
        if return_features:
            return out, feats
        return out
 
 
# ============================================================
# 4. ENTRAÎNEMENT ADVERSARIAL (GAN)
# ============================================================
 
def train_gan():
    device = CONFIG["device"]
    print(f"Utilisation du device : {device}")
 
    train_dataset = MVTecDataset(CONFIG["data_dir"], CONFIG["category"], mode="train", transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0, drop_last=True)
 
    print(f"Nombre d'images d'entraînement (normales) : {len(train_dataset)}")
 
    G = Generator(CONFIG["latent_dim"]).to(device)
    D = Discriminator().to(device)
 
    criterion = nn.BCEWithLogitsLoss()  # loss adversariale standard (binaire réel/faux)
    optimizer_G = optim.Adam(G.parameters(), lr=CONFIG["lr"], betas=(CONFIG["beta1"], 0.999))
    optimizer_D = optim.Adam(D.parameters(), lr=CONFIG["lr"], betas=(CONFIG["beta1"], 0.999))
 
    print("Début de l'entraînement adversarial...")
    G.train()
    D.train()
    for epoch in range(CONFIG["epochs"]):
        loss_d_epoch, loss_g_epoch = 0.0, 0.0
 
        for real_images, _ in train_loader:
            real_images = real_images.to(device)
            b_size = real_images.size(0)
 
            real_labels = torch.ones(b_size, device=device)
            fake_labels = torch.zeros(b_size, device=device)
 
            # ---------- 1. Entraîner le Discriminateur ----------
            # Le Discriminateur doit reconnaître les vraies images comme "réelles"
            # et les images générées comme "fausses".
            optimizer_D.zero_grad()
 
            out_real = D(real_images)
            loss_d_real = criterion(out_real, real_labels)
 
            z = torch.randn(b_size, CONFIG["latent_dim"], 1, 1, device=device)
            fake_images = G(z)
            out_fake = D(fake_images.detach())  # detach: on n'entraîne pas G ici
            loss_d_fake = criterion(out_fake, fake_labels)
 
            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            optimizer_D.step()
 
            # ---------- 2. Entraîner le Générateur ----------
            # Le Générateur doit produire des images que le Discriminateur
            # classe comme "réelles" (il essaie de le tromper).
            optimizer_G.zero_grad()
            out_fake_for_g = D(fake_images)
            loss_g = criterion(out_fake_for_g, real_labels)  # on veut que D dise "réel"
            loss_g.backward()
            optimizer_G.step()
 
            loss_d_epoch += loss_d.item()
            loss_g_epoch += loss_g.item()
 
        n_batches = len(train_loader)
        if (epoch + 1) % 10 == 0 or (epoch + 1) == CONFIG["epochs"]:
            print(f"Epoch [{epoch+1}/{CONFIG['epochs']}] "
                  f"- loss_D: {loss_d_epoch/n_batches:.4f} "
                  f"- loss_G: {loss_g_epoch/n_batches:.4f}")
 
    torch.save({
        "generator_state_dict": G.state_dict(),
        "discriminator_state_dict": D.state_dict(),
        "config": CONFIG,
    }, CONFIG["checkpoint_path"])
    print(f"Modèle sauvegardé dans {CONFIG['checkpoint_path']}")
 
    return G, D
 
 
# ============================================================
# 5. DÉTECTION D'ANOMALIE (AnoGAN) : recherche du meilleur z par image
# ============================================================
 
def anomaly_score_single_image(G, D, image, device):
    """
    Pour une image donnée, cherche par descente de gradient le vecteur z
    qui minimise :
      - l'erreur résiduelle (différence pixel à pixel avec G(z))
      - l'erreur de features du Discriminateur (différence de "style"
        entre l'image réelle et G(z), vue par D)
 
    Le score final (après optimisation) sert de score d'anomalie.
    """
    G.eval()
    D.eval()
 
    # Initialisation aléatoire de z, optimisé directement (pas les poids de G/D)
    z = torch.randn(1, CONFIG["latent_dim"], 1, 1, device=device, requires_grad=True)
    optimizer_z = optim.Adam([z], lr=CONFIG["anomaly_opt_lr"])
 
    image = image.unsqueeze(0).to(device)  # ajoute la dimension batch
 
    with torch.no_grad():
        _, real_features = D(image, return_features=True)
 
    for _ in range(CONFIG["anomaly_opt_steps"]):
        optimizer_z.zero_grad()
        fake_image = G(z)
 
        residual_loss = torch.mean(torch.abs(image - fake_image))  # erreur pixel
 
        _, fake_features = D(fake_image, return_features=True)
        feature_loss = torch.mean(torch.abs(real_features - fake_features))  # erreur de "style"
 
        total_loss = (1 - CONFIG["lambda_feature"]) * residual_loss + CONFIG["lambda_feature"] * feature_loss
        total_loss.backward()
        optimizer_z.step()
 
    return total_loss.item()
 
 
@torch.no_grad()
def _unused():
    pass  # (placeholder pour garder la structure claire du fichier)
 
 
def evaluate_gan(G, D):
    device = CONFIG["device"]
 
    test_dataset = MVTecDataset(CONFIG["data_dir"], CONFIG["category"], mode="test", transform=test_transform)
    print(f"Nombre d'images de test : {len(test_dataset)}")
    print("Calcul des scores d'anomalie (optimisation de z par image, peut prendre du temps)...")
 
    all_scores = []
    all_labels = []
 
    for idx in range(len(test_dataset)):
        image, label = test_dataset[idx]
        score = anomaly_score_single_image(G, D, image, device)
        all_scores.append(score)
        all_labels.append(label)
 
        if (idx + 1) % 10 == 0:
            print(f"  Image {idx+1}/{len(test_dataset)} traitée")
 
    auroc = roc_auc_score(all_labels, all_scores)
    print(f"AUROC sur le test set ({CONFIG['category']}) : {auroc:.4f}")
 
    return auroc, all_scores, all_labels
 
 
# ============================================================
# 6. POINT D'ENTRÉE
# ============================================================
 
if __name__ == "__main__":
    G, D = train_gan()
    evaluate_gan(G, D)
 