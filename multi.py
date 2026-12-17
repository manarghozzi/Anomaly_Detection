import random
import numpy as np
from pathlib import Path
from collections import Counter
 
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
 
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
 
# ============================================================
# 1. CONFIGURATION
# ============================================================
 
CONFIG = {
    "data_dir": "dataset",       # dossier racine, doit contenir plusieurs catégories
    "img_size": 224,
    "batch_size": 32,
    "epochs": 20,
    "lr": 1e-4,
    "val_split": 0.15,
    "test_split": 0.15,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
    "checkpoint_path": "resnet_multiclass_categories.pth",
}
 
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
 
set_seed(CONFIG["seed"])
 
 
# ============================================================
# 2. PRÉTRAITEMENT
# ============================================================
# Même logique que les scripts précédents : resize 224x224 + normalisation
# ImageNet (car ResNet18 est pré-entraîné dessus), léger flip horizontal
# uniquement sur les données d'entraînement.
 
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
 
train_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
 
eval_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
 
 
# ============================================================
# 3. CONSTRUCTION DU DATASET MULTICLASSE (par catégorie d'objet)
# ============================================================
 
def collect_all_category_images(root_dir):
    """
    Parcourt dataset/<category>/ pour chaque catégorie détectée, et
    récupère TOUTES les images (train/good + test/*), peu importe
    si l'image montre un défaut ou non : seul l'OBJET compte ici.
 
    Retourne : liste de (chemin_image, nom_categorie), et la liste
    triée des noms de catégories.
    """
    root = Path(root_dir)
    samples = []
 
    categories = sorted([d.name for d in root.iterdir() if d.is_dir()])
 
    for category in categories:
        category_dir = root / category
 
        good_train_dir = category_dir / "train" / "good"
        if good_train_dir.exists():
            for img_path in good_train_dir.glob("*.png"):
                samples.append((str(img_path), category))
 
        test_dir = category_dir / "test"
        if test_dir.exists():
            for subfolder in test_dir.iterdir():
                if subfolder.is_dir():
                    for img_path in subfolder.glob("*.png"):
                        samples.append((str(img_path), category))
 
    return samples, categories
 
 
class CategoryDataset(Dataset):
    """Dataset simple : liste de (chemin_image, label) déjà préparée."""
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
 
    def __len__(self):
        return len(self.paths)
 
    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]
 
 
# ============================================================
# 4. MODÈLE : ResNet18 fine-tuné pour classer les catégories d'objets
# ============================================================
 
def build_model(num_classes):
    """
    Même logique que le script Deep SVDD : on garde le backbone
    ResNet18 pré-entraîné, on fige tout sauf le dernier bloc résiduel
    (layer4), et on remplace la couche finale par une vraie tête de
    classification à num_classes sorties.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
 
    for name, param in model.named_parameters():
        if "layer4" not in name and "fc" not in name:
            param.requires_grad = False
 
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
 
 
# ============================================================
# 5. ÉVALUATION (loss + accuracy) — utilisée pendant l'entraînement
# ============================================================
 
def evaluate_loss_acc(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total
 
 
# ============================================================
# 6. POINT D'ENTRÉE
# ============================================================
 
if __name__ == "__main__":
    device = CONFIG["device"]
    print(f"Utilisation du device : {device}")
 
    # ---- Prétraitement / chargement des données ----
    all_samples, categories = collect_all_category_images(CONFIG["data_dir"])
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(categories)}
    NUM_CLASSES = len(categories)
 
    print(f"Catégories détectées ({NUM_CLASSES}) : {categories}\n")
 
    label_counts = Counter([cat for _, cat in all_samples])
    for cat in categories:
        print(f"  {cat:<15} {label_counts[cat]} images")
    print(f"\nTotal : {len(all_samples)} images\n")
 
    if NUM_CLASSES < 2:
        raise RuntimeError(
            "Une seule catégorie détectée dans dataset/. "
            "Ajoute plusieurs catégories (bottle, cable, screw, ...) pour que "
            "la classification multiclasse ait un sens."
        )
 
    # ---- Split train / validation / test (stratifié) ----
    paths = [s[0] for s in all_samples]
    labels = [class_to_idx[s[1]] for s in all_samples]
 
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels,
        test_size=(CONFIG["val_split"] + CONFIG["test_split"]),
        stratify=labels,
        random_state=CONFIG["seed"],
    )
 
    relative_test_size = CONFIG["test_split"] / (CONFIG["val_split"] + CONFIG["test_split"])
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels,
        test_size=relative_test_size,
        stratify=temp_labels,
        random_state=CONFIG["seed"],
    )
 
    print(f"Train : {len(train_paths)} images")
    print(f"Validation : {len(val_paths)} images")
    print(f"Test : {len(test_paths)} images\n")
 
    train_dataset = CategoryDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = CategoryDataset(val_paths, val_labels, transform=eval_transform)
    test_dataset = CategoryDataset(test_paths, test_labels, transform=eval_transform)
 
    # num_workers=0 : évite les soucis de multiprocessing sur Windows
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
 
    # ---- Modèle ----
    model = build_model(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=CONFIG["lr"])
 
    # ---- Entraînement ----
    print("Début de l'entraînement...")
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
 
    for epoch in range(CONFIG["epochs"]):
        model.train()
        epoch_loss = 0.0
        for images, lbls in train_loader:
            images, lbls = images.to(device), lbls.to(device)
 
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
 
            epoch_loss += loss.item() * images.size(0)
 
        epoch_loss /= len(train_dataset)
        val_loss, val_acc = evaluate_loss_acc(model, val_loader, criterion, device)
 
        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
 
        print(f"Epoch [{epoch+1}/{CONFIG['epochs']}] "
              f"- train_loss: {epoch_loss:.4f} "
              f"- val_loss: {val_loss:.4f} "
              f"- val_acc: {val_acc:.4f}")
 
    # ---- Courbes d'entraînement ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
 
    axes[0].plot(history["train_loss"], label="Train loss")
    axes[0].plot(history["val_loss"], label="Validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Évolution de la loss")
    axes[0].legend()
 
    axes[1].plot(history["val_acc"], label="Validation accuracy", color="green")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Évolution de l'accuracy (validation)")
    axes[1].legend()
 
    plt.tight_layout()
    plt.savefig("training_curves.png")
    print("Courbes sauvegardées dans training_curves.png")
    plt.show()
 
    # ---- Évaluation finale sur le jeu de test ----
    model.eval()
    all_preds, all_labels = [], []
 
    with torch.no_grad():
        for images, lbls in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(lbls.numpy())
 
    test_accuracy = accuracy_score(all_labels, all_preds)
    print(f"\nAccuracy sur le test set : {test_accuracy:.4f}\n")
 
    print("Rapport de classification :")
    print(classification_report(all_labels, all_preds, target_names=categories))
 
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 9))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(len(categories)), categories, rotation=90)
    plt.yticks(range(len(categories)), categories)
    plt.xlabel("Prédiction")
    plt.ylabel("Vraie catégorie")
    plt.title("Matrice de confusion - Classification des catégories d'objets MVTec AD")
    # Annoter chaque case avec sa valeur
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("Matrice de confusion sauvegardée dans confusion_matrix.png")
    plt.show()
 
    # ---- Sauvegarde du modèle ----
    torch.save({
        "model_state_dict": model.state_dict(),
        "categories": categories,
        "config": CONFIG,
    }, CONFIG["checkpoint_path"])
    print(f"\nModèle sauvegardé dans {CONFIG['checkpoint_path']}")
    