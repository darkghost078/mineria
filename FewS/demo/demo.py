# Si ejecutas en Google Colab, instala primero transformers:
# !pip install -q transformers torch torchvision scikit-learn matplotlib

import random
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR100
from transformers import CLIPProcessor, CLIPModel
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Fijamos semilla para reproducibilidad experimental
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Descarga automática de CIFAR-100 (conjunto de test: 10.000 imágenes, 100 por clase)
dataset = CIFAR100(root="./data", train=False, download=True)

# 10 clases seleccionadas con distinta proximidad semántica
CLASES_NUEVAS = [
    "tiger", "lion", "leopard",          # Grupo 1: felinos (alta similitud visual)
    "elephant", "kangaroo", "camel",     # Grupo 2: otros mamíferos
    "bicycle", "motorcycle",             # Grupo 3: vehículos de dos ruedas (cercanos entre sí)
    "train", "rocket"                    # Grupo 4: otros vehículos
]

# Mapeo nombre -> índice original en CIFAR-100
class_to_idx = {name: dataset.class_to_idx[name] for name in CLASES_NUEVAS}

# Carga del modelo multimodal CLIP (Radford et al., 2021)
model_id = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_id).to(device)
processor = CLIPProcessor.from_pretrained(model_id)
model.eval()

# Separamos por clase: 20 candidatas para Support Set y 80 fijas para Query Set
support_pool_imgs = {c: [] for c in CLASES_NUEVAS}
query_imgs, query_labels = [], []

for img, label_idx in dataset:
    for new_label, name in enumerate(CLASES_NUEVAS):
        if label_idx == class_to_idx[name]:
            if len(support_pool_imgs[name]) < 20:
                support_pool_imgs[name].append(img)
            else:
                query_imgs.append(img)
                query_labels.append(new_label)

query_labels = np.array(query_labels)

@torch.no_grad()
def extraer_embeddings_imagen(lista_imagenes, batch_size=64):
    """Convierte una lista de imágenes PIL en vectores L2-normalizados de dimensión 512."""
    embeddings = []
    for i in range(0, len(lista_imagenes), batch_size):
        lote = lista_imagenes[i:i + batch_size]
        inputs = processor(images=lote, return_tensors="pt").to(device)
        
        # 1. Obtenemos el objeto de salida de CLIP
        outputs = model.get_image_features(**inputs)
        # 2. Extraemos el tensor proyectado [batch_size, 512] desde .pooler_output
        feats = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        
        # 3. Ahora feats sí es un torch.Tensor y admite normalización L2
        feats = F.normalize(feats, p=2, dim=-1)
        embeddings.append(feats.cpu())
    return torch.cat(embeddings, dim=0)

# Precalculamos todos los embeddings (solo se hace una vez)
query_emb = extraer_embeddings_imagen(query_imgs)  # Shape: [800, 512]
support_pool_emb = {
    name: extraer_embeddings_imagen(support_pool_imgs[name])  # Shape: [20, 512] por clase
    for name in CLASES_NUEVAS
}

# Plantillas textuales enriquecidas con contexto semántico (Radford et al., 2021)
descripciones = [
    "a photo of a tiger, a large striped wild cat",
    "a photo of a lion, a large wild cat with a mane",
    "a photo of a leopard, a spotted wild cat",
    "a photo of an elephant, a huge gray animal with a trunk",
    "a photo of a kangaroo, an Australian marsupial animal",
    "a photo of a camel, a desert animal with humps",
    "a photo of a bicycle, a two-wheeled vehicle with pedals",
    "a photo of a motorcycle, a motorized two-wheeled vehicle",
    "a photo of a train, a railway vehicle with wagons",
    "a photo of a rocket, a spacecraft launching into space"
]

@torch.no_grad()
def evaluar_zero_shot(textos, emb_consulta, etiquetas_reales):
    inputs = processor(text=textos, return_tensors="pt", padding=True).to(device)
    
    # 1. Obtenemos el objeto de salida del codificador textual
    text_outputs = model.get_text_features(**inputs)
    # 2. Extraemos el tensor proyectado [10, 512] antes de normalizar
    text_emb = text_outputs.pooler_output if hasattr(text_outputs, "pooler_output") else text_outputs
    text_emb = F.normalize(text_emb, p=2, dim=-1).cpu()

    # Similitud coseno entre cada imagen query [800, 512] y cada descripción [10, 512]
    similitudes = emb_consulta @ text_emb.T  # Shape: [800, 10]
    predicciones = similitudes.argmax(dim=1).numpy()
    acc = (predicciones == etiquetas_reales).mean()
    return acc, predicciones, text_emb

acc_zsl, preds_zsl, text_prototypes = evaluar_zero_shot(
    descripciones, query_emb, query_labels
)
print(f"Accuracy Zero-Shot (0-shot): {acc_zsl:.4f}")


def evaluar_few_shot(pool_emb, emb_consulta, etiquetas_reales, k_shots, n_episodios=15):
    accuracies = []
    ultimo_prototipos = None
    ultima_pred = None

    for ep in range(n_episodios):
        rng = np.random.default_rng(SEED + ep)
        prototipos = []

        for name in CLASES_NUEVAS:
            # Seleccionamos k ejemplos aleatorios del pool de 20 de esa clase
            indices = rng.choice(len(pool_emb[name]), size=k_shots, replace=False)
            soporte_k = pool_emb[name][indices]  # Shape: [k, 512]

            # Cálculo del centroide (prototipo de clase) y renormalización L2
            centroide = soporte_k.mean(dim=0)
            centroide = F.normalize(centroide, p=2, dim=0)
            prototipos.append(centroide)

        prototipos = torch.stack(prototipos, dim=0)  # Shape: [10, 512]

        # Distancia euclídea entre cada query [800, 1, 512] y cada prototipo [1, 10, 512]
        distancias = torch.cdist(emb_consulta, prototipos, p=2)  # Shape: [800, 10]
        predicciones = distancias.argmin(dim=1).numpy()

        accuracies.append((predicciones == etiquetas_reales).mean())
        ultimo_prototipos = prototipos
        ultima_pred = predicciones

    return np.mean(accuracies), np.std(accuracies), ultimo_prototipos, ultima_pred

valores_k = [1, 5, 10, 20]
resultados_fsl = {}

for k in valores_k:
    media, std, protos, preds = evaluar_few_shot(
        support_pool_emb, query_emb, query_labels, k_shots=k
    )
    resultados_fsl[k] = (media, std, protos, preds)
    print(f"Accuracy {k:2d}-shot: {media:.4f} ± {std:.4f}")


    # 1. Gráfica comparativa Zero-Shot vs k-shot
medias = [resultados_fsl[k][0] for k in valores_k]
stds = [resultados_fsl[k][1] for k in valores_k]

plt.figure(figsize=(7, 4.5))
plt.errorbar(valores_k, medias, yerr=stds, marker="o", capsize=5, linewidth=2, label="Few-Shot (Prototipos)")
plt.axhline(acc_zsl, color="crimson", linestyle="--", linewidth=2, label=f"Zero-Shot (CLIP texto: {acc_zsl:.3f})")
plt.xticks(valores_k)
plt.ylim(0.4, 1.0)
plt.xlabel("Número de ejemplos de soporte por clase (k-shot)")
plt.ylabel("Precisión (Accuracy)")
plt.title("Comparación Zero-Shot vs Few-Shot en 10 clases nuevas de CIFAR-100")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("comparativa_zsl_fsl.png", dpi=300)
plt.show()

# 2. Proyección PCA en 2D (Queries + Prototipos 5-shot + Prototipos texto ZSL)
pca = PCA(n_components=2, random_state=SEED)
query_2d = pca.fit_transform(query_emb.numpy())
protos_5shot_2d = pca.transform(resultados_fsl[5][2].numpy())
protos_zsl_2d = pca.transform(text_prototypes.numpy())

plt.figure(figsize=(9, 6.5))
cmap = plt.get_cmap("tab10")
for idx, name in enumerate(CLASES_NUEVAS):
    mask = (query_labels == idx)
    plt.scatter(query_2d[mask, 0], query_2d[mask, 1], color=cmap(idx), alpha=0.25, s=18, label=name)
    plt.scatter(protos_5shot_2d[idx, 0], protos_5shot_2d[idx, 1], color=cmap(idx), marker="*", s=220, edgecolors="black")
    plt.scatter(protos_zsl_2d[idx, 0], protos_zsl_2d[idx, 1], color=cmap(idx), marker="^", s=130, edgecolors="black")

plt.title("Espacio de Embeddings CLIP (PCA 2D): Queries (•), Prototipos 5-shot (★) y Texto ZSL (▲)")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% varianza)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% varianza)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("espacio_pca_clip.png", dpi=300)
plt.show()

# 3. Matriz de confusión en Zero-Shot
fig, ax = plt.subplots(figsize=(8, 6.5))
cm = confusion_matrix(query_labels, preds_zsl)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASES_NUEVAS)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title("Matriz de Confusión - Clasificación Zero-Shot (CLIP)")
plt.tight_layout()
plt.savefig("matriz_confusion_zsl.png", dpi=300)
plt.show()