import cv2
import glob
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from config import config

# Listar arquivos
mask_files = glob.glob(f"{config.DATASET_PATH}/Train/Urban/masks_png/*.png")
print(f"Total de máscaras amostradas: {len(mask_files)}")

# 1. Descoberta Automática de Valores (numpy.unique)
pixel_counts = Counter()
unique_classes = set()

for mask_path in mask_files[:50]: # Amostra de 50 para EDA rápida
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    vals, counts = np.unique(mask, return_counts=True)
    unique_classes.update(vals)
    for v, c in zip(vals, counts):
        pixel_counts[v] += c

print(f"Valores únicos descobertos nas máscaras (escala de cinza): {sorted(list(unique_classes))}")

# 2. Visualização com Paleta de Cores (Definida no config.py)
def apply_palette(mask: np.ndarray) -> np.ndarray:
    colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for val, color in config.PALETTE.items():
        colored[mask == val] = color
    return colored

# 3. Plotagem de Exemplo Aleatório
sample_mask_path = mask_files[0]
sample_img_path = sample_mask_path.replace('masks_png', 'images_png')

img = cv2.cvtColor(cv2.imread(sample_img_path), cv2.COLOR_BGR2RGB)
mask = cv2.imread(sample_mask_path, cv2.IMREAD_GRAYSCALE)
mask_colored = apply_palette(mask)
overlay = cv2.addWeighted(img, 0.7, mask_colored, 0.3, 0)

fig, axs = plt.subplots(1, 4, figsize=(20, 5))
axs[0].imshow(img); axs[0].set_title("Imagem Original RGB")
axs[1].imshow(mask, cmap='gray'); axs[1].set_title("Máscara Original (Cinza)")
axs[2].imshow(mask_colored); axs[2].set_title("Máscara Colorida (Paleta)")
axs[3].imshow(overlay); axs[3].set_title("Sobreposição (Imagem + Máscara)")
for ax in axs: ax.axis('off')
plt.tight_layout()
plt.show()