import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
from transformers import SegformerForSemanticSegmentation

from config import config
from core import LoveDADataset, scan_dataset

# Mapeamento de nomes das classes do LoveDA (0 a 6)
CLASS_NAMES = ['Background', 'Building', 'Road', 'Water', 'Barren', 'Forest', 'Agricultural']

def calcular_metricas_globais(cm):
    """Calcula o IoU por classe e o mIoU a partir da matriz de confusão."""
    print("\n📊 --- MÉTRICAS POR CLASSE ---")
    ious = []
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        
        denom = tp + fp + fn
        iou = tp / denom if denom > 0 else 0
        ious.append(iou)
        print(f"Classe [{name}]: IoU = {iou*100:.2f}%")
        
    miou = np.mean(ious)
    acc_global = np.diag(cm).sum() / cm.sum()
    print(f"\n mIoU Global: {miou*100:.2f}%")
    print(f" Acurácia Geral (Pixel Accuracy): {acc_global*100:.2f}%")
    return ious, miou

def gerar_grafico_matriz(cm):
    """Gera e salva o mapa de calor da Matriz de Confusão."""
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized * 100, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    
    plt.title("Matriz de Confusão - Proporção de Acertos/Erros (%)")
    plt.ylabel("Classe Real (Ground Truth)")
    plt.xlabel("Classe Predita pelo Modelo")
    plt.tight_layout()
    
    output_path = f"{config.OUTPUT_DIR}/matriz_confusao.png"
    plt.savefig(output_path, dpi=300)
    print(f"💾 Matriz de confusão salva em: {output_path}")

def main():
    device = config.DEVICE
    checkpoint_path = f"{config.OUTPUT_DIR}/checkpoints/best.pth"
    
    print("📦 Preparando dados de validação...")
    data = scan_dataset(config.DATASET_PATH)
    
    val_loader = DataLoader(
        LoveDADataset(data['Val'], is_train=False),
        batch_size=1,
        shuffle=False,
        num_workers=0
    )
    
    print("Carregando o modelo treinado...")
    model = SegformerForSemanticSegmentation.from_pretrained(
        config.MODEL_NAME, num_labels=config.NUM_CLASSES, ignore_mismatched_sizes=True
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    overall_cm = np.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=np.int64)
    
    print("Calculando predições para o conjunto de validação...")
    with torch.no_grad():
        for images, masks in tqdm(val_loader):
            images = images.to(device)
            masks = masks.numpy().flatten()
            
            outputs = model(pixel_values=images)
            logits = outputs.logits
            
            logits = nn.functional.interpolate(
                logits, size=(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]), mode="bilinear", align_corners=False
            )
            
            preds = torch.argmax(logits, dim=1).cpu().numpy().flatten()
            
            valid_mask = (masks >= 0) & (masks < config.NUM_CLASSES)
            if not np.any(valid_mask):
                continue
                
            masks_filtered = masks[valid_mask]
            preds_filtered = preds[valid_mask]
            
            cm = confusion_matrix(masks_filtered, preds_filtered, labels=list(range(config.NUM_CLASSES)))
            overall_cm += cm

    calcular_metricas_globais(overall_cm)
    gerar_grafico_matriz(overall_cm)

if __name__ == "__main__":
    main()