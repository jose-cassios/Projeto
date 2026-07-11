import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import SegformerForSemanticSegmentation
from config import config

def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Aplica a paleta de cores definida nas configurações sobre a máscara de índices."""
    h, w = mask.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for val, color in config.PALETTE.items():
        colored[mask == val] = color
    return colored

def segmentar_imagem(image_path: str):
    """Carrega o modelo treinado, executa a inferência e salva as visualizações."""
    
    checkpoint_path = f"{config.OUTPUT_DIR}/checkpoints/best.pth"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"O arquivo {checkpoint_path} não foi encontrado. Execute o treino primeiro.")

    print("Carregando modelo SegFormer com os melhores pesos...")
    model = SegformerForSemanticSegmentation.from_pretrained(
        config.MODEL_NAME, num_labels=config.NUM_CLASSES, ignore_mismatched_sizes=True
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=config.DEVICE))
    model = model.to(config.DEVICE)
    model.eval()

    print(f"Lendo imagem de entrada: {image_path}")
    original_bgr = cv2.imread(image_path)
    if original_bgr is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem no caminho: {image_path}")
        
    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = original_rgb.shape[:2]

    transform = A.Compose([
        A.Resize(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]),
        A.Normalize(),
        ToTensorV2()
    ])
    
    input_tensor = transform(image=original_rgb)['image'].unsqueeze(0).to(config.DEVICE)

    print("Executando a segmentação semântica...")
    with torch.no_grad():
        outputs = model(pixel_values=input_tensor)
        logits = outputs.logits
        
        logits = nn.functional.interpolate(
            logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
        
        prediction = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    print("Colorindo os resultados...")
    mask_colored_rgb = colorize_mask(prediction)
    mask_colored_bgr = cv2.cvtColor(mask_colored_rgb, cv2.COLOR_RGB2BGR)
    
    overlay = cv2.addWeighted(original_bgr, 0.7, mask_colored_bgr, 0.3, 0)

    output_dir = f"{config.OUTPUT_DIR}/predictions"
    os.makedirs(output_dir, exist_ok=True)
    
    filename = os.path.basename(image_path).split('.')[0]
    cv2.imwrite(f"{output_dir}/{filename}_mask.png", mask_colored_bgr)
    cv2.imwrite(f"{output_dir}/{filename}_overlay.png", overlay)
    
    print(f"\n✅Concluído com sucesso! Arquivos salvos em '{output_dir}':")
    print(f"  - Máscara colorida: {filename}_mask.png")
    print(f"  - Imagem com sobreposição: {filename}_overlay.png")

if __name__ == "__main__":
    caminho_teste = "./LoveDA/Val/Urban/images_png/3514.png"
    
    segmentar_imagem(caminho_teste)
