import os
import torch
from dataclasses import dataclass

@dataclass
class Config:
    # Paths
    DATASET_PATH: str = "./LoveDA"
    OUTPUT_DIR: str = "./outputs"
    
    # Model & Dataset
    NUM_CLASSES: int = 7
    IMAGE_SIZE: tuple = (512, 512)
    MODEL_NAME: str = "nvidia/segformer-b2-finetuned-ade-512-512"
    
    # Training
    EPOCHS: int = 50
    BATCH_SIZE: int = 4
    LEARNING_RATE: float = 1e-4
    NUM_WORKERS: int = 0
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    PATIENCE: int = 10
    
    # Colors for visualization (0 to 6)
    PALETTE = {
        0: [0, 0, 0],       # Preto
        1: [255, 0, 0],     # Vermelho
        2: [128, 128, 128], # Cinza
        3: [0, 0, 255],     # Azul
        4: [139, 69, 19],   # Marrom
        5: [0, 100, 0],     # Verde escuro
        6: [144, 238, 144]  # Verde claro
    }

config = Config()
