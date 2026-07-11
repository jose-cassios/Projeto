import os
import glob
import cv2
import torch
import torch.nn as nn
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm
from config import config

class LoveDADataset(Dataset):
    """Lê imagens RGB e máscaras em escala de cinza com Augmentation."""
    def __init__(self, data_list: List[Tuple[str, str]], is_train: bool = False):
        self.data_list = data_list
        self.is_train = is_train
        
        h, w = config.IMAGE_SIZE
        
        if self.is_train:
            self.transform = A.Compose([
                A.Resize(h, w),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(p=0.2),
                A.Normalize(),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(h, w),
                A.Normalize(), 
                ToTensorV2()
            ])

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.data_list[idx]
        
        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        
        if mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            mask = torch.zeros(image.shape[:2], dtype=torch.uint8).numpy()
            
        augmented = self.transform(image=image, mask=mask)
        mask_tensor = augmented['mask'].long()
        
        mask_tensor = mask_tensor - 1
        mask_tensor[mask_tensor == -1] = 255
        
        return augmented['image'], mask_tensor

def scan_dataset(base_path: str) -> Dict[str, List[Tuple[str, str]]]:
    """Localiza imagens e máscaras garantindo correspondência."""
    data = {'Train': [], 'Val': [], 'Test': []}
    
    for split in data.keys():
        for env in ['Urban', 'Rural']:
            img_dir = os.path.join(base_path, split, env, 'images_png')
            mask_dir = os.path.join(base_path, split, env, 'masks_png')
            
            if not os.path.exists(img_dir): continue
            
            for img_path in sorted(glob.glob(os.path.join(img_dir, "*.png"))):
                mask_path = os.path.join(mask_dir, os.path.basename(img_path))
                if split != 'Test' and not os.path.exists(mask_path):
                    print(f"[Aviso] Máscara ausente: {img_path}")
                    continue
                data[split].append((img_path, mask_path))
    return data

class SegTrainer:
    """Gerencia Treino, Validação, Mixed Precision e Early Stopping."""
    def __init__(self, model, train_loader, val_loader, config, optimizer, scheduler):
        self.model = model.to(config.DEVICE)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.config, self.optimizer, self.scheduler = config, optimizer, scheduler
        self.criterion = nn.CrossEntropyLoss(ignore_index=255)
        self.scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
        
        self.best_loss = float('inf')
        self.patience_counter = 0

    def step(self, loader, is_train: bool) -> float:
        self.model.train() if is_train else self.model.eval()
        total_loss = 0
        
        context = torch.enable_grad() if is_train else torch.no_grad()
        with context:
            for images, masks in tqdm(loader, desc="Treino" if is_train else "Validação"):
                images, masks = images.to(self.config.DEVICE), masks.to(self.config.DEVICE)
                
                if is_train: self.optimizer.zero_grad()
                
                with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    outputs = self.model(pixel_values=images)
                    logits = nn.functional.interpolate(
                        outputs.logits, size=masks.shape[-2:], mode="bilinear", align_corners=False
                    )
                    loss = self.criterion(logits, masks)
                
                if is_train:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    
                total_loss += loss.item()
                
        return total_loss / len(loader)

    def fit(self):
        os.makedirs(os.path.join(self.config.OUTPUT_DIR, 'checkpoints'), exist_ok=True)
        
        for epoch in range(self.config.EPOCHS):
            print(f"\nÉpoca {epoch+1}/{self.config.EPOCHS}")
            train_loss = self.step(self.train_loader, is_train=True)
            val_loss = self.step(self.val_loader, is_train=False)
            self.scheduler.step()
            
            print(f"Loss Treino: {train_loss:.4f} | Loss Val: {val_loss:.4f}")
            
            torch.save(self.model.state_dict(), f"{self.config.OUTPUT_DIR}/checkpoints/last.pth")
            
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.patience_counter = 0
                torch.save(self.model.state_dict(), f"{self.config.OUTPUT_DIR}/checkpoints/best.pth")
                print("🏆 Melhor modelo salvo!")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config.PATIENCE:
                    print("🛑 Early stopping acionado.")
                    break