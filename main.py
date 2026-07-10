import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation
from config import config
from core import scan_dataset, LoveDADataset, SegTrainer



def main():
    print("1. Localizando dataset...")
    data = scan_dataset(config.DATASET_PATH)
    
    print(f"Encontradas {len(data['Train'])} imagens de treino e {len(data['Val'])} de validação.")
    
    train_loader = DataLoader(LoveDADataset(data['Train'], is_train=True), 
                              batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)
    val_loader = DataLoader(LoveDADataset(data['Val'], is_train=False), 
                            batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)
    
    print("2. Carregando modelo SegFormer...")
    model = SegformerForSemanticSegmentation.from_pretrained(
        config.MODEL_NAME, num_labels=config.NUM_CLASSES, ignore_mismatched_sizes=True
    )
    
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)
    
    print("3. Iniciando Treinamento...")
    trainer = SegTrainer(model, train_loader, val_loader, config, optimizer, scheduler)
    trainer.fit()

if __name__ == "__main__":
    main()