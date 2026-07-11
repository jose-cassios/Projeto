import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation
from config import config
from core import scan_dataset, LoveDADataset, SegTrainer

def exibir_diagnostico_hardware():
    print("\n" + "="*40)
    print("       DIAGNÓSTICO DE HARDWARE       ")
    print("="*40)
    cuda_disponivel = torch.cuda.is_available()
    print(f"PyTorch detectou CUDA?: {'SIM ✅' if cuda_disponivel else 'NÃO ❌'}")
    
    if cuda_disponivel:
        print(f"Placa de Vídeo em uso: {torch.cuda.get_device_name(0)}")
        print(f"Total de placas dedicadas: {torch.cuda.device_count()}")
        # Força o uso da GPU principal explicitamente
        torch.cuda.set_device(0)
    else:
        print("\n[PERIGO] O PyTorch NÃO está vendo sua placa de vídeo dedicada!")
        print("Ele está rodando na CPU + Placa Integrada.")
        print("Isso explica o fechamento silencioso e a lentidão.")
    print("="*40 + "\n")

def main():
    exibir_diagnostico_hardware()
    
    print("1. Localizando dataset...")
    data = scan_dataset(config.DATASET_PATH)
    
    print(f"Encontradas {len(data['Train'])} imagens de treino e {len(data['Val'])} de validação.")
    
    train_loader = DataLoader(
            LoveDADataset(data['Train'], is_train=True), 
            batch_size=config.BATCH_SIZE, 
            shuffle=True, 
            num_workers=config.NUM_WORKERS,
            pin_memory=True
        )
    val_loader = DataLoader(
            LoveDADataset(data['Val'], is_train=False), 
            batch_size=config.BATCH_SIZE, 
            shuffle=False, 
            num_workers=config.NUM_WORKERS,
            pin_memory=True
        )
    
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