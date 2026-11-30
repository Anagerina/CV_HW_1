import os
import cv2
import pytorch_lightning as pl
import torchvision.models as models
import torch.nn as nn
from torch.utils.data import DataLoader
import torch
from src.pl_module import ClassificationModule
from src.config import BATCH_SIZE 
from src.dataset import make_three_datasets
from src.config import MAX_EPOCHS
import glob

#-----------------------------------------------------------------------------------

def main():

    _, _, test_dataset = make_three_datasets()


    #-----------------------------------------------------------------------------------
    # Создаем загрузчики данных
    #batch_size 64
    #-----------------------------------------------------------------------------------

    test_dataloader = DataLoader(test_dataset, BATCH_SIZE, shuffle=False,
                                 num_workers=0, pin_memory=True)

    #-----------------------------------------------------------------------------------
    # Модель `resnet18`
    # Меняем в голове классификации количество выходныхы каналов
    # (fc): Linear(in_features=512, out_features=2, bias=True)
    #-----------------------------------------------------------------------------------


    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, out_features=2)

    #-----------------------------------------------------------------------------------
    # Lightning module
    #-----------------------------------------------------------------------------------

    lightning_module = ClassificationModule(model)
    trainer = pl.Trainer(
            precision="16-mixed",
            accelerator='gpu' if torch.cuda.is_available() else 'cpu',
            devices=1,
            log_every_n_steps=5
        )

    ckpt_files = [f for f in glob.glob('./models/checkpoints/*.ckpt') if 'last.ckpt' not in f]
    best_ckpt_path = sorted(ckpt_files)[-1]

    test_results = trainer.test(lightning_module, dataloaders=test_dataloader, ckpt_path=best_ckpt_path)
    print("Результаты на тесте:", test_results)


if __name__ == '__main__':
    main()

