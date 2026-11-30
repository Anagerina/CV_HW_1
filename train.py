import os
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
import pytorch_lightning as pl
import torchvision.models as models
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import torch
import random
import warnings
from src.pl_module import ClassificationModule
from src.dataset import make_samples
from src.augments import get_train_augmentation, get_val_augmentation
from src.dataset import ImageDataset
from src.config import BATCH_SIZE 
from src.dataset import make_three_datasets


#-----------------------------------------------------------------------------------

def main():

    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    pl.seed_everything(42, workers=True)
    random.seed(42)

    warnings.filterwarnings('ignore')

    os.makedirs('./raw/', exist_ok=True)

    import kagglehub
    # Download latest version
    path = kagglehub.dataset_download("prithivsakthiur/indooroutdoornet-20k", output_dir='./raw/')

    image = cv2.imread('./raw/Indoor vs Outdoor/Indoor/1 (7).jpg')
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image_rgb)

    #-----------------------------------------------------------------------------------
    # Создаем список путей для всех фото из двух классов с метками, перемешиваем
    #-----------------------------------------------------------------------------------
    train_dataset, val_dataset, _ = make_three_datasets()

    print('train_dataset : ', len(train_dataset))
    print('val_dataset : ', len(val_dataset))

    #-----------------------------------------------------------------------------------
    # Создаем загрузчики данных
    #batch_size 64
    #-----------------------------------------------------------------------------------


    train_dataloader = DataLoader(train_dataset, BATCH_SIZE, shuffle=True, 
                                  num_workers=3, pin_memory=True, persistent_workers=True)

    val_dataloader = DataLoader(val_dataset, BATCH_SIZE, shuffle=False,
                                num_workers=3, pin_memory=True, persistent_workers=True)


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

    torch.cuda.empty_cache()
    MAX_EPOCHS = 10

    checkpoint_callback = ModelCheckpoint(
        dirpath='./models/checkpoints/',
        monitor='val_loss',
        mode='min',
        save_top_k=1,
        filename='resnet18-{epoch:02d}-{val_loss:.4f}',
        save_last=True
    )

    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        mode='min',
        patience=3,
        verbose=True
    )

    logger = CSVLogger(save_dir='logs/lightning_logs/', name='resnet18')

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        precision="16-mixed",
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        log_every_n_steps=5
    )
    torch.set_float32_matmul_precision('medium')
    trainer.fit(lightning_module, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
    print('Обучение окончено')


if __name__ == '__main__':
    main()

