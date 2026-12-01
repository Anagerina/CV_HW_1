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
from src.config import BATCH_SIZE, lr, MAX_EPOCHS
from src.dataset import make_three_datasets


#-----------------------------------------------------------------------------------

def main():
    os.makedirs('./raw/', exist_ok=True)
    import kagglehub
    # Download latest version
    path = kagglehub.dataset_download("prithivsakthiur/indooroutdoornet-20k", output_dir='./raw/')

    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    pl.seed_everything(42, workers=True)
    warnings.filterwarnings('ignore')
    random.seed(42)
    for i in range(3):
        
        #-----------------------------------------------------------------------------------
        # Создаем список путей для всех фото из двух классов с метками, перемешиваем
        #-----------------------------------------------------------------------------------

        train_dataset, val_dataset, _ = make_three_datasets()

        print('train_dataset : ', len(train_dataset))
        print('val_dataset : ', len(val_dataset))

        #-----------------------------------------------------------------------------------
        # Создаем загрузчики данных
        #batch_size 32, 64, 128
        #-----------------------------------------------------------------------------------

        train_dataloader = DataLoader(train_dataset, BATCH_SIZE[i], shuffle=True, 
                                    num_workers=3, pin_memory=True, persistent_workers=True)

        val_dataloader = DataLoader(val_dataset, BATCH_SIZE[i], shuffle=False,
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

        lightning_module = ClassificationModule(model, lr[i])

        torch.cuda.empty_cache()

        checkpoint_callback = ModelCheckpoint(
            dirpath=f'./models/checkpoints/bs{BATCH_SIZE[i]}-lr{lr[i]}/',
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

        logger = CSVLogger(save_dir='logs/lightning_logs/', name='resnet18', version=i)

        trainer = pl.Trainer(
            max_epochs=MAX_EPOCHS,
            precision="32",
            accelerator='gpu' if torch.cuda.is_available() else 'cpu',
            devices=1,
            callbacks=[checkpoint_callback, early_stop_callback],
            logger=logger,
            log_every_n_steps=5
        )
        torch.set_float32_matmul_precision('medium')
        trainer.fit(lightning_module, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
        print(f'Обучение №{i} окончено')




if __name__ == '__main__':
    main()

