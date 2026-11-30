from torch.utils.data import Dataset
import os
from PIL import Image
import torch
import numpy as np
import random
from src.config import class_to_idx
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.augments import get_train_augmentation, get_val_augmentation
import pytorch_lightning as pl
torch.manual_seed(42)
np.random.seed(42)
torch.cuda.manual_seed_all(42)
pl.seed_everything(42, workers=True)
random.seed(42)

def make_name_list(folder_path):
    return os.listdir(folder_path)


def make_samples(row_path):
    samples = []
    for folder in ['indoor', 'outdoor']:
        folder_path = f'{row_path}{folder}'
        class_list = make_name_list(folder_path)
        label = class_to_idx[folder]
        for el in class_list:
            samples.append((f'{folder_path}/{el}', label))

    return samples



class ImageDataset(Dataset):
    def __init__(self, samples, transforms,):
        self.samples = samples
        self.transforms = transforms


    def __len__(self):
        return len(self.samples)


    def __getitem__(self, idx):
        image_path, label = self.samples[idx]
        image = np.array(Image.open(image_path).convert('RGB'))
        image_aug = self.transforms(image=image)['image']
        return image_aug, label


def make_three_datasets():
    random.seed(42)
    row_path = './raw/Indoor vs Outdoor/'    
    all_samples = make_samples(row_path)
    random.shuffle(all_samples)    
    print(all_samples[1])
    print(len(all_samples))

    train_val_samples, test_samples = train_test_split(
            all_samples,
            test_size=0.15,
            stratify=[sample[1] for sample in all_samples],
            random_state=42
        )
    train, val = train_test_split(
            train_val_samples,
            test_size=0.3,
            shuffle=True,
            random_state=42,
            stratify=[item[1] for item in train_val_samples]
        )
    train_aug = get_train_augmentation()
    val_aug = get_val_augmentation()
    test_aug = get_val_augmentation()

    train_dataset = ImageDataset(train, transforms=train_aug)
    val_dataset = ImageDataset(val, transforms=val_aug)
    test_dataset = ImageDataset(test_samples, transforms=test_aug)

    return train_dataset, val_dataset, test_dataset