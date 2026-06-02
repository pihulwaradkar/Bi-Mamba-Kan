import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision import transforms

import os
import numpy as np



class RandomNoise(object):
    def __init__(self, p=0.5, mean=0, std=0.01):
        self.p = p
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        if torch.rand(1) < self.p:
            noise = torch.randn_like(sample) * self.std + self.mean
            return sample + noise
        return sample

class RandomScale(object):
    def __init__(self, p=0.5, scale_range=(0.9, 1.1)):
        self.p = p
        self.scale_range = scale_range

    def __call__(self, sample):
        if torch.rand(1) < self.p:
            scale = torch.empty(1).uniform_(*self.scale_range)
            return sample * scale
        return sample


class Load_Dataset(Dataset):
    # Initialize your data, download, etc.
    def __init__(self, dataset, transform=None):
        super(Load_Dataset, self).__init__()
        self.transform = transform

        # Load samples
        x_data = dataset["samples"]

        # Convert to torch tensor
        if isinstance(x_data, np.ndarray):
            x_data = torch.from_numpy(x_data)

        # Load labels
        y_data = dataset.get("labels")
        if y_data is not None and isinstance(y_data, np.ndarray):
            y_data = torch.from_numpy(y_data)

        self.x_data = x_data.float()
        self.y_data = y_data.long() if y_data is not None else None

        self.len = x_data.shape[0]

    def get_labels(self):
        return self.y_data

    def __getitem__(self, index):
        x = self.x_data[index].squeeze(-1)
        
        if self.transform:
            x = self.transform(x)
            
        sample = {
            'samples': x,
            'labels': int(self.y_data[index])
        }

        return sample

    def __len__(self):
        return self.len


def data_generator(data_path, data_type, hparams):
    # original
    train_dataset = torch.load(os.path.join(data_path, data_type, f"train.pt"), weights_only=False)
    val_dataset = torch.load(os.path.join(data_path, data_type, f"val.pt"), weights_only=False)
    test_dataset = torch.load(os.path.join(data_path, data_type, f"test.pt"), weights_only=False)

    # Augmentations
    train_transforms = transforms.Compose([
        RandomNoise(p=0.5, std=0.05),
        RandomScale(p=0.5, scale_range=(0.8, 1.2))
    ])

    # Loading datasets
    train_dataset = Load_Dataset(train_dataset, transform=train_transforms)
    val_dataset = Load_Dataset(val_dataset)
    test_dataset = Load_Dataset(test_dataset)

    cw = train_dataset.y_data.numpy().tolist()
    cw_dict = {}
    for i in range(len(np.unique(train_dataset.y_data.numpy()))):
        cw_dict[i] = cw.count(i)
    # print(cw_dict)

    # Dataloaders
    batch_size = hparams["batch_size"]
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size,
                                               shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=batch_size,
                                             shuffle=False, drop_last=True, num_workers=4, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size,
                                              shuffle=False, drop_last=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader, test_loader, get_class_weight(cw_dict)


import math


def get_class_weight(labels_dict):
    total = sum(labels_dict.values())
    max_num = max(labels_dict.values())
    mu = 1.0 / (total / max_num)
    class_weight = dict()
    for key, value in labels_dict.items():
        score = math.log(mu * total / float(value))
        class_weight[key] = score if score > 1.0 else 1.0
    return class_weight
