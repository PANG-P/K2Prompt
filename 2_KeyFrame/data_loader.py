# data loader
from __future__ import print_function, division
import torch
from skimage import io, transform, color
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader



# ==========================dataset load==========================
   
class B_RescaleT(object):

    def __init__(self, output_size, mode="train"):
        assert isinstance(output_size, (int, tuple))
        self.output_size = output_size
        self.mode = mode

    def __call__(self, sample):
        imidx, image, label, key_frame= sample["imidx"], sample['image'], sample['label'], sample["key_frame"]

        # resize(做归一化)
        img = transform.resize(image, (self.output_size, self.output_size), mode='constant')

        imidx = torch.from_numpy(imidx)
        img = torch.from_numpy(img.transpose((2, 0, 1)))

        lbl_list = []
        for lbl in label:
            lbl = transform.resize(lbl, (self.output_size, self.output_size), mode='constant', order=0, preserve_range=True)
            lbl = torch.from_numpy(lbl.transpose((2, 0, 1)))
            lbl_list.append(lbl)
        lbl_list = torch.stack(lbl_list)

        key_frame = torch.from_numpy(key_frame.transpose((2, 0, 1)))[0].unsqueeze(0)  # (1, H, w)
        
        return {'imidx': imidx, 'image': img, 'label': lbl_list, "key_frame": key_frame}  


class B_ToTensor_(object):
    """Convert ndarrays in sample to Tensors."""
    
    def __init__(self, mode):
        self.mode = mode

    def __call__(self, sample):

        label_list = sample['label']  # each label (3 H W)

        label0 = label_list[0]
        label1 = label_list[1]

        if label0.shape[0] == 3:
            label0 = label0[0,:,:].unsqueeze(0)  # 1, H, W
            label0 = label0 / torch.max(label0)

        if label1.shape[0] == 3:
            label1 = label1[0,:,:].unsqueeze(0)  # 1, H, W
            label1 = label1 / torch.max(label1)
        
        label = torch.stack([label0, label1], dim=0)  # (2 1 H W)

        sample["label"] = label
        return sample


class B_SalObjDataset(Dataset):
    def __init__(self, img_name_list, lbl_name_list, border_lbl_name_list, idx_to_path, key_dir, transform=None):

        self.image_name_list = img_name_list
        self.label_name_list = lbl_name_list
        self.border_lbl_name_list = border_lbl_name_list
        self.transform = transform

        self.idx_to_path = idx_to_path  # {"idx":"path", ...}
        self.key_idx_list = []
        with open(key_dir, 'r') as f:
            line = f.readline()  # 读取第一行
            self.key_idx_list = [int(num) for num in line.split()] 

    def __len__(self):
        return len(self.image_name_list)

    def __getitem__(self, idx):
        
        # print("idx:", idx)
        image = cv2.imread(self.image_name_list[idx])
        # print(self.image_name_list[idx])

        imidx = np.array([idx])

        label = cv2.imread(self.label_name_list[idx])
        _, label = cv2.threshold(label, 127, 255, cv2.THRESH_BINARY)

        border_label = cv2.imread(self.border_lbl_name_list[idx])
        _, border_label = cv2.threshold(border_label, 127, 255, cv2.THRESH_BINARY)

        if np.max(label)==0 or np.max(border_label)==0:
            print(self.image_name_list[idx], "\n", self.label_name_list[idx], "\n", self.border_lbl_name_list[idx])
        label = [label, border_label]

        key_idx = self.key_idx_list[idx]
        key_path = self.idx_to_path[key_idx]
        key_pred = cv2.imread(key_path)   #(256, 256, 3)


        sample = {'imidx': imidx, 'image': image, 'label': label, "key_frame": key_pred}

        if self.transform:
            sample = self.transform(sample)

        return sample
