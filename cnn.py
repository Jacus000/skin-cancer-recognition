import torch
import math
from torch import nn
from pathlib import Path
import numpy as np
from glob import glob
import os
import pandas as pd
import cv2
from sklearn.model_selection import StratifiedGroupKFold
from tensor_loader import TensorLoader
from augmentation import Augmentations


DATA_DIR = Path(__file__).resolve().parent / 'data_imgs' / 'cancer_data'

# class ConvolutionalNN(nn.Module):
#     def __init__(self, pooling = 'max', ):
#         super().__init__()
#         layers = nn.Sequential(
#             nn.Conv2d(),
#             nn.AvgPool2d(),

#         )

#     def forward(self, x):
#         pass

def load_img(path, S=128):
    '''
    dataset images are in 4:3 scale so we want to keep it that way while scalling down
    '''
    im = cv2.imread(path)
    if im is None:
        return FileExistsError(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (S * 4 // 3, S), interpolation=cv2.INTER_AREA)

def split_by_lesion(y, groups, n_splits, seed):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest, held = next(sgkf.split(np.zeros(len(y)), y, groups))
    return rest, held


if __name__ == "__main__":
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
    print(device)

    meta_data_path = os.path.join(DATA_DIR, 'HAM10000_metadata.csv')
    data = pd.read_csv(meta_data_path, encoding='utf-8')

    cell_type_dict = {
        'nv': 'Melanocytic nevi',
        'mel': 'Melanoma',
        'bkl': 'Benign keratosis-like lesions ',
        'bcc': 'Basal cell carcinoma',
        'akiec': 'Actinic keratoses',
        'vasc': 'Vascular lesions',
        'df': 'Dermatofibroma'
    }
    images_dict = {os.path.splitext(os.path.basename(x))[0] : x for x in glob(os.path.join(DATA_DIR, '*', '*.jpg'))}

    data['cell_type'] = data['dx'].map(cell_type_dict.get)
    data['path'] = data['image_id'].map(images_dict.get)
    data['cell_type_id'] = pd.Categorical(data['cell_type']).codes

    print(data.isnull().sum())
    data['age'] = data['age'].fillna((data['age'].mean()))

    y = data['cell_type_id'].values
    groups = data['lesion_id'].values

    trval_idx, test_idx = split_by_lesion(y, groups, n_splits=5, seed=42)
    tr, va = split_by_lesion(y[trval_idx], groups[trval_idx], n_splits=5, seed=42)
    train_idx, val_idx = trval_idx[tr], trval_idx[va] 

    data['split'] = 'train'
    data.loc[val_idx, 'split'] = 'val'
    data.loc[test_idx, 'split'] = 'test'
    print(pd.crosstab(data['dx'], data['split'], normalize='columns').round(3))

    # one time only:

    # S = 128    
    # X = np.stack([load_img(p, S) for p in data['path']])
    # X = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()

    # Xtr = X[train_idx].float() / 255
    # mean = Xtr.mean(dim=(0, 2, 3))
    # std  = Xtr.std(dim=(0, 2, 3))

    # torch.save({
    # 'X': X,
    # 'y': torch.tensor(y, dtype=torch.long),
    # 'train_idx': torch.tensor(train_idx), 'val_idx': torch.tensor(val_idx), 'test_idx': torch.tensor(test_idx),
    # 'mean': mean, 'std': std,
    # 'classes': list(pd.Categorical(data['cell_type']).categories),
    # }, f'ham_{S}.pt')
    # data.to_csv('ham_meta_split.csv', index=False)

    d = torch.load("ham_128.pt")
    train_loader = TensorLoader(d, "train", shuffle=True, random_crop=True, augment=Augmentations(), device=device)
    val_loader = TensorLoader(d, "val",  device=device)
    test_loader = TensorLoader(d, "test", device=device)









    


    





    

    
    
    

    
