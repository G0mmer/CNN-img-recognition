import torch
import numpy as np
import random
import json
import torchvision
from src.config import SPLITS_DIR, ExperimentConfig, DATA_DIR
from src.augmentation import transform_and_augment


class SelectAtribute:
    def __init__(self,idx):
        self.idx = idx

    def __call__(self,attrs):
        return attrs[self.idx].to(torch.float32)

def set_seed(seed,generator=False):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if generator:
        return np.random.default_rng(seed)
    else: return None

def construct_dictionary(train_ds,val_ds,test_ds):
    classes = {}
    train_prct=(train_ds.attr.to(float).sum(axis=0)/train_ds.attr.shape[0]).numpy()
    val_prct=(val_ds.attr.to(float).sum(axis=0)/val_ds.attr.shape[0]).numpy()
    test_prct=(test_ds.attr.to(float).sum(axis=0)/test_ds.attr.shape[0]).numpy()

    for i,name in enumerate(train_ds.attr_names[:len(train_ds.attr_names)-1]):
        classes[name] = {
                        'id':i,
                        'train':np.round(train_prct[i],3),
                        'val':np.round(val_prct[i],3),
                        'test': np.round(test_prct[i],3)}
    return classes


def new_subsets(train_size,val_size,max_train_sample,max_val_sample,seed):
    generator = set_seed(seed,generator=True)
    meta_split={
        'idx_train' : generator.choice(train_size,max_train_sample,replace=False).tolist() if max_train_sample else None,
        'idx_val' : generator.choice(val_size,max_val_sample,replace=False).tolist() if max_val_sample else None,
        'train_size': train_size,
        'val_size': val_size,
        'seed': seed
        }
    out_path = SPLITS_DIR/f'celeba_train{max_train_sample}_val{max_val_sample}_s{seed}.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w",encoding = 'utf-8') as f:
        json.dump(meta_split, f, indent=2, default=str)

def get_sample(train_size,val_size,max_train_sample,max_val_sample,seed):
    path = SPLITS_DIR/f'celeba_train{max_train_sample}_val{max_val_sample}_s{seed}.json'
    
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        
        new_subsets(train_size,val_size,max_train_sample,max_val_sample,seed)
    with path.open('r',encoding='utf-8') as f:
        data= json.load(f)
        return data['idx_train'],data['idx_val']



def create_data_loaders(cfg):
    idx_train,idx_val,class_weight = None,None,None
    pin = bool(torch.cuda.is_available())
    train_tf,val_tf = transform_and_augment(cfg.aug_name, cfg.img_size, cfg.normalization)
    
    train_ds = torchvision.datasets.CelebA(root=DATA_DIR, split='train', target_type='attr', transform=train_tf, download=False)
    target_idx =train_ds.attr_names.index(cfg.target_attr)
    target_tf = SelectAtribute(target_idx)
    train_ds.target_transform=target_tf
    val_ds   = torchvision.datasets.CelebA(root=DATA_DIR, split='valid', target_type='attr', transform=val_tf, target_transform=target_tf, download=False)
    test_ds  = torchvision.datasets.CelebA(root=DATA_DIR, split='test',  target_type='attr', transform=val_tf, target_transform=target_tf, download=False)
    
    if cfg.max_train_samples or cfg.max_val_samples:
        idx_train,idx_val= get_sample(len(train_ds.attr),len(val_ds.attr),cfg.max_train_samples,cfg.max_val_samples,cfg.seed)
    
    if cfg.use_pos_weight:
        if idx_train:
            labels = train_ds.attr[idx_train,target_idx]
        else:
            labels = train_ds.attr[:,target_idx]
        w = labels.sum(axis=0)/labels.shape[0]
        class_weight = (1-w)/w.to(torch.float32)            

    
    if idx_train:
        train_ds = torch.utils.data.Subset(train_ds, idx_train) 
    if idx_val:
        val_ds = torch.utils.data.Subset(val_ds, idx_val)

    train_loader = torch.utils.data.DataLoader(train_ds,cfg.batch_size,shuffle=True,num_workers=cfg.num_workers,pin_memory=pin,drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds,cfg.batch_size,shuffle=False,num_workers=cfg.num_workers,pin_memory=pin)
    test_loader = torch.utils.data.DataLoader(test_ds,cfg.batch_size,shuffle=False,num_workers=cfg.num_workers,pin_memory=pin)

    return train_loader,val_loader,test_loader,class_weight