""" The modul for performing the image augemntation, constructed as a Factory Function for four differnt type of augmentation:
-None: does not perform any augmentation, will be used as a basline method
-geometric: image tranformation preserving the label (eg. rotation, scaling, translation by the vector)
-photometric: simulation of other condtions of lighting or quality
-combined: combination of both geometric and photometric methods"""
import torch
from src.config import AUGMENTATION_NAMES, NORMALIZATION_TYPES, IMAGENET_MEAN,IMAGENET_STD
from torchvision.transforms import v2

def transform_and_augment(aug_name, img_size, normalization):
    validate_params(aug_name,normalization)    
    if aug_name =='none':
        aug_ops =[]
    elif aug_name =='geometric':
        aug_ops =geom_ops()
    elif aug_name == 'photometric':
        aug_ops = photo_ops()
    elif aug_name == 'combined':
        aug_ops = geom_ops()+ photo_ops()

    train_transform = base_start(img_size)+aug_ops+base_end(normalization)
    eval_transform = base_start(img_size)+ base_end(normalization)
   
    return (v2.Compose(train_transform),v2.Compose(eval_transform))

def validate_params(aug_name,normalization):
    if aug_name not in AUGMENTATION_NAMES: raise ValueError(f'Not recoginzed augemntation name: {aug_name}, must be from: {AUGMENTATION_NAMES}')
    if normalization not in NORMALIZATION_TYPES: raise ValueError(f'Not recoginzed normalization type name: {normalization}, must be from: {NORMALIZATION_TYPES}')

def base_end(normalization):
    out =[v2.ToDtype(torch.float32,scale=True)]
    if normalization == 'imagenet':
        out.append(v2.Normalize(mean=IMAGENET_MEAN,std=IMAGENET_STD))
    elif normalization == 'zero_one_centered':
        out.append(v2.Normalize(mean=(0.5,0.5,0.5),std=(0.5,0.5,0.5)))

    return out

def base_start(img_size):
    return [
           v2.ToImage(),
           v2.ToDtype(torch.uint8, scale=True),
           v2.Resize(img_size)
        ] 

def geom_ops(p_hor=0.5,deg=12,trans=(0.05,0.08),scl = (0.9,1.1)):
    return [
        v2.RandomHorizontalFlip(p=p_hor),
        v2.RandomAffine(degrees=deg,translate=trans,scale = scl )
    ]

def photo_ops(brig = 0.2, cont = 0.2, sat=0.2,hue_max=0.05,blur_prob=0.2,gray_scale_prob=0.1):
    return [
        v2.ColorJitter(brightness=brig,contrast=cont, saturation=sat,hue=hue_max),
        v2.RandomApply([v2.GaussianBlur(3,(0.1,1.5))], p=blur_prob),
        v2.RandomGrayscale(gray_scale_prob)
        ]

def denormalize(img_tens,normalization):
    if normalization not in NORMALIZATION_TYPES: raise ValueError(f'Not recoginzed normalization type name: {normalization}, must be from: {NORMALIZATION_TYPES}')
    if normalization == 'none':
        return torch.clip(img_tens, min=0.0, max=1.0)
    elif normalization == 'imagenet':
        mean=IMAGENET_MEAN
        std=IMAGENET_STD
    elif normalization == 'zero_one_centered':
        mean=(0.5,0.5,0.5)
        std=(0.5,0.5,0.5)

    mean_t = torch.tensor(mean,dtype=img_tens.dtype,device=img_tens.device).reshape(3,1,1)
    std_t = torch.tensor(std,dtype=img_tens.dtype,device=img_tens.device).reshape(3,1,1)
    result = img_tens*std_t+mean_t
    return torch.clip(result,min=0.0,max=1.0)