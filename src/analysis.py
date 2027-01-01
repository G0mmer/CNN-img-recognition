import json
from dataclasses import fields
from pathlib import Path

import torch

from src.augmentation import transform_and_augment
from src.config import ExperimentConfig
from src.models import build_model


def load_run_model(run_dir, device):
    run_dir = Path(run_dir)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    with (run_dir / "config.json").open("r", encoding="utf-8") as f:
        raw_cfg = json.load(f)

    valid_fields = {f.name for f in fields(ExperimentConfig)}
    filtered_cfg = {k: v for k, v in raw_cfg.items() if k in valid_fields}

    if "img_size" in filtered_cfg:
        filtered_cfg["img_size"] = tuple(filtered_cfg["img_size"])
    if "hyperparams" in filtered_cfg and "channels" in filtered_cfg["hyperparams"]:
        filtered_cfg["hyperparams"]["channels"] = tuple(filtered_cfg["hyperparams"]["channels"])

    cfg = ExperimentConfig(**filtered_cfg)

    model = build_model(cfg)
    state_dict = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    _, eval_transform = transform_and_augment(cfg.aug_name, cfg.img_size, cfg.normalization)
    return model, cfg, eval_transform

def get_target_layers(model,cfg,select_block=0):
    if cfg.model_name == "custom_cnn":
        conv_layer = model.features[-1]
        embedings = model.pool
        selected_block = model.features[select_block] if select_block else None
    elif cfg.model_name == "resnet18":
        conv_layer = model.layer4[-1]
        embedings = model.avgpool
        selected_block = model.layer4[select_block] if select_block else None
    else:
        raise ValueError(f'{cfg.model_name} not recognized, must be "custom_cnn" or "resnet18"')
    return conv_layer,embedings,selected_block

def evaluate_predictions(model, loader, device):
    model.eval()
    with torch.inference_mode():
        for x,y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            probs = torch.sigmoid(logits)
            pred_labels = logits>0.5
            