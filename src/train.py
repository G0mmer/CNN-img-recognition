import torch
import numpy as np
import json

from src.data import set_seed
from src.data import create_data_loaders
from src.models import build_model
 


class Metrics():
    def __init__(self):
        self.loss_sum= 0
        self.TP=0
        self.TN=0
        self.FP=0
        self.FN=0
        self.n=0

    def measure(self,logits,yb,loss):
        self.loss_sum += loss.item() * len(yb)
        logits_val = logits>=0.0

        self.TP += ((logits_val== yb) & (logits_val>=0.5)).sum().item()
        self.TN += ((logits_val== yb) & (logits_val<0.5)).sum().item()
        self.FP += ((logits_val!= yb) & (logits_val>=0.5)).sum().item()
        self.FN += ((logits_val!= yb) & (logits_val<0.5)).sum().item()
        self.n += len(yb)

    def calcualte_KS_calibration(self):
        return None

    def give_metrics(self):
        return {'loss':self.loss_sum/self.n, 'acc':(self.TP+self.TN)/self.n, 'f1': 2*self.TP/(2*self.TP+self.FP+self.FN+2e-10)}
    def give_metrics_report(self):
        return {'loss':self.loss_sum/self.n, 'acc':(self.TP+self.TN)/self.n, 'f1': 2*self.TP/(2*self.TP+self.FP+self.FN+2e-10)}
def evaluate(model, loader, loss_fn,device):
        model.eval()
        metrics=Metrics()
        with torch.no_grad():
            for xb,yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb).squeeze(1)
                batch_loss = loss_fn(logits,yb)
                metrics.measure(logits,yb,batch_loss)
        return metrics.give_metrics()


def train_one_epoch(model,training_loader,optimizer,loss_fn,device):
    metrics=Metrics()
    model.train(True)
    for x,y in training_loader:
        x,y =x.to(device),y.to(device)
        optimizer.zero_grad()
        logits =model(x).squeeze(1)
        loss=loss_fn(logits,y)
        metrics.measure(logits,y,loss)
        loss.backward()
        optimizer.step()

    return metrics.give_metrics()


def run_experiment(cfg):
    HISTORY={
        'train_loss':[],
        'train_acc' : [],
        'train_f1' : [],
        'val_loss':[],
        'val_acc': [],
        'val_f1': [],
        'lr': []
    }
    genertaor=set_seed(cfg.seed)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    cfg.save()
    train_loader,val_loader,test_loader,class_weight=create_data_loaders(cfg)
    model = build_model(cfg)
    model.to(device)
    
    def get_state():
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(state, cfg.run_dir / "best_model.pt")
        return state
    
    if class_weight is not None:
        class_weight=class_weight.to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=class_weight)
    optimizer=torch.optim.AdamW(model.parameters() ,lr=cfg.lr,weight_decay=cfg.weight_decay)
    scheduler = build_scheduler(optimizer, cfg)
    stoper = Early_stop(cfg.early_stopping_patience,cfg.early_stopping_min_delta)
    for epoch in range(cfg.max_epochs):
        train_result=train_one_epoch(model,train_loader,optimizer,loss_fn,device)
        val_result = evaluate(model,val_loader,loss_fn,device)
        current_lr=optimizer.param_groups[0]['lr']
        HISTORY['lr'].append(current_lr)
        stoper.step(val_result['loss'],get_state)
        print(f"Epoch number: {epoch}, train loss: {train_result['loss']:.4f}, validation loss: {val_result['loss']:.4f}, current lr: {current_lr:.2e}")
        for name in ('loss','acc', 'f1'):
            HISTORY[f'train_{name}'].append(train_result[name])
            HISTORY[f'val_{name}'].append(val_result[name])
        if scheduler:
            if cfg.scheduler == 'plateau':
                scheduler.step(val_result['loss'])
            else:
                scheduler.step()
        if stoper.stop_flag:
            break


    torch.save(stoper.best_state,cfg.run_dir/"best_model.pt")
    with (cfg.run_dir / 'history.json').open('w', encoding='utf-8') as f:
        json.dump(HISTORY,f,indent=2)
    return HISTORY
    
   

class Early_stop:
    def __init__(self,patience,min_delta,metric='loss'):
        if metric not in ('loss','acc') or patience < 1 or min_delta < 0:
            raise ValueError("Use loss/acc, positive patience and nonnegative min_delta.")
        self.patience,self.min_delta,self.metric_type=patience,min_delta,metric
        self.best_metric=np.inf if metric == 'loss' else -np.inf
        self.reference=self.best_metric
        self.best_state,self.best_epoch=None,None
        self.patience_counter,self.epoch=0,0
        self.stop_flag=False

    def step(self,metric,get_state):
        if not np.isfinite(metric):
            raise FloatingPointError("The validation metric is not finite.")
        self.epoch+=1
        improved=metric < self.best_metric if self.metric_type == 'loss' else metric > self.best_metric
        if improved:
            self.best_metric=metric
            self.best_state=get_state()
            self.best_epoch=self.epoch
        significant=(metric < self.reference-self.min_delta if self.metric_type == 'loss'
                     else metric > self.reference+self.min_delta)
        if significant:
            self.reference=metric
            self.patience_counter=0
        else:
            self.patience_counter+=1
        self.stop_flag=self.patience_counter >= self.patience
        return self.stop_flag


def build_scheduler(optimizer,cfg):
    if cfg.scheduler=='none':
        return None
    elif cfg.scheduler == 'cosine':
        T_max = cfg.scheduler_params.get('T_max',cfg.max_epochs)
        eta_min =cfg.scheduler_params.get('eta_min',1e-6)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max,eta_min)
    elif cfg.scheduler == 'plateau':
        mode = cfg.scheduler_params.get('mode',"min")
        factor = cfg.scheduler_params.get('factor',0.3)
        patience =cfg.scheduler_params.get('patience',1)
        min_lr = cfg.scheduler_params.get('min_lr',1e-6)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode,factor,patience,min_lr=min_lr)
    