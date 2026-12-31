import torch
import torchvision

class CustomCNN(torch.nn.Module):
    def __init__(self, channels = (32,64,128,256), hidden_dim = 128,dropout = 0.3, in_channels = 3,kernel_size=3,pad=1):
        super().__init__()

        #features extraction
        blocks = []
        prev_ch = in_channels
        for out_ch in channels:
            layer=[]
            layer.append(torch.nn.Conv2d(prev_ch,out_ch,kernel_size,padding=pad,bias=False))
            layer.append(torch.nn.BatchNorm2d(out_ch))
            layer.append(torch.nn.ReLU(inplace=False)) #inplace = False for layer extractions
            layer.append(torch.nn.MaxPool2d(kernel_size=2)) #sperate H and W in half
            prev_ch = out_ch
            blocks.append(torch.nn.Sequential(*layer))
        self.features = torch.nn.Sequential(*blocks)
        
        # make the network indepndent on img size
        self.pool = torch.nn.AdaptiveAvgPool2d((1,1))

        #classifier
        layers = [torch.nn.Flatten()]
        if hidden_dim:
            layers.append(torch.nn.Linear(channels[-1],hidden_dim))
            layers.append(torch.nn.ReLU())
            layers.append(torch.nn.Dropout(dropout))
            layers.append(torch.nn.Linear(hidden_dim,1))
        else:
            layers.append(torch.nn.Dropout(dropout))
            layers.append(torch.nn.Linear(channels[-1],1))

        self.classifier = torch.nn.Sequential(*layers)

    def forward(self,x):
        x = self.features(x)
        x = self.pool(x)
        logits = self.classifier(x)
        return logits


def buildResNet18(mode):
    if mode not in ('frozen', 'partial', 'full'):
        raise ValueError("argument must be from teh set ('frozen', 'partial', 'full')")
    model = torchvision.models.resnet18(weights='DEFAULT')
    if mode in ('frozen', 'partial'): 
        for param in model.parameters():
            param.requires_grad=False
        if  mode=='partial':
            model.layer4.requires_grad_(True)
    num_classes=1
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features,num_classes)
    return model


def build_model(cfg):
    if cfg.model_name == 'custom_cnn':
        model = CustomCNN(**cfg.hyperparams)
    elif cfg.model_name == 'resnet18':
        model = buildResNet18(cfg.hyperparams.get('train_mode', 'frozen'))
    else:
        raise ValueError('set model name to either "custom_cnn" or "resnet18' )
    return model

def count_params(model):
    total=0
    trainable=0
    for p in model.parameters():
        total+=p.numel()
        if p.requires_grad==True:
            trainable+=p.numel()
    return total,trainable