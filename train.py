"""
train.py - Transfer learning: ResNet50 on the Stanford Cars dataset (196 classes)
================================================================================

Designed to run on a cloud GPU (e.g. Google Colab). It fine-tunes a
torchvision ResNet50 on the `tanganke/stanford_cars` Hugging Face dataset
and saves a single checkpoint to `models/car_resnet50.pth` containing:

    {
        "model_state":  <state_dict>,          # fine-tuned ResNet50 weights
        "classes":      [<196 label strings>], # class index -> car name mapping
        "backbone":     "resnet50",
        "img_size":     224,
        "val_acc_top1": <best top-1 accuracy>,
    }

The class-mapping list is what `app.py` uses to translate a model
prediction (an integer index) back into a human-readable car name such as
"Ferrari 458 Italia Coupe 2012".

Usage (Google Colab, GPU runtime):
    !pip install torch torchvision datasets
    !python train.py

After training, download `models/car_resnet50.pth` from the Colab machine
and place it in the local `models/` folder of this project to unlock the
Photo Recognition mode in `app.py`.

NOTE: this script downloads the image dataset on its own when executed on
the training machine - it is *not* meant to be run on your local machine.
"""

import os
import time

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from datasets import load_dataset

OUTPUT_DIR = 'models/car_resnet50.pth'
DATASET_ID = 'tanganke/stanford_cars'  # Hugging Face hub dataset (196 classes)
NUM_CLASSES = 196
IMG_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

data_transform = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7,1)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ]),

    'eval': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
}

class CarsDataset(Dataset):
    def __init__(self, hf_data, tf):
        self.hf_data = hf_data
        self.tf = tf

    def __len__(self):
        return len(self.hf_data)

    def __getitem__(self, index):
        item = self.hf_data[index]
        img = item['image'].convert('RGB')
        return {'pixel':self.tf(img), 'image':int(item['label1'])}


EPOCH_HEAD = 5
EPOCH_FULL = 10
BATCH_SIZE = 64

#Build Model
def build_model(num_classes: int, device) -> nn.Module: 
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)
    return model

def freeze(model: nn.Module):
    for name, param in model.named_parameters():
        if not name.startswith('fc.'):
            param.requires_grad = False

def unfreeze(model: nn.Module):
    for param in model.parameters():
        param.requires_grad = True

#Train Model
def train_one_epoch(model: nn.Module, loader, device, criteria, optimizer, scaler, amp_enabled):
    model.train()
    total_loss = seen = 0
    for batch in loader:
        images, labels = batch['image'].to(device), batch['label'].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=amp_enabled):
            output = model(images)
            loss = criteria(output, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * labels.size(0) 
        seen += labels.size(0)

    avg_loss = total_loss/seen
    return avg_loss

def evaluate(model: nn.Module, loader, device):
    model.eval()
    correct1 = correct5 = total = 0
    with torch.no_grad():
        for batch in loader:
            images, labels = batch['image'].to(device), batch['label'].to(device)

            output = model(images)
            predict = output.argmax(dim=1)
            _, top5 = output.topk(5, dim=1)

            correct1 += (labels==predict).sum().item()
            correct5 += (labels==top5.view(-1,1)).any(dim=1).sum().item()
            total += labels.size(0)
    return correct1/total, correct5/total

def run_stage(stage_name, model: nn.Module, train_loader, eval_loader, device, criteria, optimizer, scaler, scheduler, amp_enabled, epochs):
    print(f'=== {stage_name} ===')

    best_acc = 0.0
    for epoch in range(epochs):
        t0 = time.time()
        avg_loss = train_one_epoch(model, train_loader, device, criteria, optimizer, scaler, amp_enabled=amp_enabled)
        scheduler.step()

        acc1, acc5 = evaluate(model, eval_loader, device)
        print(f'[{stage_name}] epoch {epoch+1}/{epochs} | '
                f'avg loss: {avg_loss:.4f} | '
                f'val 1 accuracy: {acc1}, val 5 of accuracy: {acc5} | '
                f'{time.time()-t0}s')
        
        best_acc = max(best_acc, acc1)
    return best_acc



def main():
    raw = load_dataset(DATASET_ID)

    class_names = raw['train'].features['label'].names
    num_classes = len(class_names)
    assert num_classes == NUM_CLASSES

    train_ds = CarsDataset(raw['train'], data_transform['train'])
    eval_ds = CarsDataset(raw['test'], data_transform['eval'])

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2)
    eval_loader = DataLoader(eval_ds, batch_size=64, shuffle=False, num_workers=2)


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = (device.type=='cuda')
    amp_enabled = (device.type=='cuda')


    model = build_model(num_classes, device)

    criteria = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)

    #Head training
    freeze(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCH_HEAD)
    run_stage('Head Training', model, train_loader, eval_loader, device, criteria, optimizer, scaler, scheduler, amp_enabled=amp_enabled, epochs=EPOCH_HEAD)

    #Full fine-tuning training
    unfreeze(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCH_FULL)
    best_acc = run_stage('Full Training', model, train_loader, eval_loader, device, criteria, optimizer, scaler, scheduler, amp_enabled=amp_enabled, epochs=EPOCH_FULL)


    os.makedirs(os.path.dirname(OUTPUT_DIR) or '.', exist_ok=True)
    checkpoint = {
        'model_state': model.state_dict(),
        'classes': class_names,
        'backbone': 'resnet50',
        'img_size': IMG_SIZE,
        'imagenet_mean': IMAGENET_MEAN,
        'imagenet_std': IMAGENET_STD,
        'val_acc_top1': best_acc,
        'dataset': DATASET_ID,
    }
    torch.save(checkpoint, OUTPUT_DIR)
    print(f"\nSaved checkpoint -> {OUTPUT_DIR}")

if __name__ == '__main__':
    main()