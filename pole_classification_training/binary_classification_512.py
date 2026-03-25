

import os
import shutil
import argparse
import random
import numpy as np
from glob import glob
from tqdm import tqdm
import json
import datetime

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.utils import save_image
from sklearn.model_selection import train_test_split
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.classification import MulticlassAccuracy, MulticlassAUROC, MulticlassPrecision, MulticlassRecall, MulticlassF1Score
import timm

# ========== ARGS ==========
parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', type=str, default='/drive2/Workspace/Athmika/pole_classification/pole_classification_training/sorted_output')
parser.add_argument('--val_split', type=float, default=0.2)
parser.add_argument('--epochs', type=int, default=40)
parser.add_argument('--batch_size', type=int, default=16)  # FIXED: Increased from 8
parser.add_argument('--lr', type=float, default=5e-6)  # FIXED: Adjusted for larger batch
parser.add_argument('--img_size', type=int, default=512)
parser.add_argument('--model_name', type=str, default='convnextv2_huge.fcmae_ft_in22k_in1k_512')
parser.add_argument('--patience', type=int, default=10)
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--label_smoothing', type=float, default=0.05)  # FIXED: Reduced from 0.1
parser.add_argument('--warmup_steps', type=int, default=500)  # FIXED: Use fixed steps, not epochs
args = parser.parse_args()

# ========== SETUP ==========
torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)
torch.backends.cudnn.benchmark = True

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ========== DIRECTORIES ==========
CHECKPOINT_DIR = "/drive2/Workspace/Athmika/pole_classification/pole_classification_training/checkpoints_fixed"
LOGS_DIR = "/drive2/Workspace/Athmika/pole_classification/pole_classification_training/training_logs_fixed"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
run_id = f"{args.model_name}_{timestamp}"

MODEL_SAVE_PATH = os.path.join(CHECKPOINT_DIR, f"best_model_{run_id}.pth")
LOGDIR = os.path.join(LOGS_DIR, f"tensorboard_{run_id}")
writer = SummaryWriter(log_dir=LOGDIR)

log_file = os.path.join(LOGS_DIR, f"training_log_{run_id}.txt")

def log_message(message):
    """Log message to both console and file"""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_message = f"[{timestamp}] {message}"
    print(full_message)
    with open(log_file, 'a') as f:
        f.write(full_message + '\n')

log_message(f" Starting training run: {run_id}")
log_message(f"Configuration: {vars(args)}")

# ========== IMAGENET NORMALIZATION ==========
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ========== TRANSFORMS ==========
train_transforms = transforms.Compose([
    transforms.Resize((args.img_size, args.img_size)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

val_transforms = transforms.Compose([
    transforms.Resize((args.img_size, args.img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

# ========== LOAD & SPLIT DATA ==========
full_dataset_no_transform = datasets.ImageFolder(args.data_dir)
class_names = full_dataset_no_transform.classes

train_idx, temp_idx = train_test_split(
    range(len(full_dataset_no_transform)),
    test_size=0.2,
    stratify=full_dataset_no_transform.targets,
    random_state=args.seed
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.5,
    stratify=[full_dataset_no_transform.targets[i] for i in temp_idx],
    random_state=args.seed
)

log_message(f"Dataset sizes: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")
log_message(f"Class names: {class_names}")
log_message(f"Class to index mapping: {full_dataset_no_transform.class_to_idx}")

train_ds = torch.utils.data.Subset(
    datasets.ImageFolder(args.data_dir, transform=train_transforms),
    train_idx
)
val_ds = torch.utils.data.Subset(
    datasets.ImageFolder(args.data_dir, transform=val_transforms),
    val_idx
)
test_ds = torch.utils.data.Subset(
    datasets.ImageFolder(args.data_dir, transform=val_transforms),
    test_idx
)

# ========== BALANCED SAMPLER ==========
labels = [full_dataset_no_transform[i][1] for i in train_idx]
class_sample_counts = np.bincount(labels)
weights = 1. / class_sample_counts
samples_weights = [weights[label] for label in labels]
sampler = WeightedRandomSampler(samples_weights, num_samples=len(samples_weights), replacement=True)

# ========== DATALOADERS ==========
train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers)
val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

log_message(f"Data loaders created: Train batches={len(train_loader)}, Val batches={len(val_loader)}, Test batches={len(test_loader)}")

# ========== DATA SANITY CHECK ==========
log_message("Performing data sanity check...")
sample_batch_x, sample_batch_y = next(iter(train_loader))
log_message(f"Sample batch shape: {sample_batch_x.shape}, Labels: {sample_batch_y.tolist()[:5]}...")
log_message(f"Class distribution in batch: {torch.bincount(sample_batch_y)}")

# ========== MODEL ==========
# FIXED: Changed num_classes from 1 to 2 for CrossEntropyLoss
model = timm.create_model(args.model_name, pretrained=True, num_classes=2)
model = model.to(DEVICE)
log_message(f"Model loaded: {args.model_name} with num_classes=2")

# FIXED: Changed from BCEWithLogitsLoss to CrossEntropyLoss with label smoothing
criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
scaler = torch.amp.GradScaler()

# ========== LEARNING RATE SCHEDULER ==========
# FIXED: Use fixed warmup steps instead of epochs
total_steps = len(train_loader) * args.epochs
warmup_steps = args.warmup_steps

def get_lr_lambda(current_step):
    if current_step < warmup_steps:
        # Linear warmup from 0.1 to 1.0
        return 0.1 + 0.9 * float(current_step) / float(max(1, warmup_steps))
    else:
        # Cosine annealing
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

scheduler = optim.lr_scheduler.LambdaLR(optimizer, get_lr_lambda)
log_message(f"Scheduler configured: warmup_steps={warmup_steps}, total_steps={total_steps}")

# ========== METRICS ==========
# FIXED: Changed from BinaryAccuracy to MulticlassAccuracy
accuracy = MulticlassAccuracy(num_classes=2).to(DEVICE)
auroc = MulticlassAUROC(num_classes=2).to(DEVICE)
precision = MulticlassPrecision(num_classes=2, average='weighted').to(DEVICE)
recall = MulticlassRecall(num_classes=2, average='weighted').to(DEVICE)
f1 = MulticlassF1Score(num_classes=2, average='weighted').to(DEVICE)

# ========== TRAINING LOOP ==========
best_auc = 0.0
best_f1 = 0.0
patience_counter = 0
global_step = 0

start_time = datetime.datetime.now()

training_history = {
    'epochs': [],
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': [],
    'val_auc': [],
    'val_f1': [],
    'learning_rates': []
}

log_message("🎯 Starting training...")

for epoch in range(args.epochs):
    model.train()
    total_loss, total_acc = 0.0, 0.0

    for batch_idx, (x, y) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} - Train")):
        x = x.to(DEVICE)
        y = y.to(DEVICE).long()
        
        optimizer.zero_grad()
        with torch.amp.autocast(device_type='cuda'):
            logits = model(x)
            loss = criterion(logits, y)
        
        scaler.scale(loss).backward()
        
        # FIXED: Correct gradient clipping order
        scaler.unscale_(optimizer)  # Unscale gradients first
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Then clip
        scaler.step(optimizer)  # Then step
        scaler.update()  # Then update scaler
        
        scheduler.step()
        
        # FIXED: This should be INSIDE the batch loop (add proper indentation)
        preds = torch.softmax(logits, dim=1)
        total_loss += loss.item()
        total_acc += accuracy(preds, y).item()
        global_step += 1

    avg_train_loss = total_loss / len(train_loader)
    avg_train_acc = total_acc / len(train_loader)
    current_lr = optimizer.param_groups[0]['lr']
    
    # ========== VALIDATION ==========
    model.eval()
    val_loss, val_acc, val_auc = 0.0, 0.0, 0.0
    val_precision, val_recall, val_f1 = 0.0, 0.0, 0.0
    
    with torch.no_grad():
        for x, y in tqdm(val_loader, desc="Validation"):
            x = x.to(DEVICE)
            y = y.to(DEVICE).long()
            
            with torch.amp.autocast(device_type='cuda'):
                logits = model(x)
                loss = criterion(logits, y)
            
            preds = torch.softmax(logits, dim=1)
            val_loss += loss.item()
            val_acc += accuracy(preds, y).item()
            val_auc += auroc(preds, y).item()
            val_precision += precision(preds, y).item()
            val_recall += recall(preds, y).item()
            val_f1 += f1(preds, y).item()

    avg_val_loss = val_loss / len(val_loader)
    avg_val_acc = val_acc / len(val_loader)
    avg_val_auc = val_auc / len(val_loader)
    avg_val_precision = val_precision / len(val_loader)
    avg_val_recall = val_recall / len(val_loader)
    avg_val_f1 = val_f1 / len(val_loader)
    
    # ========== LOGGING ==========
    writer.add_scalar("Train/Loss", avg_train_loss, epoch)
    writer.add_scalar("Train/Accuracy", avg_train_acc, epoch)
    writer.add_scalar("Train/LearningRate", current_lr, epoch)
    writer.add_scalar("Val/Loss", avg_val_loss, epoch)
    writer.add_scalar("Val/Accuracy", avg_val_acc, epoch)
    writer.add_scalar("Val/AUC", avg_val_auc, epoch)
    writer.add_scalar("Val/Precision", avg_val_precision, epoch)
    writer.add_scalar("Val/Recall", avg_val_recall, epoch)
    writer.add_scalar("Val/F1", avg_val_f1, epoch)
    
    training_history['epochs'].append(epoch + 1)
    training_history['train_loss'].append(avg_train_loss)
    training_history['train_acc'].append(avg_train_acc)
    training_history['val_loss'].append(avg_val_loss)
    training_history['val_acc'].append(avg_val_acc)
    training_history['val_auc'].append(avg_val_auc)
    training_history['val_f1'].append(avg_val_f1)
    training_history['learning_rates'].append(current_lr)
    
    epoch_log = (f"Epoch {epoch+1}/{args.epochs} | LR: {current_lr:.2e} | "
                 f"Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc:.4f} | "
                 f"Val Loss: {avg_val_loss:.4f} | Val Acc: {avg_val_acc:.4f} | "
                 f"Val AUC: {avg_val_auc:.4f} | Val F1: {avg_val_f1:.4f}")
    log_message(epoch_log)

    # ========== CHECKPOINT MANAGEMENT ==========
    if avg_val_auc > best_auc:
        best_auc = avg_val_auc
        best_f1 = avg_val_f1
        patience_counter = 0
        
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_auc': best_auc,
            'best_f1': best_f1,
            'training_history': training_history,
            'args': vars(args),
            'class_names': class_names
        }
        
        torch.save(checkpoint, MODEL_SAVE_PATH)
        log_message(f"    Saved best model (AUC: {best_auc:.4f}, F1: {best_f1:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= args.patience:
            log_message(f"  Early stopping triggered at epoch {epoch+1}")
            break

# ========== SAVE TRAINING HISTORY ==========
history_path = os.path.join(LOGS_DIR, f"training_history_{run_id}.json")
with open(history_path, 'w') as f:
    json.dump(training_history, f, indent=2)
log_message(f" Training history saved: {history_path}")

# ========== FINAL TESTING ==========
log_message(" Loading best model and testing...")

checkpoint = torch.load(MODEL_SAVE_PATH)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Collect predictions for threshold tuning
all_preds = []
all_labels = []
all_probabilities = []

with torch.no_grad():
    for x, y in val_loader:
        x = x.to(DEVICE)
        logits = model(x)
        preds = torch.softmax(logits, dim=1).cpu().numpy()
        all_probabilities.extend(preds[:, 1])  # Probability of class 1 (not_measurable)
        all_labels.extend(y.numpy())
        all_preds.extend(np.argmax(preds, axis=1))

from sklearn.metrics import f1_score
thresholds = np.arange(0.1, 0.9, 0.05)
f1_scores = [f1_score(all_labels, [1 if p > t else 0 for p in all_probabilities]) for t in thresholds]
optimal_threshold = thresholds[np.argmax(f1_scores)]
log_message(f"Optimal threshold: {optimal_threshold:.3f} (F1: {max(f1_scores):.4f})")

# ========== EVALUATE ON TEST SET ==========
log_message(f"Evaluating on test set with threshold={optimal_threshold:.3f}...")

test_preds = []
test_labels = []
test_probabilities = []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(DEVICE)
        logits = model(x)
        preds = torch.softmax(logits, dim=1).cpu().numpy()
        test_probabilities.extend(preds[:, 1])
        test_labels.extend(y.numpy())
        test_preds.extend(np.argmax(preds, axis=1))

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score

test_labels = np.array(test_labels)
test_preds = np.array(test_preds)
test_probabilities = np.array(test_probabilities)

test_accuracy = accuracy_score(test_labels, test_preds)
test_auc = roc_auc_score(test_labels, test_probabilities)

log_message(f"\n{'='*60}")
log_message(f"TEST SET RESULTS")
log_message(f"{'='*60}")
log_message(f"Accuracy: {test_accuracy:.4f}")
log_message(f"AUC: {test_auc:.4f}")
log_message(f"\nClassification Report:\n{classification_report(test_labels, test_preds, target_names=class_names, digits=4)}")

cm = confusion_matrix(test_labels, test_preds)
log_message(f"\nConfusion Matrix:\n{cm}")

# Save results
results_path = os.path.join(LOGS_DIR, f"final_results_{run_id}.json")
results = {
    'best_auc': float(best_auc),
    'best_f1': float(best_f1),
    'test_accuracy': float(test_accuracy),
    'test_auc': float(test_auc),
    'optimal_threshold': float(optimal_threshold),
    'training_time': str(datetime.datetime.now() - start_time)
}

with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)

log_message(f"\n   Training complete! Results saved to {results_path}")
writer.close()