#!/usr/bin/env python3
"""
GPU-Optimized ISL Training Script
- Advanced training techniques to prevent bias
- GPU memory optimization
- Comprehensive validation
- Early stopping and best model saving
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import time
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Add models to path
sys.path.append('models')
from r2plus1d_resnet import r2plus1d_resnet18, r2plus1d_resnet34, r2plus1d_resnet50, count_parameters

class ISLDataset(Dataset):
    """
    PyTorch Dataset for ISL video sequences
    """
    def __init__(self, X, y, transform=None, augment=False):
        self.X = X
        self.y = y
        self.transform = transform
        self.augment = augment
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        # Get video sequence: (T, H, W, C)
        video = self.X[idx]
        label = self.y[idx]
        
        # Convert to tensor and reorder dimensions to (C, T, H, W)
        video_tensor = torch.from_numpy(video).float()
        video_tensor = video_tensor.permute(3, 0, 1, 2)  # (C, T, H, W)
        
        # Apply augmentation if requested
        if self.augment and torch.rand(1) > 0.5:
            video_tensor = self._apply_augmentation(video_tensor)
        
        return video_tensor, torch.tensor(label, dtype=torch.long)
    
    def _apply_augmentation(self, video_tensor):
        """Apply random augmentations"""
        # Random horizontal flip
        if torch.rand(1) > 0.5:
            video_tensor = torch.flip(video_tensor, dims=[3])  # Flip width
        
        # Random brightness/contrast
        if torch.rand(1) > 0.5:
            brightness_factor = 0.8 + (1.2 - 0.8) * torch.rand(1)  # Random between 0.8 and 1.2
            video_tensor = torch.clamp(video_tensor * brightness_factor, 0, 1)
        
        return video_tensor

class GPUISLTrainer:
    def __init__(self, 
                 data_dir='data/processed',
                 checkpoint_dir='checkpoints',
                 architecture='resnet18',
                 batch_size=8,
                 learning_rate=1e-3,
                 num_epochs=100,
                 early_stopping_patience=15):
        """
        GPU-optimized ISL trainer
        """
        self.data_dir = data_dir
        self.checkpoint_dir = checkpoint_dir
        self.architecture = architecture
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.early_stopping_patience = early_stopping_patience
        
        # GPU setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Using device: {self.device}")
        
        if torch.cuda.is_available():
            print(f"🔥 GPU: {torch.cuda.get_device_name(0)}")
            print(f"🔥 GPU Memory: {torch.cuda.get_device_properties(0).total_memory // 1024**3}GB")
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
    def load_data(self):
        """Load preprocessed data"""
        print("📂 Loading preprocessed data...")
        
        # Load data
        X_train = np.load(os.path.join(self.data_dir, 'X_train.npy'))
        y_train = np.load(os.path.join(self.data_dir, 'y_train.npy'))
        X_val = np.load(os.path.join(self.data_dir, 'X_val.npy'))
        y_val = np.load(os.path.join(self.data_dir, 'y_val.npy'))
        X_test = np.load(os.path.join(self.data_dir, 'X_test.npy'))
        y_test = np.load(os.path.join(self.data_dir, 'y_test.npy'))
        
        # Load word mapping
        with open(os.path.join(self.data_dir, 'word_to_label.json'), 'r') as f:
            self.word_to_label = json.load(f)
        
        self.label_to_word = {v: k for k, v in self.word_to_label.items()}
        self.num_classes = len(self.word_to_label)
        
        print(f"✅ Data loaded:")
        print(f"   Train: {X_train.shape} samples")
        print(f"   Val:   {X_val.shape} samples") 
        print(f"   Test:  {X_test.shape} samples")
        print(f"   Classes: {self.num_classes}")
        
        # Create datasets
        self.train_dataset = ISLDataset(X_train, y_train, augment=True)
        self.val_dataset = ISLDataset(X_val, y_val, augment=False)
        self.test_dataset = ISLDataset(X_test, y_test, augment=False)
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True, 
            num_workers=4,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        self.val_loader = DataLoader(
            self.val_dataset, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=4,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        self.test_loader = DataLoader(
            self.test_dataset, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=4,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    def create_model(self):
        """Create R(2+1)D ResNet model"""
        print(f"🏗️ Creating {self.architecture} model...")
        
        if self.architecture == 'resnet18':
            self.model = r2plus1d_resnet18(num_classes=self.num_classes)
        elif self.architecture == 'resnet34':
            self.model = r2plus1d_resnet34(num_classes=self.num_classes)
        elif self.architecture == 'resnet50':
            self.model = r2plus1d_resnet50(num_classes=self.num_classes)
        else:
            raise ValueError(f"Architecture {self.architecture} not supported")
        
        self.model = self.model.to(self.device)
        
        # Count parameters
        total_params, trainable_params = count_parameters(self.model)
        print(f"📊 Model parameters:")
        print(f"   Total: {total_params:,}")
        print(f"   Trainable: {trainable_params:,}")
        
        return self.model
    
    def setup_training(self):
        """Setup loss function, optimizer, and scheduler"""
        # Loss function with class weights for imbalanced data
        train_labels = self.train_dataset.y
        class_counts = np.bincount(train_labels)
        class_weights = 1.0 / class_counts
        class_weights = class_weights / class_weights.sum() * len(class_weights)
        
        self.class_weights = torch.FloatTensor(class_weights).to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        
        # Optimizer with weight decay for regularization
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=self.learning_rate,
            weight_decay=1e-4
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min',
            factor=0.5,
            patience=10
        )
        
        print("✅ Training setup complete")
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (videos, labels) in enumerate(self.train_loader):
            videos = videos.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(videos)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Print progress
            if batch_idx % 10 == 0:
                print(f'   Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}')
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self):
        """Validate for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for videos, labels in self.val_loader:
                videos = videos.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                outputs = self.model(videos)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'num_classes': self.num_classes,
            'word_to_label': self.word_to_label,
            'architecture': self.architecture
        }
        
        # Save latest checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, 'latest_checkpoint.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"✅ New best model saved (Val Loss: {val_loss:.4f})")
    
    def train(self):
        """Full training loop"""
        print("🚀 Starting training...")
        print("=" * 60)
        
        best_val_loss = float('inf')
        patience_counter = 0
        start_time = time.time()
        
        for epoch in range(self.num_epochs):
            epoch_start = time.time()
            
            print(f"\\nEpoch {epoch+1}/{self.num_epochs}")
            print("-" * 40)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate_epoch()
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Record history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            # Print epoch results
            epoch_time = time.time() - epoch_start
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Time: {epoch_time:.2f}s, LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Check for improvement
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(epoch, val_loss, is_best)
            
            # Early stopping
            if patience_counter >= self.early_stopping_patience:
                print(f"\\n⏹️ Early stopping triggered (patience: {self.early_stopping_patience})")
                break
        
        total_time = time.time() - start_time
        print(f"\\n🎉 Training completed in {total_time/60:.2f} minutes")
        print(f"📊 Best validation loss: {best_val_loss:.4f}")
    
    def evaluate_model(self):
        """Comprehensive model evaluation"""
        print("\\n🔍 Evaluating model on test set...")
        
        # Load best model
        best_model_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
        checkpoint = torch.load(best_model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for videos, labels in self.test_loader:
                videos = videos.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(videos)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate accuracy
        test_acc = 100 * np.sum(np.array(all_predictions) == np.array(all_labels)) / len(all_labels)
        print(f"🎯 Test Accuracy: {test_acc:.2f}%")
        
        # Classification report
        class_names = [self.label_to_word[i] for i in range(self.num_classes)]
        report = classification_report(all_labels, all_predictions, target_names=class_names)
        print("\\n📊 Classification Report:")
        print(report)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        # Plot confusion matrix
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save confusion matrix
        cm_path = os.path.join(self.checkpoint_dir, 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        print(f"💾 Confusion matrix saved to {cm_path}")
        plt.close()
        
        return test_acc, report, cm
    
    def plot_training_history(self):
        """Plot training history"""
        plt.figure(figsize=(15, 5))
        
        # Loss plot
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Val Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # Accuracy plot
        plt.subplot(1, 2, 2)
        plt.plot(self.train_accuracies, label='Train Acc')
        plt.plot(self.val_accuracies, label='Val Acc')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        
        # Save plot
        history_path = os.path.join(self.checkpoint_dir, 'training_history.png')
        plt.savefig(history_path, dpi=300, bbox_inches='tight')
        print(f"💾 Training history saved to {history_path}")
        plt.close()

def main():
    """Main training interface optimized for RTX 4090"""
    print("🔥 RTX 4090 Optimized ISL Training")
    print("=" * 50)
    
    # RTX 4090 Configuration - Using ResNet-18 (11M params) for stable training
    trainer = GPUISLTrainer(
        data_dir='data/processed',
        checkpoint_dir='checkpoints',
        architecture='resnet18',  # Changed to ResNet-18 with proper 11M parameters
        batch_size=4,  # Further reduced for safety
        learning_rate=1e-3,
        num_epochs=100,
        early_stopping_patience=15
    )
    
    # Load data
    trainer.load_data()
    
    # Create model
    trainer.create_model()
    
    # Setup training
    trainer.setup_training()
    
    # Train model
    trainer.train()
    
    # Evaluate model
    trainer.evaluate_model()
    
    # Plot training history
    trainer.plot_training_history()
    
    print("\\n🎉 Training pipeline completed!")

if __name__ == "__main__":
    main()
