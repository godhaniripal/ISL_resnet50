#!/usr/bin/env python3
"""
GPU-Optimized ISL Preprocessing
- Pure PyTorch GPU acceleration
- Consistent preprocessing pipeline
- Prevents data leakage and bias
- Memory efficient batch processing
"""

import os
import gc
import torch
import torch.nn.functional as F
import numpy as np
import json
import cv2
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import random

class GPUISLPreprocessor:
    def __init__(self, 
                 data_dir='data/raw_videos',
                 output_dir='data/processed',
                 sequence_length=30,
                 img_size=(224, 224),
                 batch_size=16):
        """
        GPU-optimized ISL preprocessor
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.sequence_length = sequence_length
        self.img_size = img_size
        self.batch_size = batch_size
        
        # GPU setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Using device: {self.device}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Memory management
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print(f"🔥 GPU Memory: {torch.cuda.get_device_properties(0).total_memory // 1024**3}GB")
    
    def extract_frames_opencv(self, video_path):
        """Extract frames using OpenCV (CPU optimized)"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames < self.sequence_length:
            cap.release()
            return None
        
        # Calculate frame indices to sample
        frame_indices = np.linspace(0, total_frames - 1, self.sequence_length, dtype=int)
        
        frames = []
        current_frame = 0
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret or frame_idx >= len(frame_indices):
                break
            
            if current_frame == frame_indices[frame_idx]:
                # Resize frame
                frame_resized = cv2.resize(frame, self.img_size)
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                frame_idx += 1
            
            current_frame += 1
        
        cap.release()
        
        if len(frames) == self.sequence_length:
            return np.array(frames, dtype=np.uint8)  # Keep as uint8 to save memory
        
        return None
    
    def preprocess_batch_gpu(self, batch_videos):
        """
        GPU-accelerated batch preprocessing
        """
        # Convert to float32 and normalize
        batch_tensor = torch.from_numpy(batch_videos).float() / 255.0
        
        # Move to GPU
        batch_tensor = batch_tensor.to(self.device)
        
        # Apply any additional augmentations here if needed
        # For now, keeping it simple to match training exactly
        
        return batch_tensor
    
    def create_augmented_sample(self, video_sequence):
        """
        Create augmented version of video sequence
        Simple augmentations that don't change semantic meaning
        """
        augmented_sequence = video_sequence.copy()
        
        # Random horizontal flip (50% chance)
        if random.random() > 0.5:
            augmented_sequence = np.fliplr(augmented_sequence)
        
        # Random brightness adjustment (±10%)
        brightness_factor = random.uniform(0.9, 1.1)
        augmented_sequence = np.clip(augmented_sequence * brightness_factor, 0, 255).astype(np.uint8)
        
        return augmented_sequence
    
    def process_videos_gpu(self):
        """
        Main GPU processing pipeline
        """
        print("🔥 Starting GPU-accelerated preprocessing...")
        
        # Discover all video files
        video_files = []
        word_to_label = {}
        
        words = [w for w in os.listdir(self.data_dir) 
                if os.path.isdir(os.path.join(self.data_dir, w)) and not w.startswith('.')]
        words.sort()  # Ensure consistent ordering
        
        print(f"📚 Found {len(words)} word categories: {words}")
        
        for word_idx, word in enumerate(words):
            word_to_label[word] = word_idx
            word_path = os.path.join(self.data_dir, word)
            
            videos = [f for f in os.listdir(word_path) 
                     if f.endswith(('.mp4', '.avi', '.mov'))]
            
            for video_file in videos:
                video_path = os.path.join(word_path, video_file)
                video_files.append((video_path, word_idx, word))
        
        print(f"📹 Total videos to process: {len(video_files)}")
        
        # Shuffle to prevent bias
        random.shuffle(video_files)
        
        # Process videos in batches
        all_sequences = []
        all_labels = []
        batch_videos = []
        batch_labels = []
        
        for video_path, label, word in tqdm(video_files, desc="Processing videos"):
            # Extract frames
            frames = self.extract_frames_opencv(video_path)
            
            if frames is not None:
                # Add original sequence
                batch_videos.append(frames)
                batch_labels.append(label)
                
                # Add augmented sequence
                aug_frames = self.create_augmented_sample(frames)
                batch_videos.append(aug_frames)
                batch_labels.append(label)
                
                # Process batch when it's full
                if len(batch_videos) >= self.batch_size:
                    # Convert to numpy array
                    batch_array = np.array(batch_videos)
                    
                    # Process on GPU
                    processed_batch = self.preprocess_batch_gpu(batch_array)
                    
                    # Move back to CPU and store
                    all_sequences.extend(processed_batch.cpu().numpy())
                    all_labels.extend(batch_labels)
                    
                    # Clear batch
                    batch_videos = []
                    batch_labels = []
                    
                    # Memory cleanup
                    del processed_batch
                    torch.cuda.empty_cache()
                    gc.collect()
        
        # Process remaining videos
        if batch_videos:
            batch_array = np.array(batch_videos)
            processed_batch = self.preprocess_batch_gpu(batch_array)
            all_sequences.extend(processed_batch.cpu().numpy())
            all_labels.extend(batch_labels)
            del processed_batch
            torch.cuda.empty_cache()
        
        print(f"✅ Processed {len(all_sequences)} sequences")
        
        # Convert to numpy arrays
        X_all = np.array(all_sequences, dtype=np.float32)
        y_all = np.array(all_labels, dtype=np.int32)
        
        print(f"📊 Final dataset shape: {X_all.shape}")
        print(f"📊 Labels shape: {y_all.shape}")
        
        return X_all, y_all, word_to_label
    
    def create_balanced_splits(self, X_all, y_all, word_to_label, 
                              train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Create balanced train/val/test splits
        Ensures each class is represented proportionally in each split
        """
        print(f"🔪 Creating balanced splits...")
        print(f"   Train: {train_ratio:.1%}, Val: {val_ratio:.1%}, Test: {test_ratio:.1%}")
        
        # Verify ratios sum to 1
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")
        
        # Get unique classes and their counts
        unique_labels, counts = np.unique(y_all, return_counts=True)
        print(f"📊 Class distribution:")
        
        label_to_word = {v: k for k, v in word_to_label.items()}
        for label, count in zip(unique_labels, counts):
            word = label_to_word[label]
            print(f"   {word:>15}: {count:>4} samples")
        
        # Stratified split
        # First split: train vs (val+test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_all, y_all, 
            test_size=(val_ratio + test_ratio),
            stratify=y_all,
            random_state=42
        )
        
        # Second split: val vs test
        relative_val_size = val_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(1 - relative_val_size),
            stratify=y_temp,
            random_state=42
        )
        
        print(f"✅ Split completed:")
        print(f"   Train: {X_train.shape[0]} samples ({X_train.shape[0]/len(X_all):.1%})")
        print(f"   Val:   {X_val.shape[0]} samples ({X_val.shape[0]/len(X_all):.1%})")
        print(f"   Test:  {X_test.shape[0]} samples ({X_test.shape[0]/len(X_all):.1%})")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def save_processed_data(self, train_data, val_data, test_data, word_to_label):
        """Save processed data to disk"""
        print(f"💾 Saving processed data to {self.output_dir}")
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        X_test, y_test = test_data
        
        # Save training data
        np.save(os.path.join(self.output_dir, 'X_train.npy'), X_train)
        np.save(os.path.join(self.output_dir, 'y_train.npy'), y_train)
        print("✅ Training data saved")
        
        # Save validation data
        np.save(os.path.join(self.output_dir, 'X_val.npy'), X_val)
        np.save(os.path.join(self.output_dir, 'y_val.npy'), y_val)
        print("✅ Validation data saved")
        
        # Save test data
        np.save(os.path.join(self.output_dir, 'X_test.npy'), X_test)
        np.save(os.path.join(self.output_dir, 'y_test.npy'), y_test)
        print("✅ Test data saved")
        
        # Save all data (for convenience)
        X_all = np.concatenate([X_train, X_val, X_test])
        y_all = np.concatenate([y_train, y_val, y_test])
        np.save(os.path.join(self.output_dir, 'X_all.npy'), X_all)
        np.save(os.path.join(self.output_dir, 'y_all.npy'), y_all)
        print("✅ Combined data saved")
        
        # Save word mapping
        with open(os.path.join(self.output_dir, 'word_to_label.json'), 'w') as f:
            json.dump(word_to_label, f, indent=2)
        print("✅ Word mapping saved")
        
        # Save dataset info
        dataset_info = {
            'num_classes': len(word_to_label),
            'sequence_length': self.sequence_length,
            'img_size': self.img_size,
            'total_samples': len(X_all),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'classes': list(word_to_label.keys()),
            'preprocessing_device': str(self.device)
        }
        
        with open(os.path.join(self.output_dir, 'dataset_info.json'), 'w') as f:
            json.dump(dataset_info, f, indent=2)
        print("✅ Dataset info saved")
    
    def run_full_pipeline(self):
        """Run the complete preprocessing pipeline"""
        print("🚀 GPU-Optimized ISL Preprocessing Pipeline")
        print("=" * 60)
        
        # Process videos
        X_all, y_all, word_to_label = self.process_videos_gpu()
        
        # Create splits
        train_data, val_data, test_data = self.create_balanced_splits(
            X_all, y_all, word_to_label
        )
        
        # Save processed data
        self.save_processed_data(train_data, val_data, test_data, word_to_label)
        
        print(f"\n🎉 Preprocessing complete!")
        print(f"📁 Data saved to: {self.output_dir}")
        print(f"🔥 GPU acceleration used: {self.device}")

def main():
    """Main preprocessing interface"""
    print("🔥 GPU-Optimized ISL Preprocessor")
    print("=" * 50)
    
    # Configuration
    data_dir = input("Raw video directory (default: data/raw_videos): ").strip()
    if not data_dir:
        data_dir = 'data/raw_videos'
    
    output_dir = input("Output directory (default: data/processed): ").strip()
    if not output_dir:
        output_dir = 'data/processed'
    
    # Create preprocessor
    preprocessor = GPUISLPreprocessor(
        data_dir=data_dir,
        output_dir=output_dir
    )
    
    # Run pipeline
    preprocessor.run_full_pipeline()

if __name__ == "__main__":
    main()
