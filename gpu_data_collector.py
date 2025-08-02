#!/usr/bin/env python3
"""
GPU-Optimized ISL Data Collection System
- No MediaPipe (GPU incompatible)
- Pure OpenCV + PyTorch GPU acceleration
- Consistent preprocessing pipeline
- Balanced data collection
"""

import cv2
import torch
import numpy as np
import json
import os
import time
from datetime import datetime
from pathlib import Path

class GPUISLDataCollector:
    def __init__(self, 
                 data_dir='data/raw_videos', 
                 video_duration=3, 
                 fps=30,
                 frame_size=(224, 224)):
        """
        GPU-optimized ISL data collector
        """
        self.data_dir = data_dir
        self.video_duration = video_duration
        self.fps = fps
        self.frame_size = frame_size
        
        # Create data directory
        os.makedirs(data_dir, exist_ok=True)
        
        # GPU setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Using device: {self.device}")
        
        # Load or create word list
        self.word_list_path = os.path.join(data_dir, 'word_list.json')
        self.load_word_list()
        
    def load_word_list(self):
        """Load existing word list or create new one"""
        if os.path.exists(self.word_list_path):
            with open(self.word_list_path, 'r') as f:
                data = json.load(f)
                self.word_list = data.get('words', [])
                self.word_counts = data.get('word_counts', {})
        else:
            # Default ISL words
            self.word_list = [
                'accident', 'agra', 'agriculture', 'all', 'allow', 
                'alone', 'anklets', 'anticlockwise', 'any', 'art',
                'beautiful', 'book', 'brother', 'call', 'children',
                'computer', 'doctor', 'family', 'friend', 'good',
                'happy', 'hello', 'help', 'home', 'love',
                'money', 'mother', 'name', 'please', 'thank_you'
            ]
            self.word_counts = {word: 0 for word in self.word_list}
    
    def save_word_list(self):
        """Save word list to file"""
        data = {
            'words': self.word_list,
            'word_counts': self.word_counts,
            'last_updated': datetime.now().isoformat()
        }
        with open(self.word_list_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def preprocess_frame_gpu(self, frame):
        """
        GPU-accelerated frame preprocessing
        Matches the training pipeline exactly
        """
        # Resize to target size
        frame_resized = cv2.resize(frame, self.frame_size)
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        frame_normalized = frame_rgb.astype(np.float32) / 255.0
        
        # Convert to PyTorch tensor and move to GPU
        frame_tensor = torch.from_numpy(frame_normalized).to(self.device)
        
        return frame_tensor
    
    def validate_recording_gpu(self, frames):
        """
        GPU-accelerated validation of recorded frames
        Check for motion, clarity, and consistency
        """
        if len(frames) < 30:
            return False, "Too few frames"
        
        # Convert frames to GPU tensors
        gpu_frames = []
        for frame in frames:
            gpu_frame = self.preprocess_frame_gpu(frame)
            gpu_frames.append(gpu_frame)
        
        # Stack into tensor (num_frames, H, W, C)
        frame_tensor = torch.stack(gpu_frames)
        
        # Check for motion (frame differences)
        frame_diffs = torch.diff(frame_tensor, dim=0)
        motion_score = torch.mean(torch.abs(frame_diffs)).item()
        
        # Check brightness consistency
        brightness = torch.mean(frame_tensor, dim=(1, 2, 3))
        brightness_std = torch.std(brightness).item()
        
        # Validation criteria - Made more lenient for sign language
        if motion_score < 0.0005:  # Reduced from 0.01 - allows subtle movements
            return False, "Not enough movement detected"
        
        if motion_score > 0.25:  # Increased from 0.15 - allows more dynamic movements
            return False, "Too much movement/camera shake"
        
        if brightness_std > 0.15:  # Increased from 0.1 - more lighting tolerance
            return False, "Inconsistent lighting"
        
        return True, "Good recording"
    
    def record_word_samples(self, word, num_samples=5):
        """Record multiple samples for a word"""
        print(f"\n📹 Recording samples for '{word}'")
        print(f"🎯 Target: {num_samples} samples")
        
        word_dir = os.path.join(self.data_dir, word)
        os.makedirs(word_dir, exist_ok=True)
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Could not open webcam")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        samples_recorded = 0
        
        # Auto-recording mode
        print(f"\n� Auto-recording mode: 3s recording + 1s rest")
        print("Press SPACE to start auto-recording, 'q' to quit, 's' to skip word")
        
        auto_mode = False
        frames = []
        recording = False
        resting = False
        start_time = 0
        rest_start = 0
        
        while samples_recorded < num_samples:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)  # Mirror effect
            current_time = time.time()
            
            if auto_mode:
                if recording:
                    elapsed = current_time - start_time
                    
                    # Recording indicator
                    cv2.putText(frame, f"🔴 REC: {elapsed:.1f}s", 
                               (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.putText(frame, f"Sample {samples_recorded+1}/{num_samples}", 
                               (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    
                    frames.append(frame.copy())
                    
                    if elapsed >= self.video_duration:  # 3 seconds
                        recording = False
                        resting = True
                        rest_start = current_time
                        print(f"📹 Recorded {len(frames)} frames")
                        
                        # Validate recording
                        is_valid, message = self.validate_recording_gpu(frames)
                        
                        if is_valid:
                            # Save video
                            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                            filename = f"{word}_sample_{samples_recorded+1:03d}_{timestamp}.mp4"
                            video_path = os.path.join(word_dir, filename)
                            
                            # Save with OpenCV
                            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                            out = cv2.VideoWriter(video_path, fourcc, self.fps, (640, 480))
                            
                            for f in frames:
                                out.write(f)
                            out.release()
                            
                            print(f"✅ Saved: {filename}")
                            samples_recorded += 1
                            self.word_counts[word] += 1
                        else:
                            print(f"❌ Recording rejected: {message}")
                            print("Continuing auto-recording...")
                        
                        frames = []
                
                elif resting:
                    rest_elapsed = current_time - rest_start
                    remaining = 1.0 - rest_elapsed  # 1 second rest
                    
                    # Rest indicator
                    cv2.putText(frame, f"⏸️ REST: {remaining:.1f}s", 
                               (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    cv2.putText(frame, "Get ready for next recording...", 
                               (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    
                    if rest_elapsed >= 1.0:  # 1 second rest
                        if samples_recorded < num_samples:
                            resting = False
                            recording = True
                            start_time = current_time
                            frames = []
                            print(f"🎬 Auto-recording sample {samples_recorded+1} for '{word}'")
                        else:
                            auto_mode = False
                            break
            else:
                # Manual mode - waiting for start
                cv2.putText(frame, f"Word: {word} ({samples_recorded}/{num_samples})", 
                           (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(frame, "Press SPACE for auto-recording mode", 
                           (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, "3s record + 1s rest cycles", 
                           (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.imshow('ISL Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and not auto_mode:
                auto_mode = True
                recording = True
                start_time = current_time
                frames = []
                print(f"🔄 Starting auto-recording for '{word}'")
                print(f"🎬 Recording sample 1...")
            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return
            elif key == ord('s'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"✅ Completed recording {samples_recorded} samples for '{word}'")
    
    def collect_balanced_dataset(self, samples_per_word=10):
        """Collect a balanced dataset"""
        print("🎯 Collecting Balanced ISL Dataset")
        print("=" * 50)
        print(f"📚 Words: {len(self.word_list)}")
        print(f"🎯 Target: {samples_per_word} samples per word")
        print(f"📊 Total videos: {len(self.word_list) * samples_per_word}")
        
        # Show current progress
        print("\nCurrent progress:")
        for word in self.word_list:
            count = self.word_counts.get(word, 0)
            progress = "✅" if count >= samples_per_word else "⏳"
            print(f"  {progress} {word}: {count}/{samples_per_word}")
        
        # Collect data for each word
        for word in self.word_list:
            current_count = self.word_counts.get(word, 0)
            needed = max(0, samples_per_word - current_count)
            
            if needed > 0:
                print(f"\n{'='*50}")
                print(f"📝 Word: {word.upper()}")
                print(f"📊 Current: {current_count}, Need: {needed}")
                
                response = input("Record this word? (y/n/q): ").lower()
                if response == 'q':
                    break
                elif response == 'y':
                    self.record_word_samples(word, needed)
                    self.save_word_list()
            else:
                print(f"✅ {word}: Already have enough samples ({current_count})")
        
        print(f"\n🎉 Data collection complete!")
        self.show_collection_summary()
    
    def show_collection_summary(self):
        """Show collection summary"""
        print("\n📊 COLLECTION SUMMARY")
        print("=" * 30)
        
        total_samples = 0
        for word in self.word_list:
            count = self.word_counts.get(word, 0)
            total_samples += count
            print(f"{word:>15}: {count:>3} samples")
        
        print(f"{'TOTAL':>15}: {total_samples:>3} samples")
        print(f"{'WORDS':>15}: {len(self.word_list):>3} classes")
        
        # Calculate balance
        counts = [self.word_counts.get(word, 0) for word in self.word_list]
        if counts:
            min_count = min(counts)
            max_count = max(counts)
            balance_ratio = min_count / max_count if max_count > 0 else 0
            print(f"{'BALANCE':>15}: {balance_ratio:.2f} (1.0 = perfect)")

def main():
    """Main data collection interface"""
    print("🚀 GPU-Optimized ISL Data Collector")
    print("=" * 50)
    
    collector = GPUISLDataCollector()
    
    while True:
        print("\n" + "="*30)
        print("DATA COLLECTION MENU")
        print("="*30)
        print("1. Collect balanced dataset")
        print("2. Record specific word")
        print("3. Show collection summary")
        print("4. Add new word")
        print("5. Exit")
        
        choice = input("\nSelect option (1-5): ").strip()
        
        if choice == '1':
            samples = int(input("Samples per word (default 10): ") or "10")
            collector.collect_balanced_dataset(samples)
        
        elif choice == '2':
            print("Available words:")
            for i, word in enumerate(collector.word_list):
                count = collector.word_counts.get(word, 0)
                print(f"{i:2}: {word} ({count} samples)")
            
            try:
                idx = int(input("Select word number: "))
                word = collector.word_list[idx]
                samples = int(input(f"How many samples for '{word}': "))
                collector.record_word_samples(word, samples)
                collector.save_word_list()
            except (ValueError, IndexError):
                print("Invalid selection")
        
        elif choice == '3':
            collector.show_collection_summary()
        
        elif choice == '4':
            new_word = input("Enter new word: ").strip().lower()
            if new_word and new_word not in collector.word_list:
                collector.word_list.append(new_word)
                collector.word_counts[new_word] = 0
                collector.save_word_list()
                print(f"✅ Added '{new_word}'")
            else:
                print("Word already exists or invalid")
        
        elif choice == '5':
            break
        
        else:
            print("Invalid choice")

if __name__ == "__main__":
    main()
