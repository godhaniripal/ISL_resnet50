#!/usr/bin/env python3
"""
GPU-Optimized Live ISL Prediction
- Real-time webcam inference
- Consistent preprocessing with training pipeline
- GPU acceleration for low latency
- Visual feedback and confidence scores
"""

import cv2
import torch
import numpy as np
import json
import time
from collections import deque
import sys
import os

# Add models to path
sys.path.append('models')
from r2plus1d_resnet import r2plus1d_resnet18, r2plus1d_resnet34

class GPULivePredictor:
    def __init__(self, 
                 model_path='checkpoints/best_model.pth',
                 sequence_length=16,
                 frame_size=(224, 224),
                 confidence_threshold=0.7,
                 prediction_smoothing=3):
        """
        GPU-optimized live ISL prediction
        """
        self.model_path = model_path
        self.sequence_length = sequence_length
        self.frame_size = frame_size
        self.confidence_threshold = confidence_threshold
        self.prediction_smoothing = prediction_smoothing
        
        # GPU setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Using device: {self.device}")
        
        # Frame buffer for sequences
        self.frame_buffer = deque(maxlen=sequence_length)
        
        # Prediction smoothing
        self.prediction_history = deque(maxlen=prediction_smoothing)
        
        # Load model
        self.load_model()
        
        # Initialize webcam
        self.init_webcam()
        
    def load_model(self):
        """Load trained model"""
        print(f"📦 Loading model from {self.model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Get model info
        self.num_classes = checkpoint['num_classes']
        self.word_to_label = checkpoint['word_to_label']
        self.label_to_word = {v: k for k, v in self.word_to_label.items()}
        architecture = checkpoint['architecture']
        
        # Create model
        if architecture == 'resnet18':
            self.model = r2plus1d_resnet18(num_classes=self.num_classes)
        elif architecture == 'resnet34':
            self.model = r2plus1d_resnet34(num_classes=self.num_classes)
        else:
            raise ValueError(f"Architecture {architecture} not supported")
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Model loaded with {self.num_classes} classes")
        print(f"📝 Classes: {list(self.word_to_label.keys())}")
        
    def init_webcam(self):
        """Initialize webcam"""
        print("📹 Initializing webcam...")
        
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open webcam")
        
        # Set webcam properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("✅ Webcam initialized")
        
    def preprocess_frame(self, frame):
        """
        Preprocess single frame - MUST match training preprocessing
        """
        # Resize to target size
        frame_resized = cv2.resize(frame, self.frame_size)
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        frame_normalized = frame_rgb.astype(np.float32) / 255.0
        
        return frame_normalized
        
    def prepare_sequence(self):
        """
        Prepare sequence tensor from frame buffer
        """
        if len(self.frame_buffer) < self.sequence_length:
            return None
            
        # Stack frames: (T, H, W, C)
        sequence = np.stack(list(self.frame_buffer), axis=0)
        
        # Convert to tensor and add batch dimension: (1, C, T, H, W)
        sequence_tensor = torch.from_numpy(sequence).float()
        sequence_tensor = sequence_tensor.permute(3, 0, 1, 2)  # (C, T, H, W)
        sequence_tensor = sequence_tensor.unsqueeze(0)  # (1, C, T, H, W)
        
        return sequence_tensor.to(self.device)
        
    def predict(self, sequence_tensor):
        """
        Run inference on sequence
        """
        with torch.no_grad():
            outputs = self.model(sequence_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            return predicted.cpu().item(), confidence.cpu().item(), probabilities.cpu().numpy()[0]
    
    def smooth_prediction(self, prediction, confidence):
        """
        Apply temporal smoothing to predictions
        """
        self.prediction_history.append((prediction, confidence))
        
        if len(self.prediction_history) < self.prediction_smoothing:
            return prediction, confidence
        
        # Get most frequent prediction with high confidence
        high_conf_predictions = [p for p, c in self.prediction_history if c > self.confidence_threshold]
        
        if not high_conf_predictions:
            return prediction, confidence
        
        # Most frequent prediction
        from collections import Counter
        most_common = Counter(high_conf_predictions).most_common(1)
        
        if most_common:
            smoothed_prediction = most_common[0][0]
            # Average confidence for this prediction
            avg_confidence = np.mean([c for p, c in self.prediction_history if p == smoothed_prediction])
            return smoothed_prediction, avg_confidence
        
        return prediction, confidence
    
    def draw_interface(self, frame, prediction_text, confidence, probabilities):
        """
        Draw prediction interface on frame
        """
        height, width = frame.shape[:2]
        
        # Create overlay
        overlay = frame.copy()
        
        # Background for text
        cv2.rectangle(overlay, (10, height-180), (width-10, height-10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Main prediction
        color = (0, 255, 0) if confidence > self.confidence_threshold else (0, 165, 255)
        cv2.putText(frame, f"Prediction: {prediction_text}", 
                   (20, height-150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Confidence: {confidence:.2%}", 
                   (20, height-120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Status indicator
        status_text = "CONFIDENT" if confidence > self.confidence_threshold else "UNCERTAIN"
        status_color = (0, 255, 0) if confidence > self.confidence_threshold else (0, 165, 255)
        cv2.putText(frame, status_text, (width-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Top 3 predictions
        top_indices = np.argsort(probabilities)[-3:][::-1]
        y_offset = height - 90
        
        for i, idx in enumerate(top_indices):
            word = self.label_to_word[idx]
            prob = probabilities[idx]
            text = f"{i+1}. {word}: {prob:.2%}"
            cv2.putText(frame, text, (20, y_offset - i*20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Instructions
        cv2.putText(frame, "Press 'q' to quit, 'r' to reset buffer", 
                   (20, height-15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Frame buffer status
        buffer_status = f"Buffer: {len(self.frame_buffer)}/{self.sequence_length}"
        cv2.putText(frame, buffer_status, (width-200, height-150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def run(self):
        """
        Main prediction loop
        """
        print("🎬 Starting live prediction...")
        print("📋 Instructions:")
        print("   - Press 'q' to quit")
        print("   - Press 'r' to reset frame buffer")
        print("   - Wait for buffer to fill before predictions start")
        print()
        
        fps_counter = 0
        fps_start_time = time.time()
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Failed to read frame")
                    break
                
                # Preprocess frame
                processed_frame = self.preprocess_frame(frame)
                self.frame_buffer.append(processed_frame)
                
                # Default values
                prediction_text = "Collecting frames..."
                confidence = 0.0
                probabilities = np.zeros(self.num_classes)
                
                # Make prediction if buffer is full
                if len(self.frame_buffer) == self.sequence_length:
                    sequence_tensor = self.prepare_sequence()
                    
                    if sequence_tensor is not None:
                        # Predict
                        prediction, raw_confidence, raw_probabilities = self.predict(sequence_tensor)
                        
                        # Apply smoothing
                        smoothed_prediction, confidence = self.smooth_prediction(prediction, raw_confidence)
                        
                        prediction_text = self.label_to_word[smoothed_prediction]
                        probabilities = raw_probabilities
                
                # Draw interface
                display_frame = self.draw_interface(frame, prediction_text, confidence, probabilities)
                
                # Show frame
                cv2.imshow('GPU ISL Live Prediction', display_frame)
                
                # Handle key events
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.frame_buffer.clear()
                    self.prediction_history.clear()
                    print("🔄 Frame buffer reset")
                
                # FPS calculation
                fps_counter += 1
                if fps_counter % 30 == 0:
                    elapsed = time.time() - fps_start_time
                    fps = 30 / elapsed
                    print(f"📊 FPS: {fps:.1f}")
                    fps_start_time = time.time()
                    fps_counter = 0
                    
        except KeyboardInterrupt:
            print("\\n⏹️ Interrupted by user")
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        print("🧹 Cleaning up...")
        self.cap.release()
        cv2.destroyAllWindows()
        print("✅ Cleanup complete")

def main():
    """Main function"""
    print("🔥 GPU ISL Live Prediction")
    print("=" * 40)
    
    # Check for model file
    model_path = 'checkpoints/best_model.pth'
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        print("   Please train a model first using gpu_training.py")
        return
    
    try:
        # Create predictor
        predictor = GPULivePredictor(
            model_path=model_path,
            sequence_length=16,
            frame_size=(224, 224),
            confidence_threshold=0.7,
            prediction_smoothing=3
        )
        
        # Run prediction
        predictor.run()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("   Make sure you have a webcam connected and model is trained")

if __name__ == "__main__":
    main()
