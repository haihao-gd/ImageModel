"""
YOLO Model Trainer and Inference
Handles YOLO model training, validation, and inference for document detection
"""

from ultralytics import YOLO
import torch
import cv2
import numpy as np
from pathlib import Path
import os
import yaml
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentYOLOModel:
    """YOLO model for document object detection."""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the YOLO model.
        
        Args:
            model_path: Path to pre-trained model or None for YOLOv8n
        """
        if model_path and os.path.exists(model_path):
            self.model = YOLO(model_path)
            logger.info(f"Loaded model from {model_path}")
        else:
            # Start with YOLOv8 nano for document detection
            self.model = YOLO('yolov8n.pt')
            logger.info("Loaded YOLOv8n base model")
            
        self.class_names = [
            "check", "deposit_slip", "signature", "amount", "date",
            "account_number", "routing_number", "memo", "endorsement", "micr_line"
        ]
    
    def create_dataset_yaml(self, dataset_path: str, train_images: str, 
                           val_images: str, output_path: str) -> str:
        """
        Create dataset YAML configuration for YOLO training.
        
        Args:
            dataset_path: Root path of the dataset
            train_images: Relative path to training images
            val_images: Relative path to validation images
            output_path: Where to save the YAML file
            
        Returns:
            Path to created YAML file
        """
        dataset_config = {
            'path': dataset_path,
            'train': train_images,
            'val': val_images,
            'nc': len(self.class_names),
            'names': self.class_names
        }
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)
        
        logger.info(f"Created dataset config: {output_path}")
        return output_path
    
    def train(self, data_config: str, epochs: int = 100, img_size: int = 640, 
              batch_size: int = 16, **kwargs) -> str:
        """
        Train the YOLO model.
        
        Args:
            data_config: Path to dataset YAML config
            epochs: Number of training epochs
            img_size: Input image size
            batch_size: Training batch size
            **kwargs: Additional training parameters
            
        Returns:
            Path to best trained model
        """
        # Create output directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        project_dir = f"runs/train/document_detection_{timestamp}"
        
        # Training parameters
        train_params = {
            'data': data_config,
            'epochs': epochs,
            'imgsz': img_size,
            'batch': batch_size,
            'project': 'runs/train',
            'name': f'document_detection_{timestamp}',
            'save': True,
            'plots': True,
            'val': True,
            'patience': 50,
            'save_period': 10,
            **kwargs
        }
        
        logger.info(f"Starting training with parameters: {train_params}")
        
        # Start training
        results = self.model.train(**train_params)
        
        # Get path to best model
        best_model_path = os.path.join(project_dir, 'weights', 'best.pt')
        
        logger.info(f"Training completed. Best model saved to: {best_model_path}")
        return best_model_path
    
    def validate(self, data_config: str, model_path: str = None) -> Dict:
        """
        Validate the model performance.
        
        Args:
            data_config: Path to dataset YAML config
            model_path: Path to model weights (optional)
            
        Returns:
            Validation metrics
        """
        if model_path:
            model = YOLO(model_path)
        else:
            model = self.model
        
        logger.info("Starting validation...")
        
        results = model.val(data=data_config, plots=True)
        
        metrics = {
            'mAP50': results.box.map50,
            'mAP50_95': results.box.map,
            'precision': results.box.mp,
            'recall': results.box.mr
        }
        
        logger.info(f"Validation metrics: {metrics}")
        return metrics
    
    def predict(self, image_path: str, model_path: str = None, 
                conf_threshold: float = 0.25, save_results: bool = True) -> List[Dict]:
        """
        Run inference on an image.
        
        Args:
            image_path: Path to input image
            model_path: Path to model weights (optional)
            conf_threshold: Confidence threshold for detections
            save_results: Whether to save prediction results
            
        Returns:
            List of detection dictionaries
        """
        if model_path:
            model = YOLO(model_path)
        else:
            model = self.model
        
        logger.info(f"Running inference on {image_path}")
        
        # Run prediction
        results = model(image_path, conf=conf_threshold, save=save_results)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract box information
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    detection = {
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': float(conf),
                        'class_id': cls,
                        'class_name': self.class_names[cls] if cls < len(self.class_names) else 'unknown'
                    }
                    detections.append(detection)
        
        logger.info(f"Found {len(detections)} detections")
        return detections
    
    def predict_batch(self, image_dir: str, model_path: str = None, 
                     output_dir: str = "predictions", **kwargs) -> Dict[str, List[Dict]]:
        """
        Run inference on multiple images.
        
        Args:
            image_dir: Directory containing images
            model_path: Path to model weights (optional)
            output_dir: Directory to save results
            **kwargs: Additional prediction parameters
            
        Returns:
            Dictionary mapping image names to detection lists
        """
        if model_path:
            model = YOLO(model_path)
        else:
            model = self.model
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all image files
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        image_files = [f for f in os.listdir(image_dir) 
                      if f.lower().endswith(image_extensions)]
        
        all_results = {}
        
        for image_file in image_files:
            image_path = os.path.join(image_dir, image_file)
            detections = self.predict(image_path, model_path, save_results=False, **kwargs)
            all_results[image_file] = detections
        
        logger.info(f"Completed batch prediction on {len(image_files)} images")
        return all_results
    
    def export_model(self, model_path: str, export_format: str = 'onnx') -> str:
        """
        Export model to different formats.
        
        Args:
            model_path: Path to trained model
            export_format: Export format (onnx, tensorrt, etc.)
            
        Returns:
            Path to exported model
        """
        model = YOLO(model_path)
        
        logger.info(f"Exporting model to {export_format} format...")
        
        exported_path = model.export(format=export_format)
        
        logger.info(f"Model exported to: {exported_path}")
        return exported_path


class ModelEvaluator:
    """Evaluate model performance and generate metrics."""
    
    def __init__(self, model: DocumentYOLOModel):
        self.model = model
    
    def calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """
        Calculate Intersection over Union (IoU) between two boxes.
        
        Args:
            box1, box2: Bounding boxes in format [x1, y1, x2, y2]
            
        Returns:
            IoU score
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def evaluate_predictions(self, predictions: Dict[str, List[Dict]], 
                           ground_truth: Dict[str, List[Dict]], 
                           iou_threshold: float = 0.5) -> Dict:
        """
        Evaluate predictions against ground truth.
        
        Args:
            predictions: Dictionary of predictions per image
            ground_truth: Dictionary of ground truth annotations per image
            iou_threshold: IoU threshold for positive detection
            
        Returns:
            Evaluation metrics
        """
        total_tp = 0  # True positives
        total_fp = 0  # False positives
        total_fn = 0  # False negatives
        
        class_metrics = {class_name: {'tp': 0, 'fp': 0, 'fn': 0} 
                        for class_name in self.model.class_names}
        
        for image_name in ground_truth:
            pred_boxes = predictions.get(image_name, [])
            gt_boxes = ground_truth[image_name]
            
            # Match predictions to ground truth
            matched_gt = set()
            
            for pred in pred_boxes:
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx, gt in enumerate(gt_boxes):
                    if gt_idx in matched_gt:
                        continue
                    
                    if pred['class_id'] == gt['class_id']:
                        iou = self.calculate_iou(pred['bbox'], gt['bbox'])
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = gt_idx
                
                if best_iou >= iou_threshold:
                    # True positive
                    total_tp += 1
                    matched_gt.add(best_gt_idx)
                    class_metrics[pred['class_name']]['tp'] += 1
                else:
                    # False positive
                    total_fp += 1
                    class_metrics[pred['class_name']]['fp'] += 1
            
            # Count false negatives (unmatched ground truth)
            for gt_idx, gt in enumerate(gt_boxes):
                if gt_idx not in matched_gt:
                    total_fn += 1
                    class_metrics[gt['class_name']]['fn'] += 1
        
        # Calculate overall metrics
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics = {
            'overall': {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'tp': total_tp,
                'fp': total_fp,
                'fn': total_fn
            },
            'per_class': {}
        }
        
        # Calculate per-class metrics
        for class_name, counts in class_metrics.items():
            tp, fp, fn = counts['tp'], counts['fp'], counts['fn']
            
            class_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            class_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            class_f1 = 2 * (class_precision * class_recall) / (class_precision + class_recall) if (class_precision + class_recall) > 0 else 0
            
            metrics['per_class'][class_name] = {
                'precision': class_precision,
                'recall': class_recall,
                'f1_score': class_f1,
                'tp': tp,
                'fp': fp,
                'fn': fn
            }
        
        return metrics


def main():
    """Example usage of DocumentYOLOModel."""
    # Initialize model
    model = DocumentYOLOModel()
    
    # Create dataset configuration
    dataset_yaml = model.create_dataset_yaml(
        dataset_path="data",
        train_images="processed",
        val_images="processed",  # In practice, split this
        output_path="config/dataset.yaml"
    )
    
    # Train model (commented out for demo)
    # best_model = model.train(
    #     data_config=dataset_yaml,
    #     epochs=50,
    #     img_size=640,
    #     batch_size=8
    # )
    
    # Run inference on processed images
    if os.path.exists("data/processed"):
        results = model.predict_batch("data/processed")
        
        for image_name, detections in results.items():
            print(f"\n{image_name}: {len(detections)} detections")
            for det in detections:
                print(f"  - {det['class_name']}: {det['confidence']:.3f}")


if __name__ == "__main__":
    main()
