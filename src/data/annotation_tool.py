"""
Data Annotation Tool for Remote Deposit Documents
Provides tools for creating and managing YOLO format annotations
"""

import cv2
import numpy as np
import json
import os
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, filedialog
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YOLOAnnotationManager:
    """Manage YOLO format annotations for object detection."""
    
    def __init__(self):
        self.class_names = [
            "check",           # 0 - Check/cheque
            "deposit_slip",    # 1 - Deposit slip
            "signature",       # 2 - Signature
            "amount",          # 3 - Amount field
            "date",           # 4 - Date field
            "account_number",  # 5 - Account number
            "routing_number",  # 6 - Routing number
            "memo",           # 7 - Memo field
            "endorsement",    # 8 - Endorsement area
            "micr_line"       # 9 - MICR line
        ]
        
    def create_classes_file(self, output_path: str) -> None:
        """
        Create classes.txt file for YOLO training.
        
        Args:
            output_path: Path where to save the classes file
        """
        with open(output_path, 'w') as f:
            for class_name in self.class_names:
                f.write(f"{class_name}\n")
        logger.info(f"Created classes file: {output_path}")
    
    def bbox_to_yolo_format(self, bbox: Tuple[int, int, int, int], 
                           img_width: int, img_height: int) -> Tuple[float, float, float, float]:
        """
        Convert bounding box to YOLO format.
        
        Args:
            bbox: Bounding box (x_min, y_min, x_max, y_max)
            img_width: Image width
            img_height: Image height
            
        Returns:
            YOLO format (x_center, y_center, width, height) normalized
        """
        x_min, y_min, x_max, y_max = bbox
        
        # Calculate center coordinates and dimensions
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        width = x_max - x_min
        height = y_max - y_min
        
        # Normalize coordinates
        x_center /= img_width
        y_center /= img_height
        width /= img_width
        height /= img_height
        
        return x_center, y_center, width, height
    
    def yolo_to_bbox_format(self, yolo_coords: Tuple[float, float, float, float],
                           img_width: int, img_height: int) -> Tuple[int, int, int, int]:
        """
        Convert YOLO format to bounding box coordinates.
        
        Args:
            yolo_coords: YOLO format (x_center, y_center, width, height) normalized
            img_width: Image width
            img_height: Image height
            
        Returns:
            Bounding box (x_min, y_min, x_max, y_max)
        """
        x_center, y_center, width, height = yolo_coords
        
        # Convert to pixel coordinates
        x_center *= img_width
        y_center *= img_height
        width *= img_width
        height *= img_height
        
        # Calculate corner coordinates
        x_min = int(x_center - width / 2)
        y_min = int(y_center - height / 2)
        x_max = int(x_center + width / 2)
        y_max = int(y_center + height / 2)
        
        return x_min, y_min, x_max, y_max
    
    def save_yolo_annotation(self, image_path: str, annotations: List[Dict], 
                           output_dir: str) -> str:
        """
        Save annotations in YOLO format.
        
        Args:
            image_path: Path to the image file
            annotations: List of annotation dictionaries
            output_dir: Output directory for annotation files
            
        Returns:
            Path to saved annotation file
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Get image dimensions
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        img_height, img_width = img.shape[:2]
        
        # Create annotation filename
        image_name = Path(image_path).stem
        annotation_path = os.path.join(output_dir, f"{image_name}.txt")
        
        with open(annotation_path, 'w') as f:
            for ann in annotations:
                class_id = ann['class_id']
                bbox = ann['bbox']  # (x_min, y_min, x_max, y_max)
                
                # Convert to YOLO format
                x_center, y_center, width, height = self.bbox_to_yolo_format(
                    bbox, img_width, img_height)
                
                # Write annotation line
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        logger.info(f"Saved annotation: {annotation_path}")
        return annotation_path
    
    def load_yolo_annotation(self, annotation_path: str, img_width: int, 
                           img_height: int) -> List[Dict]:
        """
        Load YOLO format annotations.
        
        Args:
            annotation_path: Path to annotation file
            img_width: Image width
            img_height: Image height
            
        Returns:
            List of annotation dictionaries
        """
        annotations = []
        
        if not os.path.exists(annotation_path):
            return annotations
        
        with open(annotation_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Convert to bounding box format
                    bbox = self.yolo_to_bbox_format(
                        (x_center, y_center, width, height), img_width, img_height)
                    
                    annotations.append({
                        'class_id': class_id,
                        'class_name': self.class_names[class_id] if class_id < len(self.class_names) else 'unknown',
                        'bbox': bbox
                    })
        
        return annotations
    
    def generate_sample_annotations(self, image_path: str, output_dir: str) -> str:
        """
        Generate sample annotations for remote deposit documents.
        This creates realistic annotations for demonstration purposes.
        
        Args:
            image_path: Path to the image file
            output_dir: Output directory for annotation files
            
        Returns:
            Path to saved annotation file
        """
        # Load image to get dimensions
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        img_height, img_width = img.shape[:2]
        
        # Generate sample annotations based on typical document layout
        sample_annotations = []
        
        # Check annotation (usually covers most of the document)
        sample_annotations.append({
            'class_id': 0,  # check
            'bbox': (int(img_width * 0.05), int(img_height * 0.1), 
                    int(img_width * 0.95), int(img_height * 0.7))
        })
        
        # Amount field (typically upper right area of check)
        sample_annotations.append({
            'class_id': 3,  # amount
            'bbox': (int(img_width * 0.7), int(img_height * 0.15), 
                    int(img_width * 0.95), int(img_height * 0.25))
        })
        
        # Date field (typically upper left area)
        sample_annotations.append({
            'class_id': 4,  # date
            'bbox': (int(img_width * 0.7), int(img_height * 0.05), 
                    int(img_width * 0.9), int(img_height * 0.12))
        })
        
        # Signature area (typically lower right of check)
        sample_annotations.append({
            'class_id': 2,  # signature
            'bbox': (int(img_width * 0.6), int(img_height * 0.5), 
                    int(img_width * 0.9), int(img_height * 0.65))
        })
        
        # MICR line (bottom of check)
        sample_annotations.append({
            'class_id': 9,  # micr_line
            'bbox': (int(img_width * 0.05), int(img_height * 0.72), 
                    int(img_width * 0.95), int(img_height * 0.8))
        })
        
        # Save annotations
        annotation_path = self.save_yolo_annotation(image_path, sample_annotations, output_dir)
        
        return annotation_path
    
    def visualize_annotations(self, image_path: str, annotation_path: str, 
                            output_path: str = None) -> np.ndarray:
        """
        Visualize annotations on the image.
        
        Args:
            image_path: Path to the image file
            annotation_path: Path to annotation file
            output_path: Optional path to save visualization
            
        Returns:
            Image with annotations drawn
        """
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        img_height, img_width = img.shape[:2]
        
        # Load annotations
        annotations = self.load_yolo_annotation(annotation_path, img_width, img_height)
        
        # Define colors for different classes
        colors = [
            (0, 255, 0),    # check - green
            (255, 0, 0),    # deposit_slip - blue
            (0, 0, 255),    # signature - red
            (255, 255, 0),  # amount - cyan
            (255, 0, 255),  # date - magenta
            (0, 255, 255),  # account_number - yellow
            (128, 0, 128),  # routing_number - purple
            (255, 165, 0),  # memo - orange
            (0, 128, 255),  # endorsement - light blue
            (128, 128, 0)   # micr_line - olive
        ]
        
        # Draw annotations
        for ann in annotations:
            class_id = ann['class_id']
            class_name = ann['class_name']
            bbox = ann['bbox']
            
            x_min, y_min, x_max, y_max = bbox
            color = colors[class_id % len(colors)]
            
            # Draw bounding box
            cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color, 2)
            
            # Draw class label
            label = f"{class_name} ({class_id})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Draw label background
            cv2.rectangle(img, (x_min, y_min - label_size[1] - 10), 
                         (x_min + label_size[0], y_min), color, -1)
            
            # Draw label text
            cv2.putText(img, label, (x_min, y_min - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Save visualization if output path provided
        if output_path:
            cv2.imwrite(output_path, img)
            logger.info(f"Saved visualization: {output_path}")
        
        return img


def main():
    """Example usage of YOLOAnnotationManager."""
    annotation_manager = YOLOAnnotationManager()
    
    # Create classes file
    annotation_manager.create_classes_file("config/classes.txt")
    
    # Example with processed images
    processed_dir = "data/processed"
    annotation_dir = "data/annotations"
    
    # Process all images in the processed directory
    if os.path.exists(processed_dir):
        for img_file in os.listdir(processed_dir):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(processed_dir, img_file)
                
                # Generate sample annotations
                ann_path = annotation_manager.generate_sample_annotations(img_path, annotation_dir)
                
                # Create visualization
                vis_path = os.path.join("data", "visualizations", f"vis_{img_file}")
                os.makedirs(os.path.dirname(vis_path), exist_ok=True)
                annotation_manager.visualize_annotations(img_path, ann_path, vis_path)
                
                print(f"Created annotations for: {img_file}")


if __name__ == "__main__":
    main()
