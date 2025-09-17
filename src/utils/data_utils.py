"""
Utility functions for image processing and model management
"""

import os
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging
from pathlib import Path
import json
import random
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def split_dataset(image_dir: str, annotation_dir: str, output_dir: str,
                  train_ratio: float = 0.7, val_ratio: float = 0.2,
                  test_ratio: float = 0.1, random_seed: int = 42) -> Dict[str, List[str]]:
    """
    Split dataset into train/validation/test sets.
    
    Args:
        image_dir: Directory containing images
        annotation_dir: Directory containing annotations
        output_dir: Output directory for split datasets
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        random_seed: Random seed for reproducibility
        
    Returns:
        Dictionary containing file lists for each split
    """
    random.seed(random_seed)
    
    # Get all image files
    image_files = []
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        image_files.extend([f for f in os.listdir(image_dir) if f.lower().endswith(ext)])
    
    # Filter images that have corresponding annotations
    valid_files = []
    for img_file in image_files:
        img_name = Path(img_file).stem
        ann_file = f"{img_name}.txt"
        ann_path = os.path.join(annotation_dir, ann_file)
        
        if os.path.exists(ann_path):
            valid_files.append(img_file)
    
    logger.info(f"Found {len(valid_files)} valid image-annotation pairs")
    
    # Shuffle files
    random.shuffle(valid_files)
    
    # Calculate split sizes
    total_files = len(valid_files)
    train_size = int(total_files * train_ratio)
    val_size = int(total_files * val_ratio)
    
    # Split files
    train_files = valid_files[:train_size]
    val_files = valid_files[train_size:train_size + val_size]
    test_files = valid_files[train_size + val_size:]
    
    # Create output directories
    splits = {'train': train_files, 'val': val_files, 'test': test_files}
    
    for split_name, file_list in splits.items():
        split_img_dir = os.path.join(output_dir, split_name, 'images')
        split_ann_dir = os.path.join(output_dir, split_name, 'labels')
        
        os.makedirs(split_img_dir, exist_ok=True)
        os.makedirs(split_ann_dir, exist_ok=True)
        
        # Copy files
        for img_file in file_list:
            # Copy image
            src_img = os.path.join(image_dir, img_file)
            dst_img = os.path.join(split_img_dir, img_file)
            shutil.copy2(src_img, dst_img)
            
            # Copy annotation
            img_name = Path(img_file).stem
            ann_file = f"{img_name}.txt"
            src_ann = os.path.join(annotation_dir, ann_file)
            dst_ann = os.path.join(split_ann_dir, ann_file)
            
            if os.path.exists(src_ann):
                shutil.copy2(src_ann, dst_ann)
        
        logger.info(f"Created {split_name} set with {len(file_list)} files")
    
    return splits


def visualize_dataset_stats(annotation_dir: str, class_names: List[str],
                          output_path: str = None) -> Dict:
    """
    Generate statistics about the dataset.
    
    Args:
        annotation_dir: Directory containing YOLO format annotations
        class_names: List of class names
        output_path: Optional path to save statistics plot
        
    Returns:
        Dictionary containing dataset statistics
    """
    class_counts = {class_name: 0 for class_name in class_names}
    total_objects = 0
    file_count = 0
    
    # Count objects in each annotation file
    for ann_file in os.listdir(annotation_dir):
        if ann_file.endswith('.txt'):
            file_count += 1
            ann_path = os.path.join(annotation_dir, ann_file)
            
            with open(ann_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        if class_id < len(class_names):
                            class_counts[class_names[class_id]] += 1
                            total_objects += 1
    
    stats = {
        'total_files': file_count,
        'total_objects': total_objects,
        'class_counts': class_counts,
        'average_objects_per_image': total_objects / file_count if file_count > 0 else 0
    }
    
    logger.info(f"Dataset statistics: {stats}")
    
    # Create visualization if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        
        # Create bar plot
        plt.figure(figsize=(12, 6))
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        
        plt.bar(classes, counts)
        plt.title('Class Distribution in Dataset')
        plt.xlabel('Classes')
        plt.ylabel('Number of Objects')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved statistics plot: {output_path}")
        
        plt.show()
        
    except ImportError:
        logger.warning("Matplotlib not available for visualization")
    
    return stats


def augment_image(image: np.ndarray, annotations: List[Dict]) -> Tuple[np.ndarray, List[Dict]]:
    """
    Apply data augmentation to image and adjust annotations accordingly.
    
    Args:
        image: Input image
        annotations: List of annotation dictionaries
        
    Returns:
        Tuple of augmented image and adjusted annotations
    """
    try:
        import albumentations as A
    except ImportError:
        logger.warning("Albumentations not available, skipping augmentation")
        return image, annotations
    
    # Convert YOLO format annotations to albumentations format
    bboxes = []
    class_labels = []
    
    h, w = image.shape[:2]
    
    for ann in annotations:
        x_center, y_center, width, height = ann['yolo_coords']
        
        # Convert to albumentations format (x_min, y_min, x_max, y_max, normalized)
        x_min = x_center - width / 2
        y_min = y_center - height / 2
        x_max = x_center + width / 2
        y_max = y_center + height / 2
        
        bboxes.append([x_min, y_min, x_max, y_max])
        class_labels.append(ann['class_id'])
    
    # Define augmentation pipeline
    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.GaussianBlur(p=0.2),
        A.RandomRotate90(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.3),
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    # Apply augmentation
    try:
        augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)
        aug_image = augmented['image']
        aug_bboxes = augmented['bboxes']
        aug_labels = augmented['class_labels']
        
        # Convert back to annotation format
        aug_annotations = []
        for bbox, label in zip(aug_bboxes, aug_labels):
            x_min, y_min, x_max, y_max = bbox
            aug_annotations.append({
                'class_id': label,
                'yolo_coords': (x_min, y_min, x_max, y_max)
            })
        
        return aug_image, aug_annotations
        
    except Exception as e:
        logger.warning(f"Augmentation failed: {e}")
        return image, annotations


def create_mosaic(images: List[np.ndarray], annotations_list: List[List[Dict]],
                  output_size: Tuple[int, int] = (640, 640)) -> Tuple[np.ndarray, List[Dict]]:
    """
    Create mosaic of 4 images for data augmentation.
    
    Args:
        images: List of 4 images
        annotations_list: List of annotation lists for each image
        output_size: Size of output mosaic image
        
    Returns:
        Tuple of mosaic image and combined annotations
    """
    if len(images) != 4 or len(annotations_list) != 4:
        raise ValueError("Mosaic requires exactly 4 images and annotation lists")
    
    mosaic_w, mosaic_h = output_size
    half_w, half_h = mosaic_w // 2, mosaic_h // 2
    
    # Create empty mosaic
    mosaic = np.zeros((mosaic_h, mosaic_w, 3), dtype=np.uint8)
    combined_annotations = []
    
    # Positions for 4 quadrants
    positions = [
        (0, 0, half_w, half_h),           # Top-left
        (half_w, 0, mosaic_w, half_h),    # Top-right  
        (0, half_h, half_w, mosaic_h),    # Bottom-left
        (half_w, half_h, mosaic_w, mosaic_h)  # Bottom-right
    ]
    
    for i, (img, annotations) in enumerate(zip(images, annotations_list)):
        x1, y1, x2, y2 = positions[i]
        quad_w, quad_h = x2 - x1, y2 - y1
        
        # Resize image to fit quadrant
        img_resized = cv2.resize(img, (quad_w, quad_h))
        
        # Place in mosaic
        mosaic[y1:y2, x1:x2] = img_resized
        
        # Adjust annotations
        orig_h, orig_w = img.shape[:2]
        scale_x = quad_w / orig_w
        scale_y = quad_h / orig_h
        
        for ann in annotations:
            x_center, y_center, width, height = ann['yolo_coords']
            
            # Convert to pixel coordinates
            x_center_px = x_center * orig_w
            y_center_px = y_center * orig_h
            width_px = width * orig_w
            height_px = height * orig_h
            
            # Scale and translate
            new_x_center = (x_center_px * scale_x + x1) / mosaic_w
            new_y_center = (y_center_px * scale_y + y1) / mosaic_h
            new_width = (width_px * scale_x) / mosaic_w
            new_height = (height_px * scale_y) / mosaic_h
            
            # Add adjusted annotation
            combined_annotations.append({
                'class_id': ann['class_id'],
                'yolo_coords': (new_x_center, new_y_center, new_width, new_height)
            })
    
    return mosaic, combined_annotations


def validate_annotations(annotation_dir: str, class_count: int) -> List[str]:
    """
    Validate YOLO format annotation files.
    
    Args:
        annotation_dir: Directory containing annotation files
        class_count: Expected number of classes
        
    Returns:
        List of files with errors
    """
    error_files = []
    
    for ann_file in os.listdir(annotation_dir):
        if not ann_file.endswith('.txt'):
            continue
            
        ann_path = os.path.join(annotation_dir, ann_file)
        
        try:
            with open(ann_path, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    parts = line.strip().split()
                    
                    if len(parts) == 0:  # Empty line
                        continue
                        
                    if len(parts) != 5:
                        error_files.append(f"{ann_file}:line{line_num} - Wrong number of values")
                        continue
                    
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # Validate ranges
                        if class_id < 0 or class_id >= class_count:
                            error_files.append(f"{ann_file}:line{line_num} - Invalid class_id: {class_id}")
                        
                        if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                            error_files.append(f"{ann_file}:line{line_num} - Invalid center coordinates")
                        
                        if not (0 < width <= 1 and 0 < height <= 1):
                            error_files.append(f"{ann_file}:line{line_num} - Invalid dimensions")
                            
                    except ValueError as e:
                        error_files.append(f"{ann_file}:line{line_num} - Parse error: {e}")
                        
        except Exception as e:
            error_files.append(f"{ann_file} - File error: {e}")
    
    if error_files:
        logger.warning(f"Found {len(error_files)} annotation errors")
        for error in error_files:
            logger.warning(f"  - {error}")
    else:
        logger.info("All annotations validated successfully")
    
    return error_files


def main():
    """Example usage of utility functions."""
    # Split dataset
    if os.path.exists("data/processed") and os.path.exists("data/annotations"):
        splits = split_dataset(
            image_dir="data/processed",
            annotation_dir="data/annotations", 
            output_dir="data/dataset_split"
        )
        
        print("Dataset split completed:")
        for split, files in splits.items():
            print(f"  {split}: {len(files)} files")
    
    # Validate annotations
    if os.path.exists("data/annotations"):
        class_names = ["check", "deposit_slip", "signature", "amount", "date",
                      "account_number", "routing_number", "memo", "endorsement", "micr_line"]
        
        errors = validate_annotations("data/annotations", len(class_names))
        if not errors:
            print("All annotations are valid!")


if __name__ == "__main__":
    main()
