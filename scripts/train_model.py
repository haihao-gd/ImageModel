"""
Training script for YOLO document detection model
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.yolo_model import DocumentYOLOModel
from src.data.tif_processor import TifImageProcessor
from src.data.annotation_tool import YOLOAnnotationManager
from src.utils.data_utils import split_dataset, validate_annotations, visualize_dataset_stats
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train YOLO model for document detection')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--img_size', type=int, default=640, help='Image size')
    parser.add_argument('--model_size', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'], 
                       help='Model size (n=nano, s=small, m=medium, l=large, x=xlarge)')
    
    args = parser.parse_args()
    
    # Initialize components
    model = DocumentYOLOModel()
    processor = TifImageProcessor()
    annotation_manager = YOLOAnnotationManager()
    
    # Paths
    raw_data_dir = os.path.join(args.data_dir, 'raw')
    processed_dir = os.path.join(args.data_dir, 'processed')
    annotations_dir = os.path.join(args.data_dir, 'annotations')
    split_dir = os.path.join(args.data_dir, 'dataset_split')
    
    # Step 1: Process TIF images
    logger.info("Step 1: Processing TIF images...")
    if os.path.exists(raw_data_dir):
        tif_files = [f for f in os.listdir(raw_data_dir) 
                    if f.lower().endswith(('.tif', '.tiff'))]
        
        if tif_files:
            tif_paths = [os.path.join(raw_data_dir, f) for f in tif_files]
            processor.process_batch(tif_paths, processed_dir)
            logger.info(f"Processed {len(tif_files)} TIF files")
        else:
            logger.warning("No TIF files found in raw data directory")
    
    # Step 2: Generate sample annotations
    logger.info("Step 2: Generating sample annotations...")
    if os.path.exists(processed_dir):
        processed_files = [f for f in os.listdir(processed_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_file in processed_files:
            img_path = os.path.join(processed_dir, img_file)
            annotation_manager.generate_sample_annotations(img_path, annotations_dir)
        
        logger.info(f"Generated annotations for {len(processed_files)} images")
    
    # Step 3: Validate annotations
    logger.info("Step 3: Validating annotations...")
    errors = validate_annotations(annotations_dir, len(annotation_manager.class_names))
    if errors:
        logger.error("Please fix annotation errors before training")
        return
    
    # Step 4: Generate dataset statistics
    logger.info("Step 4: Generating dataset statistics...")
    stats = visualize_dataset_stats(
        annotations_dir, 
        annotation_manager.class_names,
        output_path=os.path.join(args.data_dir, 'dataset_stats.png')
    )
    logger.info(f"Dataset contains {stats['total_objects']} objects across {stats['total_files']} images")
    
    # Step 5: Split dataset
    logger.info("Step 5: Splitting dataset...")
    splits = split_dataset(processed_dir, annotations_dir, split_dir)
    
    # Step 6: Create dataset configuration
    logger.info("Step 6: Creating dataset configuration...")
    dataset_yaml = model.create_dataset_yaml(
        dataset_path=os.path.abspath(split_dir),
        train_images="train/images",
        val_images="val/images",
        output_path="config/dataset.yaml"
    )
    
    # Step 7: Create classes file
    annotation_manager.create_classes_file("config/classes.txt")
    
    # Step 8: Train model
    logger.info("Step 8: Starting model training...")
    
    try:
        best_model_path = model.train(
            data_config=dataset_yaml,
            epochs=args.epochs,
            imgsz=args.img_size,
            batch=args.batch_size,
            device='auto',  # Use GPU if available
            workers=4,
            patience=50,
            save_period=10,
            plots=True,
            val=True
        )
        
        logger.info(f"Training completed! Best model saved to: {best_model_path}")
        
        # Step 9: Validate trained model
        logger.info("Step 9: Validating trained model...")
        metrics = model.validate(dataset_yaml, best_model_path)
        
        logger.info("Training Summary:")
        logger.info(f"  - mAP@0.5: {metrics['mAP50']:.3f}")
        logger.info(f"  - mAP@0.5:0.95: {metrics['mAP50_95']:.3f}")
        logger.info(f"  - Precision: {metrics['precision']:.3f}")
        logger.info(f"  - Recall: {metrics['recall']:.3f}")
        
        # Step 10: Export model for inference
        logger.info("Step 10: Exporting model...")
        try:
            onnx_path = model.export_model(best_model_path, 'onnx')
            logger.info(f"Model exported to ONNX format: {onnx_path}")
        except Exception as e:
            logger.warning(f"Failed to export model: {e}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return
    
    logger.info("Training pipeline completed successfully!")


if __name__ == "__main__":
    main()
