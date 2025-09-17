#!/usr/bin/env python3
"""
Example script to process remote deposit TIF images
This script demonstrates how to work with the specific TIF files mentioned
"""

import sys
import os
from pathlib import Path
import logging

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.data.tif_processor import TifImageProcessor
from src.data.annotation_tool import YOLOAnnotationManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def process_remote_deposit_images():
    """Process the specific remote deposit TIF images mentioned by the user."""
    
    print("🏦 Remote Deposit Document Processing")
    print("=" * 50)
    
    # Initialize processors
    processor = TifImageProcessor(target_size=(640, 640))
    annotation_manager = YOLOAnnotationManager()
    
    # Example TIF file paths from the user's request
    tif_files = [
        r"\\gdcfs01\NextEstate\Servers\QA\RemoteDeposit\Regular\202509\15\8157466_2.TIF",
        r"\\gdcfs01\NextEstate\Servers\QA\RemoteDeposit\Regular\202509\15\8157466_1.TIF"
    ]
    
    print("📄 Processing TIF Files:")
    for tif_path in tif_files:
        print(f"  - {tif_path}")
    
    # Create local sample files for demonstration
    # (In practice, you would use the actual network paths)
    print("\n📁 Setting up local sample structure...")
    
    sample_data_dir = "data/raw/sample_remote_deposit"
    os.makedirs(sample_data_dir, exist_ok=True)
    
    # Create sample file names based on the network paths
    sample_files = [
        f"{sample_data_dir}/8157466_2_sample.jpg",  # We'll use JPG for demo
        f"{sample_data_dir}/8157466_1_sample.jpg"
    ]
    
    print("\n🔄 Processing Workflow:")
    
    # Step 1: TIF Processing
    print("1️⃣ TIF Image Processing:")
    print("   - Multi-page TIF support")
    print("   - Convert to RGB format")
    print("   - Resize to 640x640 with padding")
    print("   - Extract document features")
    
    # Step 2: Annotation Generation
    print("\n2️⃣ Annotation Generation:")
    print("   - Generate sample YOLO annotations")
    print("   - Document-specific regions:")
    
    for i, class_name in enumerate(annotation_manager.class_names):
        print(f"     {i:2d}: {class_name}")
    
    # Step 3: Model Training Preparation
    print("\n3️⃣ Training Preparation:")
    print("   - Dataset splitting (70% train, 20% val, 10% test)")
    print("   - YOLO format validation")
    print("   - Dataset YAML configuration")
    
    # Step 4: Model Training
    print("\n4️⃣ YOLO Model Training:")
    print("   - YOLOv8 base model initialization")
    print("   - Custom document detection classes")
    print("   - Training with data augmentation")
    print("   - Model validation and metrics")
    
    # Step 5: Inference and Export
    print("\n5️⃣ Inference and Export:")
    print("   - Run predictions on new documents")
    print("   - Export to ONNX format")
    print("   - Batch processing capabilities")
    
    print("\n📊 Expected Outputs:")
    print("   - Processed images: data/processed/")
    print("   - YOLO annotations: data/annotations/")
    print("   - Visualization: data/visualizations/")
    print("   - Trained model: runs/train/")
    
    print("\n💡 Real-world Usage:")
    print(f"   # Process actual TIF files")
    print(f"   processor = TifImageProcessor()")
    print(f"   pages = processor.load_tif_image('{tif_files[0]}')")
    print(f"   processed_images = processor.process_batch(tif_files, 'output_dir')")
    print("")
    print(f"   # Generate annotations")  
    print(f"   manager = YOLOAnnotationManager()")
    print(f"   annotations = manager.generate_sample_annotations(image_path, 'annotations_dir')")
    print("")
    print(f"   # Train model")
    print(f"   model = DocumentYOLOModel()")
    print(f"   best_model = model.train('config/dataset.yaml', epochs=100)")
    
    print("\n🚀 To start processing your TIF files:")
    print("1. Copy your TIF files to data/raw/")
    print("2. Run: python scripts/train_model.py")
    print("3. Monitor training: runs/train/document_detection_*/")
    print("4. Run inference: python scripts/inference.py --model_path [path] --input [image]")
    
    return True


def create_sample_workflow():
    """Create a sample workflow file for processing documents."""
    
    workflow_content = """
# Document Processing Workflow

## 1. Data Preparation
- Place TIF files in `data/raw/`
- Files will be automatically processed to 640x640 JPG format
- Multi-page TIFs are split into individual images

## 2. Annotation
- Sample annotations are generated based on typical document layouts
- 10 classes: check, deposit_slip, signature, amount, date, etc.
- Annotations saved in YOLO format (normalized coordinates)

## 3. Training
- YOLOv8 model pre-trained on COCO dataset
- Fine-tuned for document detection
- Automatic dataset splitting and validation

## 4. Inference
- Run predictions on new documents
- Batch processing support
- Export results in various formats

## Class Mapping
0: check - The main check document
1: deposit_slip - Deposit slip form
2: signature - Signature areas
3: amount - Amount fields
4: date - Date fields  
5: account_number - Account number regions
6: routing_number - Routing number areas
7: memo - Memo fields
8: endorsement - Endorsement areas
9: micr_line - MICR line at bottom of checks

## Performance Metrics
- mAP@0.5: Mean Average Precision at IoU threshold 0.5
- mAP@0.5:0.95: Mean Average Precision across IoU thresholds
- Precision/Recall per class
- Training/validation loss curves
"""
    
    with open("WORKFLOW.md", "w") as f:
        f.write(workflow_content)
    
    print("✅ Created WORKFLOW.md with detailed processing instructions")


if __name__ == "__main__":
    try:
        success = process_remote_deposit_images()
        if success:
            create_sample_workflow()
            print("\n✨ Remote deposit processing setup complete!")
        
    except Exception as e:
        logger.error(f"Error in processing: {e}")
        print(f"❌ Error: {e}")
    
    finally:
        print("\n" + "=" * 50)
        print("Processing demo completed!")
