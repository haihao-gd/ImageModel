#!/usr/bin/env python3
"""
Demo script for YOLO Image Detection Project
Demonstrates the complete workflow from TIF processing to model training
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

try:
    from src.data.tif_processor import TifImageProcessor
    from src.data.annotation_tool import YOLOAnnotationManager
    from src.models.yolo_model import DocumentYOLOModel
    from src.utils.data_utils import split_dataset, validate_annotations
    
    print("✅ All imports successful!")
    
    # Initialize components
    processor = TifImageProcessor(target_size=(640, 640))
    annotation_manager = YOLOAnnotationManager()
    model = DocumentYOLOModel()
    
    print("\n🚀 YOLO Document Detection Project Demo")
    print("=" * 50)
    
    # Create sample directories
    sample_dirs = [
        "data/raw",
        "data/processed", 
        "data/annotations",
        "data/visualizations"
    ]
    
    for dir_path in sample_dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    print("✅ Sample directories created")
    
    # Create classes file
    annotation_manager.create_classes_file("config/classes.txt")
    print("✅ Classes file created with 10 document element classes")
    
    # Create dataset configuration
    dataset_yaml = model.create_dataset_yaml(
        dataset_path=str(Path("data").absolute()),
        train_images="processed",
        val_images="processed", 
        output_path="config/dataset.yaml"
    )
    print("✅ Dataset YAML configuration created")
    
    print("\n📋 Document Classes:")
    for i, class_name in enumerate(annotation_manager.class_names):
        print(f"  {i}: {class_name}")
    
    print("\n📁 Project Structure:")
    print(f"  📂 {project_root}")
    print("  ├── 📂 src/")
    print("  │   ├── 📂 data/")
    print("  │   │   ├── 📄 tif_processor.py")
    print("  │   │   └── 📄 annotation_tool.py")
    print("  │   ├── 📂 models/")
    print("  │   │   └── 📄 yolo_model.py")
    print("  │   └── 📂 utils/")
    print("  │       └── 📄 data_utils.py")
    print("  ├── 📂 scripts/")
    print("  │   ├── 📄 train_model.py")
    print("  │   └── 📄 inference.py")
    print("  ├── 📂 config/")
    print("  │   ├── 📄 dataset.yaml")
    print("  │   └── 📄 classes.txt")
    print("  └── 📂 data/")
    print("      ├── 📂 raw/")
    print("      ├── 📂 processed/")
    print("      ├── 📂 annotations/")
    print("      └── 📂 visualizations/")
    
    print("\n🎯 Next Steps:")
    print("1. Place your TIF images in data/raw/")
    print("2. Run: python scripts/train_model.py")
    print("3. Run inference: python scripts/inference.py --model_path [model_path] --input [image_path]")
    
    print("\n✨ Project setup complete! Ready for YOLO training.")

except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please ensure all dependencies are installed:")
    print("pip install -r requirements.txt")
    
except Exception as e:
    print(f"❌ Error: {e}")
    
finally:
    print("\n" + "=" * 50)
    print("Demo completed!")
