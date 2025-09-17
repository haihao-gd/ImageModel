# YOLO Document Detection Model

This project implements a YOLO-based object detection system specifically designed for processing TIF format images from remote deposit documents. The system can detect various document elements such as checks, signatures, amounts, dates, and other banking-related fields.

## Features

- **TIF Image Processing**: Handle multi-page TIF files with proper preprocessing
- **Automated Annotation**: Generate sample annotations for document elements
- **YOLO Training**: Train custom YOLO models for document detection
- **Inference Engine**: Run predictions on new document images
- **Data Augmentation**: Enhance dataset with various augmentation techniques
- **Model Export**: Export trained models to ONNX format for deployment

## Project Structure

```
ImageModel/
├── .github/
│   └── copilot-instructions.md    # Copilot configuration
├── src/
│   ├── data/
│   │   ├── tif_processor.py       # TIF image processing
│   │   └── annotation_tool.py     # Data annotation utilities
│   ├── models/
│   │   └── yolo_model.py         # YOLO model implementation
│   └── utils/
│       └── data_utils.py         # Dataset utilities
├── scripts/
│   ├── train_model.py            # Training script
│   └── inference.py              # Inference script
├── config/                       # Configuration files
├── data/
│   ├── raw/                     # Raw TIF images
│   ├── processed/               # Processed images
│   ├── annotations/             # YOLO format annotations
│   └── dataset_split/           # Train/val/test splits
└── requirements.txt
```

## Installation

1. Clone or download this project
2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare Your Data

Place your TIF images in the `data/raw/` directory:

```bash
# Example TIF files
data/raw/8157466_1.TIF
data/raw/8157466_2.TIF
```

### 2. Train the Model

Run the complete training pipeline:

```bash
python scripts/train_model.py --epochs 100 --batch_size 16
```

This will:
- Process TIF images and convert them to YOLO format
- Generate sample annotations for document elements
- Split the dataset into train/validation/test sets
- Train a YOLO model
- Validate and export the trained model

### 3. Run Inference

Use the trained model to detect objects in new images:

```bash
# Single image
python scripts/inference.py --model_path runs/train/document_detection_*/weights/best.pt --input path/to/image.tif --save_json

# Batch inference
python scripts/inference.py --model_path runs/train/document_detection_*/weights/best.pt --input data/raw/ --output_dir predictions/
```

## Document Classes

The model can detect the following document elements:

1. **check** - Check/cheque documents
2. **deposit_slip** - Deposit slip forms
3. **signature** - Signature areas
4. **amount** - Amount fields
5. **date** - Date fields
6. **account_number** - Account number areas
7. **routing_number** - Routing number areas
8. **memo** - Memo fields
9. **endorsement** - Endorsement areas
10. **micr_line** - MICR line at bottom of checks

## Configuration

### Training Parameters

Modify training parameters in `scripts/train_model.py` or pass them as arguments:

- `--epochs`: Number of training epochs (default: 100)
- `--batch_size`: Training batch size (default: 16)
- `--img_size`: Input image size (default: 640)
- `--model_size`: YOLO model size - n/s/m/l/x (default: n)

### Data Processing

TIF images are automatically:
- Converted to RGB format
- Resized to 640x640 pixels with padding
- Normalized for YOLO training

## Sample Annotations

The system generates sample annotations based on typical document layouts:

- **Check**: Usually covers most of the document area
- **Amount**: Typically in upper-right area
- **Date**: Usually in upper-left area  
- **Signature**: Lower-right area of checks
- **MICR Line**: Bottom of checks

## Model Performance

The model outputs standard YOLO metrics:
- **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
- **mAP@0.5:0.95**: Mean Average Precision across IoU thresholds 0.5-0.95
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)

## Advanced Usage

### Custom Annotations

Create your own annotations using the annotation manager:

```python
from src.data.annotation_tool import YOLOAnnotationManager

manager = YOLOAnnotationManager()

# Define custom annotations
annotations = [
    {
        'class_id': 0,  # check
        'bbox': (x_min, y_min, x_max, y_max)
    }
]

# Save annotations
manager.save_yolo_annotation(image_path, annotations, output_dir)
```

### Data Augmentation

Enable data augmentation during training:

```python
from src.utils.data_utils import augment_image

# Apply augmentation
aug_image, aug_annotations = augment_image(image, annotations)
```

### Model Export

Export trained models to different formats:

```python
from src.models.yolo_model import DocumentYOLOModel

model = DocumentYOLOModel()
onnx_path = model.export_model(model_path, 'onnx')
```

## Troubleshooting

### Common Issues

1. **Import Errors**: Make sure all dependencies are installed with `pip install -r requirements.txt`

2. **CUDA/GPU Issues**: The model automatically detects GPU availability. For CPU-only training, it will use CPU automatically.

3. **Memory Issues**: Reduce batch size if you encounter out-of-memory errors:
   ```bash
   python scripts/train_model.py --batch_size 8
   ```

4. **TIF Processing Issues**: Ensure TIF files are valid and accessible. Check file permissions for network paths.

### Performance Tips

- Use GPU for faster training: Install `torch` with CUDA support
- Increase batch size if you have sufficient GPU memory
- Use larger model sizes (s/m/l/x) for better accuracy
- Collect more diverse training data for better generalization

## License

This project is for educational and research purposes. Please ensure compliance with your organization's data handling policies when processing sensitive financial documents.

## Contributing

1. Follow the coding guidelines in `.github/copilot-instructions.md`
2. Add type hints to all functions
3. Include comprehensive docstrings
4. Write unit tests for new functionality
5. Update this README for any new features
