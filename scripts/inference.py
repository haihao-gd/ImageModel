"""
Inference script for document detection
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.yolo_model import DocumentYOLOModel
from src.data.tif_processor import TifImageProcessor
import argparse
import cv2
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Run inference on document images')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--input', type=str, required=True, help='Input image or directory')
    parser.add_argument('--output_dir', type=str, default='predictions', help='Output directory')
    parser.add_argument('--conf_threshold', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--save_images', action='store_true', help='Save annotated images')
    parser.add_argument('--save_json', action='store_true', help='Save results as JSON')
    
    args = parser.parse_args()
    
    # Initialize model and processor
    model = DocumentYOLOModel(args.model_path)
    processor = TifImageProcessor()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if os.path.isfile(args.input):
        # Single file inference
        if args.input.lower().endswith(('.tif', '.tiff')):
            # Process TIF file first
            pages = processor.load_tif_image(args.input)
            
            for page_idx, page in enumerate(pages):
                # Save processed page temporarily
                temp_path = os.path.join(args.output_dir, f"temp_page_{page_idx}.jpg")
                processed = processor.preprocess_image(page)
                cv2.imwrite(temp_path, cv2.cvtColor(processed, cv2.COLOR_RGB2BGR))
                
                # Run inference
                detections = model.predict(temp_path, conf_threshold=args.conf_threshold)
                
                # Save results
                results_file = os.path.join(args.output_dir, f"results_page_{page_idx}.json")
                with open(results_file, 'w') as f:
                    json.dump(detections, f, indent=2)
                
                logger.info(f"Page {page_idx}: {len(detections)} detections")
                
                # Clean up temp file
                os.remove(temp_path)
        else:
            # Regular image file
            detections = model.predict(args.input, conf_threshold=args.conf_threshold)
            
            # Save results
            if args.save_json:
                results_file = os.path.join(args.output_dir, "results.json")
                with open(results_file, 'w') as f:
                    json.dump(detections, f, indent=2)
            
            logger.info(f"Found {len(detections)} detections")
            for det in detections:
                logger.info(f"  - {det['class_name']}: {det['confidence']:.3f}")
    
    elif os.path.isdir(args.input):
        # Directory inference
        results = model.predict_batch(args.input, output_dir=args.output_dir,
                                    conf=args.conf_threshold)
        
        if args.save_json:
            results_file = os.path.join(args.output_dir, "batch_results.json")
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
        
        total_detections = sum(len(dets) for dets in results.values())
        logger.info(f"Processed {len(results)} images, found {total_detections} total detections")
    
    else:
        logger.error(f"Input path does not exist: {args.input}")


if __name__ == "__main__":
    main()
