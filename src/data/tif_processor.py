"""
TIF Image Processor for Remote Deposit Documents
Handles TIF format conversion, preprocessing, and multi-page support
"""

import cv2
import numpy as np
from PIL import Image
import os
import logging
from typing import List, Tuple, Optional
from pathlib import Path
import warnings

# Suppress PIL warnings for TIF files
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TifImageProcessor:
    """Process TIF images for YOLO training and inference."""
    
    def __init__(self, target_size: Tuple[int, int] = (640, 640)):
        """
        Initialize the TIF processor.
        
        Args:
            target_size: Target size for processed images (width, height)
        """
        self.target_size = target_size
        
    def load_tif_image(self, image_path: str) -> List[np.ndarray]:
        """
        Load TIF image and handle multi-page TIF files.
        
        Args:
            image_path: Path to the TIF image
            
        Returns:
            List of image arrays (one for each page)
        """
        try:
            with Image.open(image_path) as img:
                pages = []
                
                # Handle multi-page TIF files
                try:
                    while True:
                        # Convert to RGB if necessary
                        if img.mode != 'RGB':
                            img_rgb = img.convert('RGB')
                        else:
                            img_rgb = img.copy()
                        
                        # Convert PIL to numpy array
                        img_array = np.array(img_rgb)
                        pages.append(img_array)
                        
                        img.seek(img.tell() + 1)
                except EOFError:
                    pass  # End of pages
                    
                logger.info(f"Loaded {len(pages)} page(s) from {image_path}")
                return pages
                
        except Exception as e:
            logger.error(f"Error loading TIF image {image_path}: {str(e)}")
            return []
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for YOLO training.
        
        Args:
            image: Input image array
            
        Returns:
            Preprocessed image array
        """
        # Resize while maintaining aspect ratio
        h, w = image.shape[:2]
        target_w, target_h = self.target_size
        
        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create padded image
        padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        
        # Calculate padding
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        
        # Place resized image in center
        padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
        
        return padded
    
    def process_batch(self, image_paths: List[str], output_dir: str) -> List[str]:
        """
        Process a batch of TIF images.
        
        Args:
            image_paths: List of TIF image paths
            output_dir: Output directory for processed images
            
        Returns:
            List of output file paths
        """
        output_paths = []
        os.makedirs(output_dir, exist_ok=True)
        
        for image_path in image_paths:
            try:
                pages = self.load_tif_image(image_path)
                
                for page_idx, page in enumerate(pages):
                    processed = self.preprocess_image(page)
                    
                    # Generate output filename
                    base_name = Path(image_path).stem
                    if len(pages) > 1:
                        output_name = f"{base_name}_page_{page_idx:02d}.jpg"
                    else:
                        output_name = f"{base_name}.jpg"
                    
                    output_path = os.path.join(output_dir, output_name)
                    
                    # Save processed image
                    cv2.imwrite(output_path, cv2.cvtColor(processed, cv2.COLOR_RGB2BGR))
                    output_paths.append(output_path)
                    
                    logger.info(f"Processed and saved: {output_path}")
                    
            except Exception as e:
                logger.error(f"Error processing {image_path}: {str(e)}")
                
        return output_paths
    
    def extract_document_features(self, image: np.ndarray) -> dict:
        """
        Extract features relevant to remote deposit documents.
        
        Args:
            image: Input image array
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Calculate image statistics
        features['mean_intensity'] = np.mean(gray)
        features['std_intensity'] = np.std(gray)
        features['height'], features['width'] = image.shape[:2]
        
        # Detect edges (potential document boundaries)
        edges = cv2.Canny(gray, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # Find contours (potential text regions or objects)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        features['contour_count'] = len(contours)
        
        return features


def main():
    """Process TIF images from data/raw directory."""
    processor = TifImageProcessor(target_size=(640, 640))
    
    # Get all TIF files from raw directory
    import os
    import glob
    
    raw_dir = "data/raw"
    tif_pattern = os.path.join(raw_dir, "*.TIF")
    tif_paths = glob.glob(tif_pattern)
    
    if not tif_paths:
        print("No TIF files found in data/raw directory")
        return
    
    print(f"Found {len(tif_paths)} TIF files")
    
    # Process first 50 images to start
    selected_paths = tif_paths[:50]
    print(f"Processing first {len(selected_paths)} TIF files...")
    
    # Process images
    output_dir = "data/processed"
    processed_paths = processor.process_batch(selected_paths, output_dir)
    
    print(f"Successfully processed {len(processed_paths)} images:")
    for path in processed_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
