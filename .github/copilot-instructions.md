# Copilot Instructions for YOLO Image Detection Project

<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

## Project Overview
This is a YOLO-based object detection project specifically designed for processing TIF format images from remote deposit documents. The project focuses on document analysis and automated annotation.

## Key Technologies
- **YOLO v8**: Primary object detection framework
- **OpenCV**: Image processing and manipulation
- **PyTorch**: Deep learning backend
- **Ultralytics**: YOLO implementation
- **PIL/Pillow**: TIF image format support

## Coding Guidelines
- Use type hints for all function parameters and return values
- Follow PEP 8 coding standards
- Include comprehensive docstrings for all classes and functions
- Implement proper error handling for file operations
- Use logging instead of print statements for debugging
- Create modular, reusable components

## Project Structure Guidelines
- Keep data processing scripts in `src/data/`
- Store model-related code in `src/models/`
- Place utilities in `src/utils/`
- Store configuration files in `config/`
- Keep training scripts in `scripts/`

## Specific Instructions
- When working with TIF images, always check for multi-page support
- Implement batch processing for large datasets
- Include progress bars for long-running operations
- Create comprehensive logging for model training
- Support both local and cloud storage paths
- Implement data validation before training
