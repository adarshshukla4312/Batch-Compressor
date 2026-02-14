# AI Batch Captioner & Compressor

A high-performance batch image processing tool that uses AI to generate descriptive captions for your images and compresses them into high-efficiency AVIF format.

## 🚀 Key Features
- **AI Captioning**: Automatically describes image content using the BLIP (Bootstrapping Language-Image Pre-training) model.
- **AVIF Compression**: Aggressively compresses images into AVIF format while maintaining high visual quality.
- **Intelligent Naming**: Renames files based on the AI-generated captions (e.g., `a-sunny-beach.avif`).
- **GPU Acceleration**: Utilizes NVIDIA CUDA for fast AI inference and image processing.
- **ZIP Support**: Can process both folders and ZIP archives recursively.

## 🛠 Project Structure
- `app.py`: The Flet-based Graphical User Interface.
- `processor.py`: The core logic for AI captioning and AVIF compression.
- `click to launch.bat`: A robust launcher script that handles environment activation and diagnostics.
- `requirements.txt`: List of Python dependencies (including CUDA-specific Torch links).
- `venv_cuda/`: (Implicit) The recommended virtual environment for GPU processing.

## ⚙️ Technical Details
### How it Works
1. **Model Loading**: The app loads the `Salesforce/blip-image-captioning-base` model.
2. **Inference**: Each image is fed into the Vision-Encoder-Decoder model to produce a text description.
3. **Processing**:
   - Images larger than 1080p are automatically resized to optimize storage.
   - Images are converted to RGB format.
4. **Compression**: The `pillow-avif-plugin` handles the conversion to AVIF with a target quality of 50 (Customizable).
5. **Output**: Processed images are saved in the destination folder with descriptive slug-style filenames.

## 📋 Steps to Use

### 1. Prerequisites
- **NVIDIA GPU**: Recommended for faster processing.
- **Python 3.10+**: Ensure Python is installed on your system.
- **NVIDIA Drivers**: Ensure your drivers are up-to-date.

### 2. Setup (First Time)
If you are setting this up for the first time, create a virtual environment and install dependencies:
```bash
python -m venv venv_cuda
.\venv_cuda\Scripts\activate
pip install -r requirements.txt
```

### 3. Launching
Simply double-click **`click to launch.bat`**. 
- It will automatically look for `venv_cuda`.
- A terminal window will open first to show **SYSTEM DIAGNOSTICS**.
- Once the AI models are loaded into VRAM, the GUI will appear.

### 4. Processing Images
1. **Select Source**: Choose a folder containing images or a `.zip` file.
2. **Select Destination**: Choose where you want the processed AVIF files to be saved.
3. **Process**: Click "PROCESS IMAGES" and watch the **Execution Logs**.
   - Note: Logs are **selectable**, so you can copy the generated captions or error messages.

## ⚠️ Troubleshooting
- **GPU not detected**: Check the diagnostic logs in the terminal window. If it shows "Falling back to CPU", verify that your `venv_cuda` has the correct version of Torch installed (v2.6.0+cu124).
- **Batch file closes**: If the launcher closes immediately, right-click it and select "Edit" to ensure the paths are correct, or run `python app.py` manually in your terminal.
