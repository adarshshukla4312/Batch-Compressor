import os
import re
import subprocess
import zipfile
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
import tempfile
import shutil
import pillow_avif

class ImageProcessor:
    def __init__(self, log_callback=None):
        self.log_callback = log_callback
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            self.log(f"SUCCESS: Using NVIDIA GPU Acceleration ({gpu_name})")
        else:
            self.log(f"WARNING: NVIDIA GPU not detected by PyTorch (v{torch.__version__}). Falling back to CPU.")
            self.log("TIP: Ensure you are using the 'venv_cuda' environment and have the latest NVIDIA drivers.")
        
        self.log("Loading AI models (this may take a while on first run)...")
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(self.device)
        self.log("Models loaded successfully.")

    def log(self, message):
        if self.log_callback:
            self.log_callback(message)
        print(message)

    def clean_caption(self, caption):
        # Remove non-alphanumeric and split into words
        clean = re.sub(r'[^a-zA-Z0-9\s]', '', caption).strip().lower()
        words = clean.split()
        # Take only the first 3 words for the filename
        short_name = '-'.join(words[:3])
        return short_name if short_name else "image"

    def resize_if_needed(self, img):
        max_w, max_h = 1920, 1080
        w, h = img.size
        if w > max_w or h > max_h:
            ratio = min(max_w / w, max_h / h)
            new_size = (int(w * ratio), int(h * ratio))
            self.log(f"Resizing from {w}x{h} to {new_size[0]}x{new_size[1]}")
            return img.resize(new_size, Image.Resampling.LANCZOS)
        return img

    def generate_caption(self, img):
        inputs = self.blip_processor(img, return_tensors="pt").to(self.device)
        out = self.blip_model.generate(**inputs)
        caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
        return caption

    def process_image(self, input_path, output_dir, quality=50, effort=4):
        try:
            filename = os.path.basename(input_path)
            self.log(f"Processing: {filename}")
            
            with Image.open(input_path) as img:
                # 1. Resize if needed
                img = self.resize_if_needed(img)
                # 2. Convert to RGB if necessary (for captioning and compression)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # 3. Generate Caption
                caption = self.generate_caption(img)
                self.log(f"Generated caption: {caption}")
                
                # 4. Clean caption for filename
                clean_name = self.clean_caption(caption)
                
                # 5. Compress using pillow-avif-plugin
                self.log(f"Compressing to AVIF (Quality: {quality}%, Effort/Speed: {effort})...")
                
                output_path = os.path.join(output_dir, f"{clean_name}.avif")
                # effort is mapped to speed in pillow-avif-plugin (0=slowest, 10=fastest)
                # squoosh effort 4 is roughly equivalent to a medium-high effort
                # pillow-avif speed: Higher number is faster, lower is better compression.
                # In squoosh, higher effort is better compression (slower).
                # So we map squoosh effort 4 to pillow-avif speed (10 - effort) or similar.
                speed = max(0, min(10, 10 - effort))
                
                img.save(output_path, "AVIF", quality=quality, speed=speed)
                self.log(f"Successfully saved as {clean_name}.avif")
                        
        except Exception as e:
            self.log(f"Error processing {input_path}: {str(e)}")

    def process_all(self, source_path, output_dir, quality=50, effort=4):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        temp_extract_dir = None
        
        if source_path.lower().endswith('.zip'):
            self.log("Extracting ZIP file...")
            temp_extract_dir = tempfile.mkdtemp()
            with zipfile.ZipFile(source_path, 'r') as zip_ref:
                zip_ref.extractall(temp_extract_dir)
            work_dir = temp_extract_dir
        else:
            work_dir = source_path

        valid_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
        files = [f for f in os.listdir(work_dir) if f.lower().endswith(valid_extensions)]
        
        total = len(files)
        self.log(f"Found {total} images to process.")
        
        for i, filename in enumerate(files):
            full_path = os.path.join(work_dir, filename)
            self.process_image(full_path, output_dir, quality, effort)
            
        if temp_extract_dir:
            shutil.rmtree(temp_extract_dir)
            
        self.log("All tasks completed.")

if __name__ == "__main__":
    # Test stub
    pass
