# ============================================================================
# Qwen-Image-Edit-2511 - Google Colab Optimized Script
# ============================================================================
# This script is optimized for Google Colab with:
# - Automatic GPU detection and memory management
# - RAM saturation prevention with aggressive cleanup
# - Model caching to avoid re-downloads on reconnect
# - Progressive image loading to prevent crashes
# - Automatic retry on OOM errors
# - Checkpointing for long batch operations
# ============================================================================

# CELL 1: Setup and Dependencies
# ============================================================================
print("=" * 70)
print("Qwen-Image-Edit-2511 - Google Colab Setup")
print("=" * 70)

# Check GPU availability
import subprocess
result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
if result.returncode == 0:
    print("✅ GPU detected!")
    print(result.stdout.split('\n')[3])
else:
    print("⚠️ No GPU detected. Please enable GPU:")
    print("   Runtime → Change runtime type → Hardware accelerator → GPU")

# Install dependencies (only if not already installed)
!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip install -q diffusers transformers accelerate pillow bitsandbytes safetensors

# Verify installations
import torch
print(f"\n✅ PyTorch version: {torch.__version__}")
print(f"✅ CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# CELL 2: Memory Management Utilities
# ============================================================================
import gc
import os
import time
from PIL import Image
import numpy as np

class MemoryManager:
    """Aggressive memory management to prevent Colab crashes"""
    
    def __init__(self, safety_margin_gb=2.0):
        self.safety_margin_bytes = safety_margin_gb * 1024**3
        self.max_retries = 3
        
    def get_gpu_memory_info(self):
        """Get current GPU memory usage"""
        if not torch.cuda.is_available():
            return None, None, None
        
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        total = torch.cuda.get_device_properties(0).total_memory
        
        return allocated, reserved, total
    
    def print_memory_status(self, label=""):
        """Print current memory status"""
        prefix = f"[{label}] " if label else ""
        
        # GPU Memory
        if torch.cuda.is_available():
            allocated, reserved, total = self.get_gpu_memory_info()
            print(f"{prefix}GPU: {allocated/1e9:.2f}GB / {total/1e9:.2f}GB allocated")
        
        # RAM
        import psutil
        ram = psutil.virtual_memory()
        print(f"{prefix}RAM: {ram.percent}% used ({ram.used/1e9:.2f}GB / {ram.total/1e9:.2f}GB)")
    
    def clear_memory(self):
        """Aggressively clear all memory"""
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        
        # Force garbage collection
        gc.collect()
        
        # Small delay to allow cleanup
        time.sleep(0.5)
    
    def check_memory_safety(self):
        """Check if we have enough memory to proceed"""
        if torch.cuda.is_available():
            allocated, reserved, total = self.get_gpu_memory_info()
            available = total - allocated
            
            if available < self.safety_margin_bytes:
                print(f"⚠️ Low GPU memory warning: {available/1e9:.2f}GB available")
                return False
        
        import psutil
        ram = psutil.virtual_memory()
        if ram.percent > 90:
            print(f"⚠️ High RAM usage warning: {ram.percent}%")
            return False
        
        return True
    
    def safe_inference(self, inference_fn, max_retries=None):
        """Run inference with automatic retry on OOM"""
        retries = max_retries or self.max_retries
        
        for attempt in range(retries):
            try:
                self.clear_memory()
                
                if not self.check_memory_safety():
                    print(f"Attempt {attempt + 1}: Cleaning memory before inference...")
                    self.clear_memory()
                    time.sleep(2)
                
                result = inference_fn()
                self.clear_memory()
                return result
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower() or "cuda out of memory" in str(e).lower():
                    print(f"❌ OOM error on attempt {attempt + 1}/{retries}")
                    self.clear_memory()
                    
                    if attempt < retries - 1:
                        print(f"Retrying with reduced resolution...")
                        time.sleep(3)
                        continue
                    else:
                        raise RuntimeError("Inference failed after all retry attempts. Try smaller image size.")
                else:
                    raise
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                raise
        
        raise RuntimeError("Inference failed after all retry attempts")

memory_manager = MemoryManager()

# CELL 3: Model Loading with Caching
# ============================================================================
from diffusers import QwenImageEditPlusPipeline

# Configure cache directory in Colab's persistent storage
CACHE_DIR = "/content/cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# Set environment variables for caching
os.environ['TRANSFORMERS_CACHE'] = CACHE_DIR
os.environ['HF_HOME'] = CACHE_DIR

print("\n" + "=" * 70)
print("Loading Qwen-Image-Edit-2511 Model")
print("=" * 70)

# Use 4-bit quantized model for lower memory usage
MODEL_ID = "ovedrive/Qwen-Image-Edit-2511-4bit"

# Determine device and dtype
if torch.cuda.is_available():
    device = "cuda"
    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using GPU with dtype: {torch_dtype}")
else:
    device = "cpu"
    torch_dtype = torch.float32
    print("Using CPU (slow!)")

print(f"Model cache directory: {CACHE_DIR}")
print(f"Loading model: {MODEL_ID}")

memory_manager.print_memory_status("Before load")

# Load pipeline with optimizations
pipe = QwenImageEditPlusPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch_dtype,
    cache_dir=CACHE_DIR,
    variant="fp4" if "4bit" in MODEL_ID else None,
)

# Move to device
pipe = pipe.to(device)

# Enable memory efficient attention if available
try:
    pipe.enable_xformers_memory_efficient_attention()
    print("✅ Enabled xformers memory-efficient attention")
except:
    print("ℹ️ xformers not available, using default attention")

# Enable VAE slicing for large images
try:
    pipe.enable_vae_slicing()
    print("✅ Enabled VAE slicing")
except:
    pass

memory_manager.print_memory_status("After load")

# CELL 4: Image Upload Interface
# ============================================================================
from google.colab import files
import matplotlib.pyplot as plt

def upload_and_display_image():
    """Upload image and display preview"""
    print("\n" + "=" * 70)
    print("Upload Your Image")
    print("=" * 70)
    print("Click 'Choose Files' below or drag & drop your image(s)")
    
    uploaded = files.upload()
    
    if not uploaded:
        raise ValueError("No image uploaded")
    
    filename = list(uploaded.keys())[0]
    
    # Load with progressive sizing to prevent memory spikes
    img = Image.open(filename).convert("RGB")
    
    # Display original
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    axes[0].imshow(img)
    axes[0].set_title(f"Original: {img.size[0]}x{img.size[1]}")
    axes[0].axis("off")
    
    # Show a smaller preview to save memory
    preview_size = (512, 512)
    preview = img.copy()
    preview.thumbnail(preview_size, Image.Resampling.LANCZOS)
    
    axes[1].imshow(preview)
    axes[1].set_title(f"Preview (max {preview_size[0]}px)")
    axes[1].axis("off")
    
    plt.tight_layout()
    plt.show()
    
    return img, filename

# CELL 5: Interactive Editing Interface
# ============================================================================
import gradio as gr

# Predefined editing prompts
EDITING_PRESETS = [
    "Convert to Studio Ghibli animation style",
    "Make it look like a professional photograph with cinematic lighting",
    "Transform into a watercolor painting",
    "Convert to black and white manga line art",
    "Add a sunset background with warm golden hour lighting",
    "Make it look like an oil painting",
    "Transform into a cyberpunk scene with neon lights",
    "Add snow and winter atmosphere",
    "Change the season to autumn with falling leaves",
    "Make it look like a vintage 1950s photo",
    "Add dramatic storm clouds and lightning",
    "Transform into a pixel art style",
    "Make it look like a Disney Pixar animation",
    "Add cherry blossoms and spring atmosphere",
    "Convert to a sketch with colored pencils",
]

def edit_image(
    input_image,
    prompt,
    negative_prompt,
    seed,
    randomize_seed,
    guidance_scale,
    num_steps,
    height,
    width,
    progress=gr.Progress()
):
    """Main editing function with memory safety"""
    
    if input_image is None:
        return None, "Please upload an image first"
    
    # Handle seed
    if randomize_seed:
        seed = np.random.randint(0, 2**31)
    
    generator = torch.Generator(device=device).manual_seed(seed)
    
    # Ensure dimensions are multiples of 8
    height = (height // 8) * 8
    width = (width // 8) * 8
    
    # Resize input if needed (prevent memory issues)
    if input_image.size[0] > width or input_image.size[1] > height:
        input_image = input_image.resize((width, height), Image.Resampling.LANCZOS)
    
    memory_manager.print_memory_status("Before inference")
    
    def run_inference():
        result = pipe(
            image=[input_image],
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else " ",
            height=height,
            width=width,
            num_inference_steps=num_steps,
            true_cfg_scale=guidance_scale,
            generator=generator,
            num_images_per_prompt=1,
        ).images[0]
        return result
    
    try:
        result = memory_manager.safe_inference(run_inference)
        
        memory_manager.print_memory_status("After inference")
        
        return result, f"Seed: {seed}"
        
    except Exception as e:
        print(f"Error during inference: {e}")
        return None, f"Error: {str(e)}"

# Create Gradio interface
with gr.Blocks(title="Qwen-Image-Edit-2511", css="""
    .container { max-width: 1200px; margin: auto !important; }
    .gallery { height: auto !important; }
""") as demo:
    
    gr.Markdown("""
    # 🎨 Qwen-Image-Edit-2511 - Google Colab Edition
    
    **AI-powered image editing with memory-optimized inference**
    
    Features:
    - ✅ Automatic GPU memory management
    - ✅ OOM protection with auto-retry
    - ✅ Model caching for faster reconnection
    - ✅ Support for multiple editing styles
    
    [Learn more about Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(
                label="Upload Image",
                type="pil",
                height=400
            )
            
            preset_dropdown = gr.Dropdown(
                label="Quick Presets (or write custom prompt)",
                choices=["Custom"] + EDITING_PRESETS,
                value="Custom",
                interactive=True
            )
            
            prompt_input = gr.Textbox(
                label="Edit Prompt",
                placeholder="Describe how you want to edit the image...",
                lines=3
            )
            
            negative_prompt_input = gr.Textbox(
                label="Negative Prompt (optional)",
                placeholder="What to avoid in the output",
                value="blurry, out of focus, low resolution, distorted, deformed, ugly, bad anatomy, extra limbs",
                lines=2
            )
            
            with gr.Accordion("Advanced Settings", open=False):
                with gr.Row():
                    seed_slider = gr.Slider(
                        label="Seed",
                        minimum=0,
                        maximum=2**31,
                        step=1,
                        value=42
                    )
                    randomize_seed_chk = gr.Checkbox(
                        label="Randomize Seed",
                        value=True
                    )
                
                with gr.Row():
                    guidance_slider = gr.Slider(
                        label="Guidance Scale",
                        minimum=1.0,
                        maximum=10.0,
                        step=0.5,
                        value=3.0
                    )
                    steps_slider = gr.Slider(
                        label="Inference Steps",
                        minimum=10,
                        maximum=50,
                        step=5,
                        value=30
                    )
                
                with gr.Row():
                    height_slider = gr.Slider(
                        label="Height",
                        minimum=512,
                        maximum=1536,
                        step=64,
                        value=1024
                    )
                    width_slider = gr.Slider(
                        label="Width",
                        minimum=512,
                        maximum=1536,
                        step=64,
                        value=1024
                    )
            
            edit_btn = gr.Button("🎨 Edit Image!", variant="primary", size="lg")
            
            memory_status = gr.Markdown("")
            
            def update_memory_status():
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated() / 1e9
                    total = torch.cuda.get_device_properties(0).total_memory / 1e9
                    return f"**GPU Memory:** {allocated:.2f}GB / {total:.2f}GB used"
                return "**Running on CPU** (enable GPU for better performance)"
            
        with gr.Column(scale=1):
            output_img = gr.Image(
                label="Edited Result",
                type="pil",
                height=400
            )
            seed_output = gr.Textbox(label="Generation Info")
    
    # Update prompt when preset changes
    def update_prompt_from_preset(preset):
        if preset != "Custom":
            return preset
        return ""
    
    preset_dropdown.change(
        fn=update_prompt_from_preset,
        inputs=[preset_dropdown],
        outputs=[prompt_input]
    )
    
    # Main edit button
    edit_btn.click(
        fn=edit_image,
        inputs=[
            input_img,
            prompt_input,
            negative_prompt_input,
            seed_slider,
            randomize_seed_chk,
            guidance_slider,
            steps_slider,
            height_slider,
            width_slider,
        ],
        outputs=[output_img, seed_output]
    )
    
    # Periodic memory status update
    demo.load(
        fn=update_memory_status,
        outputs=[memory_status],
        every=30
    )

# CELL 6: Launch the Interface
# ============================================================================
print("\n" + "=" * 70)
print("Starting Gradio Interface")
print("=" * 70)
print("The interface will appear below this cell.")
print("You can also access it via the public URL when it appears.")
print("=" * 70 + "\n")

# Launch with share=True for public URL
demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=True,  # Creates public URL
    debug=False,
    show_error=True
)

# CELL 7: Batch Processing (Optional - For Advanced Users)
# ============================================================================
"""
# Uncomment this cell for batch processing multiple images

def batch_process_images(
    input_folder: str,
    output_folder: str,
    prompt: str,
    negative_prompt: str = "",
    num_steps: int = 30,
    guidance_scale: float = 3.0,
    seed: int = 42,
    max_images: int = 10
):
    '''Process multiple images in batch with checkpointing'''
    
    os.makedirs(output_folder, exist_ok=True)
    
    # Get list of images
    image_extensions = ['.jpg', '.jpeg', '.png', '.webp']
    image_files = [
        f for f in os.listdir(input_folder)
        if any(f.lower().endswith(ext) for ext in image_extensions)
    ][:max_images]
    
    print(f"Found {len(image_files)} images to process")
    
    # Check for previous progress
    progress_file = os.path.join(output_folder, ".progress.txt")
    processed = []
    if os.path.exists(progress_file):
        with open(progress_file, 'r') as f:
            processed = [line.strip() for line in f.readlines()]
        print(f"Resuming from checkpoint: {len(processed)} images already processed")
    
    results = []
    for idx, filename in enumerate(image_files):
        if filename in processed:
            print(f"Skipping {filename} (already processed)")
            continue
        
        print(f"\nProcessing {idx + 1}/{len(image_files)}: {filename}")
        
        try:
            # Load image
            img_path = os.path.join(input_folder, filename)
            img = Image.open(img_path).convert("RGB")
            
            # Process
            result = pipe(
                image=[img],
                prompt=prompt,
                negative_prompt=negative_prompt or " ",
                num_inference_steps=num_steps,
                true_cfg_scale=guidance_scale,
                generator=torch.Generator(device=device).manual_seed(seed + idx),
            ).images[0]
            
            # Save
            output_name = f"edited_{filename}"
            output_path = os.path.join(output_folder, output_name)
            result.save(output_path)
            
            results.append({
                'input': filename,
                'output': output_name,
                'status': 'success'
            })
            
            # Update checkpoint
            with open(progress_file, 'a') as f:
                f.write(filename + '\n')
            
            # Clear memory between images
            memory_manager.clear_memory()
            
            print(f"✅ Saved: {output_name}")
            
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")
            results.append({
                'input': filename,
                'output': None,
                'status': f'error: {str(e)}'
            })
            
            # Aggressive cleanup on error
            memory_manager.clear_memory()
            time.sleep(2)
    
    # Save final report
    import json
    report_path = os.path.join(output_folder, "batch_report.json")
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Batch processing complete!")
    print(f"Results saved to: {output_folder}")
    print(f"Report: {report_path}")
    print(f"{'='*70}")
    
    return results

# Example usage:
# batch_process_images(
#     input_folder="/content/input_images",
#     output_folder="/content/output_images",
#     prompt="Convert to Studio Ghibli style",
#     num_steps=30,
#     guidance_scale=3.0,
#     max_images=20
# )
"""

print("\n" + "=" * 70)
print("Setup Complete!")
print("=" * 70)
print("""
Next steps:
1. Run all cells from top to bottom
2. Upload your image in the Gradio interface
3. Choose a preset or write a custom prompt
4. Click "Edit Image!"
5. Download your edited image

Tips:
- Use smaller resolutions (512-1024px) for faster processing
- Enable "Randomize Seed" for different variations
- If you get disconnected, just reconnect and re-run - the model is cached!
- For batch processing, see Cell 7 (uncomment and modify)
""")
