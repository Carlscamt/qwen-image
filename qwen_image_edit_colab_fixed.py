# ======================================================================
# Qwen-Image-Edit-2511 - Google Colab (Memory-Optimized Version)
# ======================================================================
# This script is optimized for Google Colab Free Tier (T4 GPU, 16GB VRAM)
# It includes aggressive memory management to prevent OOM crashes
# ======================================================================

# CELL 1: Install Dependencies
# ----------------------------------------------------------------------
!pip install -q --upgrade diffusers transformers accelerate pillow torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip install -q xformers gradio

# Restart runtime after installation (uncomment if needed)
# import os; os.kill(os.getpid(), 9)

# CELL 2: System Setup & Memory Monitoring
# ----------------------------------------------------------------------
import os
import gc
import torch
from PIL import Image
import time

class MemoryManager:
    """Aggressive memory management for Colab"""
    
    @staticmethod
    def get_gpu_memory():
        if not torch.cuda.is_available():
            return 0, 0
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        return allocated, reserved
    
    @staticmethod
    def get_ram_usage():
        import psutil
        mem = psutil.virtual_memory()
        return mem.percent, mem.used / 1024**3, mem.total / 1024**3
    
    @staticmethod
    def cleanup():
        """Aggressive cleanup to prevent OOM"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        time.sleep(0.5)
    
    @staticmethod
    def print_status(label=""):
        gpu_alloc, gpu_reserv = MemoryManager.get_gpu_memory()
        ram_pct, ram_used, ram_total = MemoryManager.get_ram_usage()
        prefix = f"[{label}] " if label else ""
        print(f"{prefix}GPU: {gpu_alloc:.2f}GB / {gpu_reserv:.2f}GB reserved")
        print(f"{prefix}RAM: {ram_pct:.1f}% used ({ram_used:.2f}GB / {ram_total:.2f}GB)")

# Check GPU
print("=" * 70)
print("Qwen-Image-Edit-2511 - Google Colab Setup")
print("=" * 70)

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"✅ GPU detected: {gpu_name}")
    print(f"✅ GPU Memory: {gpu_memory:.2f} GB")
    
    # Select dtype based on GPU capability
    if gpu_memory >= 24:
        torch_dtype = torch.bfloat16
        print("→ Using bfloat16 (high VRAM GPU)")
    elif gpu_memory >= 16:
        torch_dtype = torch.float16
        print("→ Using float16 (medium VRAM GPU)")
    else:
        torch_dtype = torch.float32
        print("→ Using float32 (low VRAM GPU - may be slow)")
    
    device = "cuda"
else:
    print("⚠️ No GPU detected, using CPU (very slow)")
    torch_dtype = torch.float32
    device = "cpu"

print(f"✅ PyTorch version: {torch.__version__}")
print(f"✅ CUDA available: {torch.cuda.is_available()}")

MemoryManager.print_status("Initial")

# CELL 3: Load Model with Memory Optimizations
# ----------------------------------------------------------------------
from diffusers import QwenImageEditPlusPipeline
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

print("\n" + "=" * 70)
print("Loading Qwen-Image-Edit-2511 Model")
print("=" * 70)

# Use official model with manual memory optimizations
MODEL_ID = "Qwen/Qwen-Image-Edit-2511"

print(f"Model: {MODEL_ID}")
print(f"Device: {device}")
print(f"Dtype: {torch_dtype}")

MemoryManager.print_status("Before load")

# Clear cache before loading
MemoryManager.cleanup()

try:
    # Load with maximum memory optimizations
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        variant=None,  # Don't use variant - load default
    )
    
    if device == "cuda":
        # Enable memory-efficient attention
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("✅ xformers attention enabled")
        except Exception as e:
            print(f"⚠️ xformers not available: {e}")
        
        # Enable VAE slicing for large images
        pipe.enable_vae_slicing()
        print("✅ VAE slicing enabled")
        
        # Move to CUDA
        pipe.to(device)
    
    print("✅ Model loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("\nTrying alternative loading method...")
    
    # Fallback: Load components separately
    try:
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import AutoTokenizer, AutoModel
        
        MemoryManager.cleanup()
        
        # Load each component with explicit device mapping
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch_dtype,
            device_map={"": device},
            low_cpu_mem_usage=True,
        )
        
        if device == "cuda":
            pipe.enable_xformers_memory_efficient_attention()
            pipe.enable_vae_slicing()
            pipe.to(device)
        
        print("✅ Model loaded with fallback method!")
        
    except Exception as e2:
        print(f"❌ Failed to load model: {e2}")
        print("\n💡 Try these solutions:")
        print("   1. Restart the runtime (Runtime → Restart runtime)")
        print("   2. Use a paid Colab tier with more RAM")
        print("   3. Set HF_TOKEN in Colab secrets for faster downloads")
        raise

MemoryManager.print_status("After load")

# CELL 4: Interactive Image Editor (Gradio)
# ----------------------------------------------------------------------
import gradio as gr

def edit_image(input_img, prompt, negative_prompt, steps, cfg_scale, seed):
    """Process image editing request"""
    
    if input_img is None:
        return None, "Please upload an image first!"
    
    MemoryManager.cleanup()
    MemoryManager.print_status("Before edit")
    
    # Convert to RGB and resize if too large
    if isinstance(input_img, dict):  # Gradio image format
        input_img = input_img['composite']
    
    input_image = Image.fromarray(input_img).convert("RGB")
    
    # Resize if too large (prevent OOM)
    max_size = 1024
    if max(input_image.size) > max_size:
        ratio = max_size / max(input_image.size)
        new_size = (int(input_image.size[0] * ratio), int(input_image.size[1] * ratio))
        input_image = input_image.resize(new_size, Image.LANCZOS)
        print(f"Resized image to {new_size}")
    
    # Set generator
    if seed == -1:
        seed = torch.randint(0, 2**32, (1,)).item()
    generator = torch.Generator(device=device).manual_seed(int(seed))
    
    try:
        # Run inference
        with torch.inference_mode():
            result = pipe(
                image=[input_image],
                prompt=prompt,
                negative_prompt=negative_prompt if negative_prompt else " ",
                num_inference_steps=int(steps),
                true_cfg_scale=float(cfg_scale),
                guidance_scale=1.0,
                generator=generator,
                num_images_per_prompt=1,
            ).images[0]
        
        MemoryManager.cleanup()
        MemoryManager.print_status("After edit")
        
        return result, f"✅ Success! Seed: {seed}"
    
    except torch.cuda.OutOfMemoryError as e:
        MemoryManager.cleanup()
        return None, f"❌ Out of Memory! Try: smaller image, fewer steps, or restart runtime.\n{str(e)}"
    
    except Exception as e:
        MemoryManager.cleanup()
        return None, f"❌ Error: {str(e)}"

# Preset prompts
PRESET_PROMPTS = [
    "将这个人的头发染成金色",
    "给这个人戴上一副时尚太阳镜",
    "将背景改为夕阳下的海滩",
    "让这个人微笑",
    "将衣服换成红色连衣裙",
    "在这个人手中添加一杯咖啡",
    "将场景改为夜晚，添加霓虹灯光",
    "让这个人的表情更开心",
    "在背景中添加一些花朵",
    "将发型改为短发",
    "添加一副眼镜",
    "将季节改为冬天，添加雪花",
    "让这个人看起来更年轻",
    "添加一个帽子",
    "将背景改为办公室环境",
]

# Build Gradio interface
with gr.Blocks(title="Qwen Image Edit", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎨 Qwen-Image-Edit-2511 - Google Colab")
    gr.Markdown("**Memory-optimized version for T4/V100/A100 GPUs**")
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="numpy", label="Upload Image")
            
            prompt_input = gr.Textbox(
                label="Editing Prompt",
                placeholder="Describe what you want to change...",
                value="让这个人的表情更开心",
                lines=2
            )
            
            preset_btn = gr.Dropdown(
                choices=PRESET_PROMPTS,
                label="📋 Quick Prompts (Click to select)",
                value=None
            )
            
            neg_prompt = gr.Textbox(
                label="Negative Prompt (Optional)",
                placeholder="What to avoid...",
                value="模糊，低质量，畸形，多余肢体",
                lines=1
            )
            
            with gr.Row():
                steps_slider = gr.Slider(20, 50, value=40, step=1, label="Inference Steps")
                cfg_slider = gr.Slider(1.0, 7.0, value=4.0, step=0.5, label="CFG Scale")
            
            seed_input = gr.Number(value=-1, label="Seed (-1 for random)", precision=0)
            
            generate_btn = gr.Button("🚀 Edit Image", variant="primary", size="lg")
        
        with gr.Column(scale=1):
            output_image = gr.Image(label="Edited Result", type="pil")
            status_text = gr.Textbox(label="Status", interactive=False)
    
    # Event handlers
    preset_btn.change(
        fn=lambda x: x,
        inputs=[preset_btn],
        outputs=[prompt_input]
    )
    
    generate_btn.click(
        fn=edit_image,
        inputs=[input_image, prompt_input, neg_prompt, steps_slider, cfg_slider, seed_input],
        outputs=[output_image, status_text]
    )
    
    gr.Markdown("---")
    gr.Markdown("💡 **Tips:** If you get OOM errors, try smaller images or restart the runtime.")

# Launch
demo.queue(max_size=1).launch(share=True, debug=False)

# CELL 5: Batch Processing (Optional)
# ----------------------------------------------------------------------
# Uncomment this cell to process multiple images at once

"""
import glob
from pathlib import Path

# Create output directory
Path("/content/edited_images").mkdir(exist_ok=True)

# Example batch processing
def batch_edit(image_paths, prompt, output_dir="/content/edited_images"):
    results = []
    for i, img_path in enumerate(image_paths):
        print(f"\nProcessing {i+1}/{len(image_paths)}: {img_path}")
        
        try:
            img = Image.open(img_path).convert("RGB")
            
            # Resize if needed
            if max(img.size) > 1024:
                ratio = 1024 / max(img.size)
                img = img.resize((int(img.width * ratio), int(img.height * ratio)))
            
            result = pipe(
                image=[img],
                prompt=prompt,
                num_inference_steps=40,
                true_cfg_scale=4.0,
                generator=torch.Generator(device=device).manual_seed(42 + i),
            ).images[0]
            
            # Save
            output_path = f"{output_dir}/edited_{Path(img_path).name}"
            result.save(output_path)
            results.append(output_path)
            
            MemoryManager.cleanup()
            print(f"✅ Saved: {output_path}")
            
        except Exception as e:
            print(f"❌ Failed: {e}")
            continue
    
    return results

# Usage example:
# image_files = glob.glob("/content/input/*.jpg")
# edited = batch_edit(image_files, "让这个人微笑")
# print(f"\nProcessed {len(edited)} images")
"""

print("\n" + "=" * 70)
print("Setup complete! Use the Gradio interface above to edit images.")
print("=" * 70)
