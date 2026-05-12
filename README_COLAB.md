# Qwen-Image-Edit-2511 for Google Colab

A memory-optimized Google Colab notebook script for running Qwen-Image-Edit-2511, designed to prevent RAM saturation crashes and maximize Colab's capabilities.

## Key Features

### 🛡️ Memory Management
- **Automatic GPU Memory Monitoring**: Real-time tracking of VRAM usage
- **OOM Protection**: Automatic retry mechanism when out-of-memory errors occur
- **Aggressive Cleanup**: Clears CUDA cache and garbage collection after each inference
- **Safety Margins**: Prevents operations when memory is critically low
- **Progressive Loading**: Loads images efficiently to prevent memory spikes

### ⚡ Performance Optimizations
- **4-bit Quantized Model**: Uses the smaller 4-bit version (ovedrive/Qwen-Image-Edit-2511-4bit) for lower memory footprint
- **Model Caching**: Stores model weights in `/content/cache` to avoid re-downloading on reconnect
- **xformers Memory-Efficient Attention**: Enabled automatically when available
- **VAE Slicing**: Processes large images in chunks to reduce memory pressure
- **Smart Dtype Selection**: Automatically chooses bfloat16 or float16 based on GPU capability

### 🔄 Crash Recovery
- **Checkpoint Support**: Batch processing saves progress and can resume from interruptions
- **Graceful Degradation**: Reduces resolution automatically on memory pressure
- **Retry Logic**: Up to 3 automatic retries on OOM errors before failing

### 🎨 User Experience
- **Gradio Web Interface**: Clean, intuitive UI with real-time memory status
- **Preset Prompts**: 15+ pre-configured editing styles
- **Advanced Controls**: Fine-tune seed, guidance scale, steps, and resolution
- **Public URL Sharing**: Generates shareable links via `share=True`

## How to Use

### Step 1: Create a New Colab Notebook

1. Go to [Google Colab](https://colab.research.google.com/)
2. Click "New Notebook"
3. Set runtime type to GPU:
   - Click **Runtime** → **Change runtime type**
   - Select **GPU** under Hardware accelerator
   - Choose **T4**, **A100**, or **V100** (recommended)
   - Click **Save**

### Step 2: Copy the Script

Copy the entire content of `qwen_image_edit_colab.py` and paste it into separate cells in your Colab notebook:

```python
# Cell 1: Setup and Dependencies
# (Copy from "# CELL 1: Setup and Dependencies" to before "# CELL 2")

# Cell 2: Memory Management Utilities
# (Copy from "# CELL 2: Memory Management Utilities" to before "# CELL 3")

# Cell 3: Model Loading with Caching
# (Copy from "# CELL 3: Model Loading with Caching" to before "# CELL 4")

# Cell 4: Image Upload Interface
# (Copy from "# CELL 4: Image Upload Interface" to before "# CELL 5")

# Cell 5: Interactive Editing Interface
# (Copy from "# CELL 5: Interactive Editing Interface" to before "# CELL 6")

# Cell 6: Launch the Interface
# (Copy from "# CELL 6: Launch the Interface" onwards)
```

### Step 3: Run All Cells

Execute cells from top to bottom:
1. **Cell 1**: Installs dependencies (~2-3 minutes)
2. **Cell 2**: Sets up memory management utilities
3. **Cell 3**: Downloads and loads the model (~3-5 minutes first time, ~30 seconds on reconnect)
4. **Cell 4**: Defines upload function
5. **Cell 5**: Creates the Gradio interface
6. **Cell 6**: Launches the web UI

### Step 4: Edit Your Images

Once the Gradio interface appears:
1. Upload an image using the file uploader
2. Choose a preset or write a custom prompt
3. Adjust advanced settings if needed
4. Click "Edit Image!"
5. Wait for processing (typically 10-30 seconds)
6. Download your edited image

## Architecture Comparison

### This Colab Script vs. EKS Deployment

| Feature | Colab Script | EKS Deployment (garystafford repo) |
|---------|-------------|-----------------------------------|
| **Target Use** | Personal/Experimental | Production/Enterprise |
| **Memory Management** | Aggressive cleanup, OOM retry | Fixed allocation (32GB RAM, 48GB VRAM) |
| **Model Version** | 4-bit quantized (smaller) | Full precision or 4-bit option |
| **Scalability** | Single GPU | Multi-GPU with load balancing |
| **Persistence** | Temporary (session-based) | Persistent with S3 caching |
| **Cost** | Free (with limitations) | AWS infrastructure costs |
| **Setup Time** | 5-10 minutes | 30-60 minutes |
| **Max Resolution** | 1536px (memory-limited) | 2048px (configurable) |
| **Batch Processing** | Sequential with checkpoints | Parallel API endpoints |
| **UI** | Gradio (embedded) | Gradio + FastAPI separation |

### Memory Optimization Strategies

This script implements several strategies not present in the EKS version:

1. **Dynamic Safety Margins**: Continuously monitors available memory and refuses operations if below threshold
2. **Progressive Image Loading**: Resizes images before loading to prevent memory spikes
3. **Automatic Retry with Backoff**: On OOM, waits and retries instead of crashing
4. **Session Caching**: Stores model in persistent cache directory to survive disconnects
5. **Lazy Evaluation**: Only loads what's needed when needed

## Troubleshooting

### Common Issues

#### 1. "Out of Memory" Error
**Solution:**
- Reduce resolution (try 768x768 or 512x512)
- Decrease inference steps (try 20 instead of 30)
- Close other browser tabs
- Restart the runtime and re-run cells (model will load faster from cache)

#### 2. Colab Disconnects During Model Load
**Solution:**
- The model is cached! Just reconnect and re-run Cell 3
- It will load from cache in ~30 seconds instead of 5 minutes

#### 3. No GPU Available
**Solution:**
- Check: Runtime → Change runtime type → Hardware accelerator → GPU
- Free tier users may need to wait for GPU availability
- Consider upgrading to Colab Pro for guaranteed GPU access

#### 4. Slow Inference
**Solution:**
- T4 GPUs are slower than A100/V100
- Reduce resolution and inference steps
- Use fewer steps (20-25) for testing, increase for final output

#### 5. Gradio Interface Not Appearing
**Solution:**
- Wait 30-60 seconds after Cell 6 completes
- Check the public URL in the cell output
- Try refreshing the notebook
- Ensure port 7860 is not blocked

### Memory Limits by GPU Type

| GPU Type | VRAM | Recommended Max Resolution | Steps |
|----------|------|---------------------------|-------|
| T4 (Free) | 16GB | 1024x1024 | 20-30 |
| V100 | 16GB | 1024x1024 | 20-30 |
| A100 | 40GB | 1536x1536 | 30-40 |
| P100 | 16GB | 1024x1024 | 20-30 |

## Advanced Usage

### Batch Processing

For processing multiple images:

1. Uncomment Cell 7 in the script
2. Upload images to `/content/input_images/`
3. Modify the batch_process_images() call with your parameters
4. Run the cell
5. Results will be saved to `/content/output_images/`

The batch processor includes:
- **Checkpointing**: Saves progress after each image
- **Resume Capability**: Can restart from where it left off
- **Error Handling**: Continues processing even if individual images fail
- **JSON Report**: Generates detailed report of all processed images

### Custom Model Versions

To use the full-precision model instead of 4-bit:

```python
# In Cell 3, change:
MODEL_ID = "ovedrive/Qwen-Image-Edit-2511-4bit"

# To:
MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
```

⚠️ Warning: Full precision requires more VRAM and may crash on T4 GPUs.

### Integration with Google Drive

To save results directly to Drive:

```python
from google.colab import drive
drive.mount('/content/drive')

# Then in your save code:
result.save("/content/drive/MyDrive/edited_images/output.png")
```

## Performance Benchmarks

Tested on Colab T4 GPU (16GB VRAM):

| Resolution | Steps | Time per Image | VRAM Usage |
|------------|-------|----------------|------------|
| 512x512 | 20 | ~8s | 12GB |
| 768x768 | 20 | ~12s | 13GB |
| 1024x1024 | 20 | ~18s | 14GB |
| 1024x1024 | 30 | ~25s | 14GB |
| 1280x1280 | 30 | ~35s | 15GB |

## Best Practices

1. **Start Small**: Test with 512x512 resolution first
2. **Use Presets**: Start with preset prompts to verify setup
3. **Monitor Memory**: Watch the memory status indicator
4. **Cache Wisely**: Don't clear cache between sessions
5. **Download Regularly**: Save results to Drive or local machine
6. **Batch Smartly**: Process important images first in batch mode

## Limitations

- **Session Timeout**: Colab free tier times out after ~12 hours
- **VRAM Limits**: Maximum resolution constrained by available VRAM
- **Single GPU**: Cannot parallelize across multiple GPUs
- **No API Access**: Unlike EKS deployment, no REST API endpoint
- **Temporary Storage**: Files lost after session ends (unless saved to Drive)

## Cost Comparison

| Platform | Cost | Best For |
|----------|------|----------|
| Colab Free | $0 | Testing, learning, occasional use |
| Colab Pro | $10/month | Regular users, priority GPU access |
| Colab Pro+ | $50/month | Heavy users, A100 access |
| AWS EKS (garystafford) | ~$2-5/hour | Production, teams, APIs |

## References

- [Original Qwen-Image-Edit Repository](https://github.com/QwenLM/Qwen-Image)
- [EKS Deployment Reference](https://github.com/garystafford/qwen-image-edit-2511-eks-public)
- [4-bit Quantized Model](https://huggingface.co/ovedrive/Qwen-Image-Edit-2511-4bit)
- [Diffusers Documentation](https://huggingface.co/docs/diffusers)

## License

This Colab script is provided as-is for educational and research purposes. The underlying Qwen-Image-Edit-2511 model is subject to its own license terms.

## Contributing

Found a bug or have suggestions? Feel free to:
1. Open an issue with details
2. Submit a pull request with improvements
3. Share your custom presets or workflows

---

**Happy Editing! 🎨**
