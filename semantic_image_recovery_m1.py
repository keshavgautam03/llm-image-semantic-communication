# semantic_image_recovery.py
import os
import random
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import torch
from torchvision import transforms

from dotenv import load_dotenv
from huggingface_hub import login as hf_login
from transformers import AutoProcessor, BlipForConditionalGeneration, pipeline
from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler

from IPython.display import Image as IPyImage, display  # 👈 for Colab display

# -------------------------
# Config
# -------------------------
IMAGES_DIR = "images"
OUT_DIR = os.path.join(os.getcwd(), "out")   # 👈 always save here
N_IMAGES = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BLIP_MODEL = "Salesforce/blip-image-captioning-large"
REPAIR_MODEL = "google/flan-t5-base"
SD_MODEL = "runwayml/stable-diffusion-v1-5"

QUANT_DTYPE = np.int8
BIT_FLIP_RATE = 0.001

# -------------------------
# Hugging Face login
# -------------------------
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_HUB_TOKEN")
if HF_TOKEN is None:
    raise ValueError("⚠️ Hugging Face token not found in .env")
hf_login(HF_TOKEN)

# -------------------------
# Utilities
# -------------------------
def ensure_dirs():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

def load_image(path, size=512):
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), resample=Image.LANCZOS)
    return img

to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

def pil_from_tensor(tensor):
    t = tensor.clamp(-1, 1).cpu()
    t = (t + 1) / 2
    t = (t * 255).permute(1, 2, 0).numpy().astype(np.uint8)
    return Image.fromarray(t)

# -------------------------
# Load models
# -------------------------
print("✅ Device:", DEVICE)

print("⏳ Loading BLIP...")
processor = AutoProcessor.from_pretrained(BLIP_MODEL)
blip = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL).to(DEVICE)

print("⏳ Loading Flan-T5...")
repair_pipe = pipeline("text2text-generation", model=REPAIR_MODEL,
                       device=0 if DEVICE.startswith("cuda") else -1)

print("⏳ Loading Stable Diffusion Img2Img...")
sd_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    SD_MODEL,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    safety_checker=None,
    use_safetensors=True
)
sd_pipe.scheduler = DPMSolverMultistepScheduler.from_config(sd_pipe.scheduler.config)
sd_pipe = sd_pipe.to(DEVICE)
sd_pipe.enable_attention_slicing()
sd_vae = sd_pipe.vae

# -------------------------
# Functions
# -------------------------
def caption_image(pil_img):
    inputs = processor(images=pil_img, return_tensors="pt").to(DEVICE)
    inputs = {k: v.to(dtype=blip.dtype) for k, v in inputs.items()}
    out = blip.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0], skip_special_tokens=True)

def corrupt_text(text, p=0.08):
    chars = list(text)
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.;:!?'-"
    for i in range(len(chars)):
        if random.random() < p:
            chars[i] = random.choice(alphabet)
    return "".join(chars)

def repair_caption(corrupted):
    prompt = f"Repair this caption:\n\nCORRUPTED: {corrupted}\n\nREPAIRED:"
    res = repair_pipe(prompt, max_length=80, do_sample=False)
    return res[0]['generated_text'].strip()

def encode_image_to_latent(pil_img):
    img_tensor = to_tensor(pil_img).unsqueeze(0).to(DEVICE)
    img_tensor = img_tensor.to(dtype=sd_vae.dtype)   # 👈 match dtype
    with torch.no_grad():
        latent_dist = sd_vae.encode(img_tensor).latent_dist
        latent = latent_dist.sample()
    return latent.cpu().numpy()

def quantize_latent(latent_np):
    scale = np.max(np.abs(latent_np)) + 1e-9
    scaled = latent_np / scale
    q = (scaled * np.iinfo(QUANT_DTYPE).max).astype(QUANT_DTYPE)
    return q, float(scale)

def corrupt_bytes(q_np, bit_flip_rate=BIT_FLIP_RATE):
    b = q_np.view(np.uint8)
    total_bytes = b.size
    n_flip = max(1, int(total_bytes * bit_flip_rate))
    inds = np.random.choice(total_bytes, size=n_flip, replace=False)
    for idx in inds:
        bit = 1 << np.random.randint(0, 8)
        b.flat[idx] = np.uint8(b.flat[idx] ^ bit)
    return b.view(q_np.dtype)

def dequantize_latent(q_np, scale):
    return (q_np.astype(np.float32) / np.iinfo(QUANT_DTYPE).max) * scale

def decode_latent_to_image(latent_np):
    latent_t = torch.from_numpy(latent_np).to(DEVICE).to(dtype=sd_vae.dtype)
    with torch.no_grad():
        decoded = sd_vae.decode(latent_t).sample
    return pil_from_tensor(decoded[0])

def refine_with_img2img(init_img, prompt, strength=0.6, steps=25, guidance=7.5):
    result = sd_pipe(prompt=prompt, image=init_img, strength=strength,
                     guidance_scale=guidance, num_inference_steps=steps)
    return result.images[0]

# -------------------------
# Main
# -------------------------
def run_pipeline(n_images=N_IMAGES, char_noise=0.1, bit_flip_rate=BIT_FLIP_RATE):
    ensure_dirs()
    image_paths = list(Path(IMAGES_DIR).glob("*.jpg")) + list(Path(IMAGES_DIR).glob("*.png"))
    image_paths = image_paths[:n_images]

    for p in tqdm(image_paths, desc="Images"):
        print("\n📷 Processing:", p.name)
        pil = load_image(p, size=512)

        caption = caption_image(pil)
        print("📝 Caption:", caption)

        corrupted = corrupt_text(caption, p=char_noise)
        print("⚡ Corrupted:", corrupted)

        repaired = repair_caption(corrupted)
        print("🔧 Repaired:", repaired)

        latent = encode_image_to_latent(pil)
        q, scale = quantize_latent(latent)
        q_corrupted = corrupt_bytes(q, bit_flip_rate)
        latent_rec = dequantize_latent(q_corrupted, scale)

        noisy_recon = decode_latent_to_image(latent_rec)
        noisy_path = Path(OUT_DIR)/f"{p.stem}_noisy.png"
        noisy_recon.save(noisy_path)

        final = refine_with_img2img(noisy_recon, repaired, strength=0.6, steps=30)
        final_path = Path(OUT_DIR)/f"{p.stem}_final.png"
        final.save(final_path)

        orig_path = Path(OUT_DIR)/f"{p.stem}_original.png"
        pil.save(orig_path)

        # 👇 Auto-display images in Colab
        print("✅ Showing results for", p.name)
        for f in [orig_path, noisy_path, final_path]:
            print(" ", f)
            display(IPyImage(filename=f))

    print("\n✅ Done. Results in:", OUT_DIR)

if __name__ == "__main__":
    run_pipeline()
