import os, random, pathlib, subprocess
import torch
from diffusers import WanPipeline, AutoencoderKLWan
from diffusers.utils import export_to_video

if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required; no paid fallback.")
model = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
scenes = [
    "An adult Sri Lankan woman walks slowly along a tropical village road, gently swinging her arms, natural hair movement",
    "An adult Sri Lankan man pours tea into a cup at a kitchen table, natural hand movement",
    "An adult Sri Lankan couple walks under an umbrella in light rain, natural coordinated steps",
]
prompt = os.getenv("VIDEO_PROMPT") or random.choice(scenes)
prompt += ", photorealistic live action, natural anatomy, realistic lighting, continuous motion, documentary camera"
seed = random.SystemRandom().randrange(2**32)
vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
pipe.enable_model_cpu_offload()
frames = pipe(prompt=prompt, negative_prompt="static image, slideshow, distorted hands, extra limbs, cartoon, flicker", height=640, width=368, num_frames=49, num_inference_steps=30, guidance_scale=5.0, generator=torch.Generator(device="cuda").manual_seed(seed)).frames[0]
out = pathlib.Path("/kaggle/working/output" if pathlib.Path("/kaggle/working").exists() else "output")
out.mkdir(exist_ok=True)
export_to_video(frames, str(out/"raw.mp4"), fps=16)
subprocess.run(["ffmpeg","-y","-i",str(out/"raw.mp4"),"-vf","scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920","-c:v","libx264","-pix_fmt","yuv420p",str(out/"preview.mp4")],check=True)
(out/"prompt.txt").write_text(f"{prompt}\nSeed: {seed}\n",encoding="utf-8")
