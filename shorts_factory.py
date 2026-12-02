import os, random, subprocess
from pathlib import Path
import torch
from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler
from diffusers.utils import export_to_video
out=Path("shorts_output"); out.mkdir(exist_ok=True)
def run(*args): subprocess.run(args,check=True)
torch.set_num_threads(min(4,os.cpu_count() or 1))
adapter=MotionAdapter.from_pretrained("guoyww/animatediff-motion-adapter-v1-5-2",torch_dtype=torch.float32)
pipe=AnimateDiffPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5",motion_adapter=adapter,torch_dtype=torch.float32)
pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config,clip_sample=False,timestep_spacing="linspace",beta_schedule="linear",steps_offset=1)
pipe.enable_vae_slicing()
pipe.enable_attention_slicing()
prompt=os.getenv("VIDEO_PROMPT") or "An adult woman walking slowly along a tropical garden path, medium full body shot, natural arm swing, gentle breeze, cinematic live action, photorealistic"
(out/"prompt.txt").write_text(prompt)
frames=pipe(prompt=prompt,negative_prompt="cartoon, still image, deformed hands, extra limbs, distorted face",height=384,width=256,num_frames=24,num_inference_steps=15,guidance_scale=7.0,generator=torch.Generator().manual_seed(random.randrange(2**32))).frames[0]
export_to_video(frames,str(out/"raw.mp4"),fps=8)
# Interpolate actual generated motion, not a still-image zoom.
run("ffmpeg","-y","-i",str(out/"raw.mp4"),"-vf","minterpolate=fps=24:mi_mode=mci,scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280","-c:v","libx264","-pix_fmt","yuv420p",str(out/"motion.mp4"))
# Neural narration is optional; preserve the motion-only result if service is unavailable.
try:
    run("edge-tts","--voice","en-US-AriaNeural","--text","Enjoy the little moments.","--write-media",str(out/"voice.mp3"))
    run("ffmpeg","-y","-i",str(out/"motion.mp4"),"-i",str(out/"voice.mp3"),"-af","apad","-map","0:v","-map","1:a","-c:v","copy","-c:a","aac","-shortest",str(out/"short.mp4"))
except subprocess.CalledProcessError:
    import shutil
    shutil.copyfile(out/"motion.mp4",out/"short.mp4")
    (out/"voice_status.txt").write_text("Neural voice unavailable; silent motion preview.")
