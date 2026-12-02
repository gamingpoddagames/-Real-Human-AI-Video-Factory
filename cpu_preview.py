import os, pathlib, random, torch, subprocess
from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler
from diffusers.utils import export_to_video
torch.set_num_threads(min(4, os.cpu_count() or 1))
adapter=MotionAdapter.from_pretrained("guoyww/animatediff-motion-adapter-v1-5-2",torch_dtype=torch.float32)
model="stable-diffusion-v1-5/stable-diffusion-v1-5"
pipe=AnimateDiffPipeline.from_pretrained(model,motion_adapter=adapter,torch_dtype=torch.float32)
pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config,clip_sample=False,timestep_spacing="linspace",beta_schedule="linear",steps_offset=1)
pipe.enable_vae_slicing()
pipe.enable_attention_slicing()
prompt=os.getenv("VIDEO_PROMPT") or random.choice(["An adult Sri Lankan woman walking in a tropical garden","An adult man turning his head while sitting beside a window","An adult couple walking on a beach"])
prompt += ", photorealistic live action, natural movement, realistic anatomy, daylight"
frames=pipe(prompt=prompt,negative_prompt="cartoon, distorted face, extra limbs, static image",height=384,width=256,num_frames=16,num_inference_steps=15,guidance_scale=7.0,generator=torch.Generator().manual_seed(random.randrange(2**32))).frames[0]
out=pathlib.Path("output")
out.mkdir(exist_ok=True)
export_to_video(frames,str(out/"raw.mp4"),fps=8)
subprocess.run(["ffmpeg","-y","-i",str(out/"raw.mp4"),"-vf","scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920","-c:v","libx264","-pix_fmt","yuv420p",str(out/"preview.mp4")],check=True)
(out/"prompt.txt").write_text(prompt)
