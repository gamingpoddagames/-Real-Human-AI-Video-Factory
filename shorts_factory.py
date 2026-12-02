import os, random, subprocess, textwrap
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image, ImageDraw, ImageFont
out=Path("shorts_output"); out.mkdir(exist_ok=True)
topics=[
("A walk in the rain",["A quiet rainy morning can change your mood.","Slow down and notice the world around you.","Even ordinary moments can become beautiful memories."],["photorealistic adult walking on a rainy tropical street","photorealistic adult watching rain from a cafe window","photorealistic tropical street after rain, warm sunlight"]),
("Small steps",["Big changes begin with small steps.","Make time for one useful thing today.","Keep going, even when progress feels slow."],["photorealistic adult tying running shoes at dawn","photorealistic adult walking along a green park path","photorealistic adult smiling at sunrise"])]
title, lines, prompts=random.choice(topics)
torch.set_num_threads(4)
pipe=StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5",torch_dtype=torch.float32)
pipe.enable_attention_slicing()
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",58)
def run(*args): subprocess.run(args,check=True)
for i,(line,prompt) in enumerate(zip(lines,prompts)):
    img=pipe(prompt+", cinematic natural light, realistic photography",width=384,height=640,num_inference_steps=18).images[0]
    img.save(out/f"scene{i}.png")
    overlay=Image.new("RGBA",(1080,1920))
    d=ImageDraw.Draw(overlay)
    d.rounded_rectangle((55,1400,1025,1750),radius=35,fill=(0,0,0,180))
    d.multiline_text((540,1575),"\n".join(textwrap.wrap(line,28)),font=font,anchor="mm",align="center",fill="white",spacing=12)
    overlay.save(out/f"caption{i}.png")
    run("espeak-ng","-v","en-us","-s","145","-w",str(out/f"voice{i}.wav"),line)
    duration=max(5,float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(out/f"voice{i}.wav")]))+0.5)
    run("ffmpeg","-y","-i",str(out/f"scene{i}.png"),"-i",str(out/f"caption{i}.png"),"-i",str(out/f"voice{i}.wav"),"-filter_complex","[0:v]scale=1080:1920,zoompan=z='min(zoom+0.0008,1.15)':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=300:s=1080x1920:fps=24[v];[v][1:v]overlay=0:0","-af","apad","-t",str(duration),"-c:v","libx264","-preset","fast","-pix_fmt","yuv420p","-c:a","aac",str(out/f"clip{i}.mp4"))
(out/"concat.txt").write_text("\n".join(f"file 'clip{i}.mp4'" for i in range(len(lines))))
run("ffmpeg","-y","-f","concat","-safe","0","-i",str(out/"concat.txt"),"-c","copy",str(out/"short.mp4"))
(out/"script.txt").write_text(title+"\n"+"\n".join(lines))
