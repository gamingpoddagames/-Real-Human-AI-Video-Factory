import json, pathlib, os
p=pathlib.Path("kaggle_job")
p.mkdir(exist_ok=True)
source=pathlib.Path("generate.py").read_text()
notebook={"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},"cells":[{"id":"install","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":["!nvidia-smi\n","%pip install -q 'diffusers>=0.33.1,<0.37' 'transformers>=4.49,<5' accelerate sentencepiece ftfy imageio[ffmpeg]\n","import torch, os\n","print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), os.environ.get('CUDA_VISIBLE_DEVICES'))\n"]},{"id":"generate","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":source.splitlines(True)}]}
(p/"video.ipynb").write_text(json.dumps(notebook))
(p/"kernel-metadata.json").write_text(json.dumps({"id":"gamingpodda/real-human-ai-video-factory","title":"Real Human AI Video Factory","code_file":"video.ipynb","language":"python","kernel_type":"notebook","is_private":True,"enable_gpu":True,"enable_internet":True,"dataset_sources":[],"competition_sources":[],"kernel_sources":[]}))
