r"""Setup check: load MobileCLIP-S0 and run one image + three captions through it.

This is not an experiment. It only proves that the environment, the GPU and the
downloaded weights work together, and records the versions we used.

Run from the repo root:
    .venv\Scripts\python.exe scripts\check_setup.py
"""

import platform
import sys

import mobileclip
import open_clip
import timm
import torch
import torchvision

CHECKPOINT = "checkpoints/mobileclip_s0.pt"

print("python      ", sys.version.split()[0])
print("os          ", platform.platform())
print("torch       ", torch.__version__, "| built for CUDA", torch.version.cuda)
print("torchvision ", torchvision.__version__)
print("open_clip   ", open_clip.__version__)
print("timm        ", timm.__version__)
print("CUDA ok     ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         ", torch.cuda.get_device_name(0))

# Load the model exactly as Apple's README shows.
model, _, preprocess = mobileclip.create_model_and_transforms("mobileclip_s0", pretrained=CHECKPOINT)
tokenizer = mobileclip.get_tokenizer("mobileclip_s0")
model.eval()  # MobileCLIP has BatchNorm layers, so eval mode matters

def count(m):
    return sum(p.numel() for p in m.parameters()) / 1e6

print(f"parameters   total {count(model):.1f} M | image encoder {count(model.image_encoder):.1f} M "
      f"| text encoder {count(model.text_encoder):.1f} M")
print("preprocess  ", preprocess)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# A plain grey image is enough to check shapes; it is not a test of accuracy.
from PIL import Image
image = preprocess(Image.new("RGB", (256, 256), (128, 128, 128))).unsqueeze(0).to(device)
text = tokenizer(["a grey square", "a dog", "a cat"]).to(device)

with torch.no_grad():
    img = model.encode_image(image)
    txt = model.encode_text(text)
    img = img / img.norm(dim=-1, keepdim=True)
    txt = txt / txt.norm(dim=-1, keepdim=True)
    probs = (100.0 * img @ txt.T).softmax(dim=-1)

print("image embedding shape", tuple(img.shape), "| text embedding shape", tuple(txt.shape))
print("probabilities for [grey square, dog, cat]:", [round(p, 3) for p in probs[0].tolist()])
print("SETUP OK")
