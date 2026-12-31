"""Build-time check of the trellis2 image, run by the Dockerfile after the last
pip step: the build fails, not the first job, when the installed packages do
not fit together. Needs no GPU, no weights and no network.

    python check_image.py <requirements-engine.txt> <mesh-worker directory>
"""

import importlib.metadata
import sys
import tempfile

requirements, worker_dir = sys.argv[1:3]
sys.path.insert(0, worker_dir)

# 1. A later pip step must not have moved the packages pinned for security
#    fixes (MoGe installs gradio, whose older versions want an older Pillow).
with open(requirements) as fh:
    pins = dict(line.split("#")[0].strip().split("==") for line in fh if "==" in line.split("#")[0])
for name in ("pillow", "transformers"):
    installed = importlib.metadata.version(name)
    if installed != pins[name]:
        sys.exit(f"{name} {installed} is installed, but {requirements} pins {pins[name]}")

# 2. The imports of the engines, and of BiRefNet's own code (loaded from the
#    weights directory at run time). transformers refuses to import with a
#    huggingface_hub or tokenizers outside its range.
import cv2, einops, kornia.filters, timm.layers, torch, torchvision, trimesh  # noqa: E401,E402,F401
import huggingface_hub, transformers  # noqa: E401,E402
from transformers import AutoModelForImageSegmentation, DINOv3ViTConfig, DINOv3ViTModel  # noqa: E402,F401

from engines.common import adapt_dinov3  # noqa: E402

# 3. TRELLIS.2 and Pixal3D walk DINOv3 by hand (extract_features() in both).
#    Do the same with a tiny random model, stored in half precision as a
#    checkpoint may be, and compare with the model's own result.
config = DINOv3ViTConfig(hidden_size=32, num_attention_heads=2, num_hidden_layers=2, intermediate_size=64,
                         num_register_tokens=4)
with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
    DINOv3ViTModel(config).half().save_pretrained(tmp)
    model = adapt_dinov3(DINOv3ViTModel.from_pretrained(tmp).eval())
    image = torch.rand(1, 3, 64, 64).to(model.embeddings.patch_embeddings.weight.dtype)
    hidden = model.embeddings(image, bool_masked_pos=None)
    rope = model.rope_embeddings(image)
    for block in model.layer:
        hidden = block(hidden, position_embeddings=rope)
    if hidden.dtype != torch.float32 or not torch.allclose(model.norm(hidden), model(image).last_hidden_state):
        sys.exit("DINOv3: the upstream way to run the model no longer gives the model's own result")

print("image ok: python", sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__,
      "huggingface_hub", huggingface_hub.__version__, "pillow", pins["pillow"], "trimesh", trimesh.__version__)
