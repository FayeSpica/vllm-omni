from importlib.metadata import version

import torch
from comfy_kitchen.backends.eager.w4a8_int8 import w4a8_int8_linear
from safetensors import safe_open

from vllm_omni.diffusion.models.minimax_h3.comfy_image import bind

name = "blocks.0.attn.out_proj"
with safe_open("h3-comfy/transformer/model.safetensors", framework="pt", device="cpu") as reader:
    rows, packed = reader.get_tensor(name + ".weight").shape
    layer = torch.nn.Linear(2 * packed, rows, device="meta", bias=False)
    bind(layer, reader, [name], dit=True)

print("reference", version("comfy-kitchen"), name, rows, 2 * packed)
weight, channel, relative, book = [t.to("cuda") for t in layer.quant_method.shards[0]]
torch.manual_seed(42)
for count in (64, 256):
    x = torch.randn((count, 2 * packed), device="cuda", dtype=torch.bfloat16)
    expected = w4a8_int8_linear(x, weight, relative, channel, book).float()
    actual = layer.quant_method.apply(layer, x).float()
    assert torch.isfinite(actual).all() and actual.shape == expected.shape
    error = (actual - expected).norm() / expected.norm()
    print("rows", count, "relative_l2", error.item())
    assert error < 0.01
