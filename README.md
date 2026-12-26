# MiniMax-H3-Image with ComfyUI weights

These are verification outputs for [vLLM-Omni `92f3f5f89`](https://github.com/FayeSpica/vllm-omni/commit/92f3f5f8914898da802d25666e8923534aeaaf71). The device links give the exact serving flags and software versions. The time links open the original PNGs. For large files, use **Download raw file**.

| Device and recipe | Size | Generate | Edit | Measurements |
| --- | --- | ---: | ---: | --- |
| [RTX 3090](https://github.com/FayeSpica/vllm-omni/blob/92f3f5f8914898da802d25666e8923534aeaaf71/recipes/MiniMaxAI/MiniMax-H3-Image-Comfy-RTX3090.md) | 2048×2048 | [69.554 s](3090/prbench2048generate.png) | [95.93 s](3090/prbench2048edit.png) | [3090](3090/check.csv) |
| [RTX 3090](https://github.com/FayeSpica/vllm-omni/blob/92f3f5f8914898da802d25666e8923534aeaaf71/recipes/MiniMaxAI/MiniMax-H3-Image-Comfy-RTX3090.md) | 4096×4096 | [134.575 s](3090/prbench4096generate.png) | [169.747 s](3090/prbench4096edit.png) | [3090](3090/check.csv) |
| [A100-SXM4-80GB](https://github.com/FayeSpica/vllm-omni/blob/92f3f5f8914898da802d25666e8923534aeaaf71/recipes/MiniMaxAI/MiniMax-H3-Image-A100.md) | 2048×2048 | [22.375 s](A100/prbench2048generate.png) | [30.054 s](A100/prbench2048edit.png) | [A100](A100/check.csv) |
| [A100-SXM4-80GB](https://github.com/FayeSpica/vllm-omni/blob/92f3f5f8914898da802d25666e8923534aeaaf71/recipes/MiniMaxAI/MiniMax-H3-Image-A100.md) | 4096×4096 | [46.608 s](A100/prbench4096generate.png) | [61.36 s](A100/prbench4096edit.png) | [A100](A100/check.csv) |
| [Atlas 800T A3 (one die)](https://github.com/FayeSpica/vllm-omni/blob/92f3f5f8914898da802d25666e8923534aeaaf71/recipes/MiniMaxAI/MiniMax-H3-Image-NPU.md#comfyui-weights-on-one-atlas-800t-a3-die) | 2048×2048 | [128.33 s](A3/prbench2048generate.png) | [139.73 s](A3/prbench2048edit.png) | [A3](A3/check.csv) |
| [Atlas 800T A3 (one die)](https://github.com/FayeSpica/vllm-omni/blob/92f3f5f8914898da802d25666e8923534aeaaf71/recipes/MiniMaxAI/MiniMax-H3-Image-NPU.md#comfyui-weights-on-one-atlas-800t-a3-die) | 4096×4096 | [163.086 s](A3/prbench4096generate.png) | [186.928 s](A3/prbench4096edit.png) | [A3](A3/check.csv) |

## Inputs and checks

- Link the [three checkpoint files](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/bacff39403ac8e4a4cb6e34d5a130455b3da3bf2) as shown in [the preparation steps](https://github.com/FayeSpica/vllm-omni/blob/92f3f5f8914898da802d25666e8923534aeaaf71/recipes/MiniMaxAI/MiniMax-H3-Image-A100.md#prepare-the-comfyui-weights). The [SHA-256 manifest](weights.sha256) is relative to the ComfyUI models directory.
- Run one eager server on one device with BF16 compute and eight OpenMP threads. After the built-in warmup, run `python requests_h3.py` with requests and Pillow from a fresh output directory. The [client](requests_h3.py) sends four sequential requests with seed 42 and six steps. Each edit takes the unmodified generation at the same resolution as its only input.
- Generate a red ceramic teapot on a wooden table, then turn it cobalt blue. All PNGs decoded at the requested dimensions and showed the requested color change. Background speckling and changes to surface details are visible in the edits.
- Each directory contains the raw start time, HTTP status and elapsed time in `requests.log`. Wall time includes upload and receipt of the entire response. It excludes model startup and local decoding. Each cell covers one request. Device memory in `device-memory.csv` was sampled with nvidia-smi or npu-smi. The largest device-wide sample during each request appears in `check.csv` and can miss short peaks or include other activity.
- To check one W4A8 layer independently on the 3090, run `python check_projection.py` next to the staged `h3-comfy` directory with comfy-kitchen 0.2.45. [Relative L2 errors](projection.txt) compare the adapter with the eager reference using synthetic BF16 inputs. This check covers only the first attention output projection.
