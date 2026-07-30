# Model provenance and license scope

S2 Speech Playground is code-only: it does not redistribute model weights or
upstream Fish Speech source. On explicit user request, the installer downloads
the selected checkpoint from the Hugging Face repositories below and clones the
corresponding runtime source locally.

> **Due diligence required:** Several entries below are community-maintained
> conversions, quantizations, or runtime patches. Their presence is a reference,
> not an endorsement or security guarantee. Review the upstream model card,
> source repository, pinned revision, files, license, and suitability for your
> environment before installing or running any option.

## Upstream model sources

| Platform / option | Hugging Face model (pinned revision) | Runtime source (pinned revision) | Purpose |
| --- | --- | --- | --- |
| Apple `full`, CUDA `full` | [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro) `1de9996` | [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech) `e5e2926` | Official S2 Pro BF16 base model |
| CUDA `cuda-8bit` | [drbaph/s2-pro-fp8](https://huggingface.co/drbaph/s2-pro-fp8) `f463923` | [Saganaki22/ComfyUI-FishAudioS2](https://github.com/Saganaki22/ComfyUI-FishAudioS2) `521f33f` | Community FP8 conversion for NVIDIA CUDA |
| CUDA `cuda-4bit` | [groxaxo/s2-pro-BnB-4Bits](https://huggingface.co/groxaxo/s2-pro-BnB-4Bits) `0798bee` | [groxaxo/fish-speech-int4-patch](https://github.com/groxaxo/fish-speech-int4-patch) `fc4e1e2` | Community NF4/bitsandbytes comparison model |
| Apple `mlx-8bit` | [appautomaton/fishaudio-s2-pro-8bit-mlx](https://huggingface.co/appautomaton/fishaudio-s2-pro-8bit-mlx) `29ab463` | [mlx-speech](https://github.com/Blaizzy/mlx-speech) (PyPI dependency) | MLX 8-bit conversion with matching codec |
| Apple `mlx-4bit` | [majentik/fishaudio-s2-pro-MLX-4bit](https://huggingface.co/majentik/fishaudio-s2-pro-MLX-4bit) `dda28aa` | [mlx-speech](https://github.com/Blaizzy/mlx-speech) (PyPI dependency) | MLX 4-bit text-model comparison using the verified S2 codec |

## License and attribution

- The repository's [MIT license](LICENSE) applies only to original Playground
  code and documentation.
- Fish Audio S2 Pro, its source, weights, and derivative/quantized releases are
  covered by the [Fish Audio Research License](https://huggingface.co/fishaudio/s2-pro/blob/main/LICENSE.md).
  Research and non-commercial use are permitted under that license; commercial
  use requires a separate license from Fish Audio.
- Follow every selected model card and runtime repository's current license and
  notices. The installer does not change those obligations.
- The project is deliberately named `s2-speech-playground`, avoids Fish Audio
  logo use, and states its unofficial status to avoid implying endorsement.

For background and citation, see the [Fish Audio S2 technical report](https://arxiv.org/abs/2603.08823).
