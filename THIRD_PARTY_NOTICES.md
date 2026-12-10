# Third-party notices

Anime Aesthetic Judge's MIT license does not replace the licenses of the upstream model assets or code. The downloader fetches the following public Hugging Face revisions without bundling them in this repository or in the Judge weight release.

| Upstream repository | Pinned revision | Files fetched for Judge | License |
| --- | --- | --- | --- |
| [SmilingWolf/wd-swinv2-tagger-v3](https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/tree/627aef95638667ddcaa3ac8ae625e88ea5b02f51) | `627aef95638667ddcaa3ac8ae625e88ea5b02f51` | `config.json`, `model.safetensors` | Apache-2.0 |
| [aipracticecafe/danbooru-aes-cls](https://huggingface.co/aipracticecafe/danbooru-aes-cls/tree/492bdc14c17a5bd725d9a7325ce80a05ae7055fc) | `492bdc14c17a5bd725d9a7325ce80a05ae7055fc` | `aesthetic_classifier.pth` | MIT |
| [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2) | `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` | `config.json`, `preprocessor_config.json`, `model.safetensors`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer.model`, `tokenizer_config.json` | Apache-2.0 |
| [ricecake/anime-aesthetic-nafcsd](https://huggingface.co/ricecake/anime-aesthetic-nafcsd/tree/528433d4380be39baa4c23c01fa79ca0173c2221) | `528433d4380be39baa4c23c01fa79ca0173c2221` | `scorer.py`, `csd/csd_vit_l_style_fp32.safetensors`, `heads/aesthetic.safetensors`, `heads/watermark.safetensors`, `LICENSE`, `THIRD_PARTY_NOTICES.md` | MIT |
| [Jannchie/silva-aesthetic](https://huggingface.co/Jannchie/silva-aesthetic/tree/666cf1c24479460cc86296bbf01300fa4a2b0a33) | `666cf1c24479460cc86296bbf01300fa4a2b0a33` | `model.safetensors` | MIT |
| [Veritone/siglip2-so400m-patch14-384-vision](https://huggingface.co/Veritone/siglip2-so400m-patch14-384-vision/tree/51650fe624262cdb1ba67206c20394c4bf755611) | `51650fe624262cdb1ba67206c20394c4bf755611` | `config.json`, `preprocessor_config.json`, `model.safetensors` | Apache-2.0 |
| [google/siglip2-so400m-patch16-naflex](https://huggingface.co/google/siglip2-so400m-patch16-naflex/tree/cc24074f717b612951c2dead130904ab9b65a81e) | `cc24074f717b612951c2dead130904ab9b65a81e` | `config.json`, `preprocessor_config.json`, `model.safetensors` (vision-only conversion) | Apache-2.0 |
| [pixai-labs/pixai-tagger-v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0/tree/9fe10addf9326e292da8a85a98ea74cd91b41771) | `9fe10addf9326e292da8a85a98ea74cd91b41771` | `config.json`, `preprocessor_config.json`, `model.safetensors`, `tagger_pipeline.py` | Apache-2.0 |

The Ricecake release uses [CSD](https://github.com/learn2phoenix/CSD) and includes code derived from [OpenAI CLIP](https://github.com/openai/CLIP), both MIT-licensed. See the [Ricecake third-party notices](https://huggingface.co/ricecake/anime-aesthetic-nafcsd/blob/528433d4380be39baa4c23c01fa79ca0173c2221/THIRD_PARTY_NOTICES.md) for attribution and license text. The Veritone release is a vision-only copy of [Google's 384px SigLIP 2 model](https://huggingface.co/google/siglip2-so400m-patch14-384).

During provisioning, the NaFlex converter retains the original vision tensors, extracts the vision config and copies the preprocessor config. It does not install the upstream text model. The PixAI implementation is loaded from the downloaded, pinned local Python file.
