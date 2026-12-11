# Anime Aesthetic Judge

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roverstargazer1-max/anime-aes-judge/blob/main/notebooks/anime_aes_judge_colab.ipynb)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Weights%20v1.0.0-ffd21e?logo=huggingface)](https://huggingface.co/rover-stargazer/anime-aes-judge)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **声明 / Disclaimer**
> 本模型**纯属个人用途与个人审美偏好**训练，输出分数仅反映作者本人的主观二次元插画筛选口味，**不代表任何作品、画师或画风的客观艺术质量评价**。
>
> This project and its weights were created **strictly for personal use and personal aesthetic preference**. Predicted scores reflect only the author's subjective anime illustration curation taste and do **not** represent an objective measure of artistic quality.

面向动漫插画的本地美学打分器。给图片打 1–10 分，按阈值筛选，再用离线画廊复核。模型只读图像，不需要提示词、文件夹标签或网络推理。

## 快速开始 / English quickstart

Python 3.10+，推理需要支持 CUDA 的 NVIDIA GPU（Ampere 及以上显卡默认使用 `bfloat16`，T4 等旧卡自动回退 `float16`）。按你的显卡和驱动安装 CUDA 版 PyTorch 和匹配的 torchvision，再安装本项目。下载完成后，打分和画廊可离线运行。

没有本地显卡或想把模型直接缓存到 Google Drive，可直接点上方 **Open in Colab** 打开 [notebooks/anime_aes_judge_colab.ipynb](notebooks/anime_aes_judge_colab.ipynb)（支持挂载 Google Drive、用 Colab 机房网络直接从 Hugging Face 拉取并同步缓存约 `9.3 GB` 模型、批量评分、在线打开交互式审核台以及反馈验分）。

```sh
python -m pip install .
anime-aes-judge download --all
anime-aes-judge score --input ./images --out ./outputs/scores.csv
anime-aes-judge gallery --scores ./outputs/scores.csv --out-dir ./outputs/review
```

Install with CUDA-enabled PyTorch, fetch the pinned models and checksummed weights, then score a folder or manifest. Open `outputs/review/index.html` in a browser to review and export feedback. Run any command with `--help` for options. From a source checkout, the scripts in `scripts/` also work after installing `requirements.txt`.

## 三种模式

```mermaid
flowchart LR
    I[输入图像] --> F[第一阶段 fast5]
    F --> R{"边界分数带 / 极端宽高比 / 密集漫画?"}
    R -->|否| A[采用 fast5 分数]
    R -->|是| P[PixAI-1008 特征]
    P --> S[第二阶段 full6 重评分]
    A --> O[分数 + 路由 + 保留判定]
    S --> O
```

| 模式 | 行为 |
| --- | --- |
| `auto`（默认） | 先跑 fast5，只有触发路由的图像进入 full6 |
| `fast` | 全部用 fast5，不加载 PixAI |
| `full` | 全部用 full6，不经过 fast5 路由 |

预设为 `loose` **6.30**、`balanced` **7.00**（默认）、`strict` **7.35**。用 `--cutoff` 自定义保留阈值，用 `--band-below` / `--band-above` 调整阈值附近的升阶范围。输入支持单图、递归目录、路径清单 TXT 或带 `path` 列的 CSV。可用 `--copy-selected` 保存通过项，配合 `--hardlink` 可在同一卷上避免重复占用空间。

## 已验证的基准

锁定测试集共 **4,123** 张，训练池与锁定测试集的视觉簇交集为 **0**。下表是 full6 的离线结果，分组是总集的子集，未列出所有子集。AUC 和 F1 以人工分数 ≥7 为正类，QWK 使用五档。

| 锁定测试 | n | AUC@7 | F1@7 | QWK5 |
| --- | ---: | ---: | ---: | ---: |
| 全部 | 4,123 | 0.9081 | 0.7667 | 0.7770 |
| 主验证/锁定测试集 | 2,474 | 0.9022 | 0.6977 | 0.7366 |
| 未见跨来源 | 623 | 0.8545 | 0.8451 | 0.6804 |
| 分布外画师 | 578 | 0.9477 | 0.7664 | 0.7910 |
| 合成/AI 负向对照 | 105 | 0.8490 | 0.4000 | 0.5487 |

同一总集上，fast5 的 AUC@7 为 `0.9042`，F1@7 为 `0.7679`，QWK5 为 `0.7628`。这里没有把单一模式的准确度当作 auto 级联的准确度。

**600 张实测**（RTX 5070 Ti Laptop 12 GB、Ryzen 9 7845HX、31.2 GB RAM，418 PNG + 182 JPEG，约 2 MB/张，`--mode auto --preset balanced --chunk-size 640`）。纯推理 **206.4 s / 2.91 img/s**，约 5.7 分钟 / 1,000 张或 57.3 分钟 / 10,000 张。端到端 **247.5 s**，其中骨干加载 26.6 s、头部加载 2.3 s、参考库加载 1.5 s。PixAI 升阶 **181/600（30.2%）**。

峰值已分配显存 **6.24 GB**，GPU 总占用 **9,970 MiB**，结束 RAM **4.75 GB**，峰值工作集 **6.99 GB**。改用 `--chunk-size 256` 的多块测试，RAM 读数为 **4.76 → 3.85 → 3.85 GB**。批量推理优先用 `--chunk-size 640`，笔记本持续负载观测到 **86–92°C** 并出现降频，实际速度会受散热与图片内容影响。低于 10 GB 显存建议用 `--low-vram`，实测峰值已分配显存 **3.22 GB**。

## 下载、离线安装与复用

```sh
anime-aes-judge download --all --models-dir ./models --weights-dir ./weights
anime-aes-judge download --all --hf-endpoint https://your-hf-mirror.example
anime-aes-judge download --weights --from-local-dir ./release-assets
anime-aes-judge download --check --models-dir ./models --weights-dir ./weights
```

`--weights` 默认从 [Hugging Face 模型库（`rover-stargazer/anime-aes-judge`）](https://huggingface.co/rover-stargazer/anime-aes-judge) 的固定修订 `1993030c493a` 下载三份权重资产（合计约 `1.17 GiB`，**仅含自训评分头与匿名参考特征库**）；首次运行 `--all` 还会从 8 个开源 MIT / Apache-2.0 仓库自动拉取约 **`8.2 GB`** 的冻结视觉底座，两者均支持 `--hf-endpoint` 镜像站。权重也可通过 `--from-local-dir` 从本地目录离线安装，所有文件均经内置 SHA-256 校验通过后才解包。只用 full 模式时可加 `--full-only`。只用 fast 时可对骨干下载和检查加 `--no-pixai`（可省约 `1.86 GB`）。NaFlex 视觉模型首次准备需要约 6.3 GB 临时磁盘空间。

已有骨干目录可以直接传给 `score --models-dir`，用相同的 `--models-dir` 和 `--weights-dir` 运行 `download --check` 可以确认所需文件是否齐全，无需联网。骨干固定修订和文件清单见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 画廊与评估

画廊默认 **大图 460×420**，支持原图高清切换、阈值预览、多维筛选、标记与批量撤销。方向键翻图、Esc 退出，A/H/L 标为认同 / 偏高 / 偏低，B 切换隐私模糊。要筛来源或子目录，可加 `--manifest`，通过 `path` 对应打分结果，补充 `source`、`subdir` 和可选的原图路径。生成物包含本地路径和缩略图，只供私下复核。

```sh
anime-aes-judge evaluate feedback --csv ./outputs/feedback.csv --cutoff 7.00
anime-aes-judge evaluate labels --scores ./outputs/scores.csv --labels ./labels.csv --json-out ./outputs/metrics.json
anime-aes-judge evaluate parity --baseline ./outputs/baseline.csv --candidate ./outputs/scores.csv
```

- `feedback` 汇总人工同意率、通过与拒绝满意度、分组和阈值扫描，可加 `--by-subdir`。
- `labels` 对齐 1–10 的人工标注，默认 `path,score`，报告 AUC、PR-AUC、F1、五档 QWK 和阈值表现。文件名唯一时可以选 `--match-by name`。
- `parity` 对比两次推理的模式、分数偏差、相关性和阈值翻转。匹配、格式或误差超出容差时返回非零。三种评估均支持 `--json-out`，默认不输出单张图像路径。

## 代码与权重

`anime_aes_judge/scorer.py` 负责批量推理和级联，`architectures.py` 与 `image_ops.py` 提供模型头部和图像预处理。`gallery.py` 生成离线页面，`evaluate.py` 做汇总验证，`downloader.py` 安装与检查固定版本资产。

代码仓库不含图片或模型大文件。分发的参考库仅含 **12,284 条训练池的匿名纯视觉向量**，没有原图、路径、图像哈希或锁定测试行。三个 MKL 检查点仅保留参考库内部索引，不携带上游表行号。

代码使用 [MIT](LICENSE) 许可证。上游模型、处理器和相关代码保留各自的许可，详见 [第三方声明](THIRD_PARTY_NOTICES.md)。
