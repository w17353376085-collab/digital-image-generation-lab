# 数字图像课程实验：VAE 重建与文生图对照

本仓库包含三项课程实验的实际运行代码：

| 实验 | 入口 | 控制与记录 |
| --- | --- | --- |
| 基础实验一：VAE 重建 | `vae_reconstruct.py` | 输入图像编码、潜变量采样、解码、MSE/PSNR、张量形状 |
| 基础实验二：文生图提示词对照 | `experiment2/run_experiment.py` | 同一份初始噪声，完整提示词与空字符串对照 |
| 提高实验：更换随机种子 | `experiment4_seed/run_seed_experiment.py` | 仅将种子 42 改为 123，核验固定条件与基线复现 |

## 目录

```text
.
├── vae_reconstruct.py
├── requirements.txt
├── requirements-lock.txt
├── .vscode/
├── experiment2/
│   ├── config.json
│   ├── download_model.py
│   ├── model_source_manifest.json
│   └── run_experiment.py
└── experiment4_seed/
    ├── config.json
    └── run_seed_experiment.py
```

## 环境准备

原实验使用 Python 3.10.19、Apple Silicon/MPS。VAE 使用 float32，文生图在 MPS/CUDA 上使用 float16，在 CPU 上使用 float32。原运行环境的完整依赖记录见 `requirements-lock.txt`。

在本目录创建虚拟环境并安装依赖：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

若在其他平台重新搭建环境，可参考 `requirements.txt`；环境变化后得到的结果不保证与报告逐像素一致。Windows 终端激活命令为 `.venv\Scripts\activate`，VS Code 中选择相应 Python 解释器。

## 实验一：VAE 编码与解码

准备自己的图片，保存为项目根目录的 `input.png`，或使用 `--image` 指定路径：

```bash
python vae_reconstruct.py --image input.png --mode sample --seed 42
```

首次运行默认从 Hugging Face 加载 `stabilityai/sd-vae-ft-mse`，需要联网；已有 `models/sd-vae-ft-mse/config.json` 时优先使用该本地目录。也可用 `--model` 指定模型 ID 或本地目录。

图像经过 EXIF 方向校正、RGB 转换、等比例缩放和中心裁剪，得到 512×512 输入。输入张量为 `[1,3,512,512]`，潜变量为 `[1,4,64,64]`。重建保存到 `results/`，包含 `comparison.png`、`latent_channels.png`、`report.txt` 和 `latents.pt` 等。

可选均值模式对照：

```bash
python vae_reconstruct.py --image input.png --mode mean --output results_mean
```

输入与潜变量的元素数量比为 48，这不是图片文件大小压缩比。MSE/PSNR 比较的是预处理后的实际模型输入与保存的 8 位重建图。

## 下载实验二与提高实验所需模型

```bash
python experiment2/download_model.py
```

下载脚本按配置中的模型提交版本拉取 SD v1.5 fp16 权重，保存到 `models/stable-diffusion-v1-5/`。所用模型提交为 `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`。下载完成后，两个生成脚本通过 `local_files_only=True` 加载本地文件。

模型仓库与许可说明：

- [VAE 模型](https://huggingface.co/stabilityai/sd-vae-ft-mse)
- [SD v1.5 模型镜像及模型卡](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)

## 实验二：有提示词与空提示词对照

```bash
python experiment2/run_experiment.py
```

完整提示词：

```text
A watercolor painting of a red apple on a wooden table beside a window.
```

另一组为真正的空字符串 `""`；两组负向提示词均为空。两组固定为 512×512、DDIM 30 步、CFG=7.5、eta=0、种子 42。代码在 CPU 上只生成一份高斯噪声，再复制给两组，并用 `torch.equal` 与 SHA-256 留存一致性记录。每组调用前重置采样器与生成器。

结果写入 `experiment2/results/`，包括两张生成图、对照图、共享噪声、采样器配置、运行日志与 `settings.json`。

## 提高实验：仅更换随机种子

必须先完整执行实验二，保留它生成的 `experiment2/results/`，然后运行：

```bash
python experiment4_seed/run_seed_experiment.py
```

提高实验读取实验二实际生成的配置、共享噪声和基准图，检查 11 项固定条件及设备、精度、软件版本。随后对种子 42 与 123 分别生成图像，校验两份噪声不同、42 的噪声与基线相同，并逐像素比较重新生成的 42 图像与实验二基准图。

结果写入 `experiment4_seed/results/`。首次在其他机器运行时，应先在该机器上执行实验二；不要将另一台机器的旧基线混入本次对照。基线像素比较会记录实际结果，同种子不保证跨设备、精度或版本逐像素复现。

## VS Code

打开 `VAE实验.code-workspace`，选择 `.venv` 中的 Python。运行和调试中可选择三个实验。默认示例解释器路径用于 macOS/Linux；Windows 用户在配置中调整为本地虚拟环境解释器。

## 核心实现参考

- [Diffusers AutoencoderKL](https://huggingface.co/docs/diffusers/api/models/autoencoderkl)
- [StableDiffusionPipeline](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/text2img)
- [DDIMScheduler](https://huggingface.co/docs/diffusers/api/schedulers/ddim)
- [Diffusers 可复现性](https://huggingface.co/docs/diffusers/using-diffusers/reusing_seeds)
- [PyTorch 可复现性](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- [Diffusers 源代码](https://github.com/huggingface/diffusers)

模型权重、虚拟环境、缓存、个人输入图片、实验报告与本地运行截图由使用者另行准备；代码运行后会自动生成结果文件。
