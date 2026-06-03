# 犬识 CanineVision-PyTorch：基于迁移学习的狗品种识别项目

[English README](README_EN.md)

`犬识 CanineVision-PyTorch` 是一个围绕狗品种识别任务整理的 PyTorch 迁移学习项目。中文名“犬识”取“识别犬类品种”之意；英文名里的 `Canine` 指犬类，`Vision` 指计算机视觉。项目目标是把一个真实 Kaggle 图像分类任务做成可复现、可展示、可继续扩展的作品集工程。

这是一个面向 Kaggle [Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification)
任务整理出来的 PyTorch 计算机视觉项目。它把原来偏 notebook 风格的实验代码，整理成了一个可以复现、可以训练、可以预测、可以生成提交文件、也可以做可视化分析的小型工程。

项目主线是：使用 ImageNet 预训练的 ResNet50，对 120 类狗品种进行细粒度图像分类。项目包含 CSV 标签读取、自定义 `Dataset`、分层训练/验证集划分、数据增强、迁移学习训练、TensorBoard 记录、Kaggle submission 导出、forward hook 特征提取，以及 Grad-CAM 风格的模型解释。

## 项目效果

下面结果来自一次 5 epoch 的 ResNet50 迁移学习 baseline。训练时冻结 ImageNet 预训练 backbone，只训练最后的全连接分类层。

![ResNet50 training curves](docs/assets/real_training_curves.png)

当前 baseline 的最佳验证集结果：

| 指标 | 数值 |
| --- | ---: |
| 验证集 top-1 accuracy | 0.8231 |
| 验证集 top-5 accuracy | 0.9677 |
| 验证集 loss | 0.6927 |

完整实验表格见 [docs/results.md](docs/results.md)。

下面是一张测试图片的 Grad-CAM 风格解释图。模型预测为 `japanese_spaniel`，概率为 `0.9690`：

![Grad-CAM demo](docs/assets/000621fb3cbb32d8935728e48679680e_gradcam.png)

## 项目亮点

- 120 类狗品种细粒度分类，不是简单二分类 demo。
- 使用 `labels.csv + train/*.jpg` 的真实竞赛数据组织方式。
- 自定义 PyTorch `Dataset`，支持 CSV 标签映射和图片路径读取。
- 使用分层抽样划分训练集和验证集，尽量保持类别分布稳定。
- 使用 ImageNet 预训练 ResNet50，默认冻结 backbone，只训练分类头。
- 支持可选解冻 `layer4` 做进一步 fine-tuning。
- 使用 TensorBoard 记录训练/验证 loss、top-1 accuracy、top-5 accuracy。
- 支持单张图片预测、文件夹批量预测。
- 支持生成 Kaggle 格式 `submission.csv`。
- 支持用 forward hook 导出 ResNet 中间层特征。
- 支持 Grad-CAM 风格可解释性图。
- 自动选择 CUDA、Apple MPS 或 CPU。
- 包含 pytest 单元测试和 GitHub Actions CI。

## 目录结构

```text
caninevision-pytorch/
├── configs/
│   └── resnet50.yaml
├── docs/
│   ├── data.md
│   ├── forward_hooks.md
│   ├── model_explainability.md
│   ├── results.md
│   └── tensorboard_logdir.md
├── scripts/
│   ├── inspect_data.sh
│   ├── train.sh
│   ├── tensorboard.sh
│   ├── make_submission.sh
│   ├── extract_features.sh
│   ├── explain.sh
│   └── plot_metrics.sh
├── src/
│   └── dogbreed/
│       ├── dataset.py
│       ├── transforms.py
│       ├── model.py
│       ├── engine.py
│       ├── train.py
│       ├── predict.py
│       ├── make_submission.py
│       ├── extract_features.py
│       ├── inspect_data.py
│       ├── explain.py
│       ├── plot_metrics.py
│       └── utils.py
├── tests/
├── README.md
├── README_EN.md
├── requirements.txt
├── Makefile
└── pyproject.toml
```

## 数据准备

请先从 Kaggle 下载 Dog Breed Identification 数据集。项目期望的数据目录结构如下：

```text
data/
├── labels.csv
├── sample_submission.csv
├── train/
│   ├── 000bec180eb18c7604dcecc8fe0dba07.jpg
│   └── ...
└── test/
    ├── 000621fb3cbb32d8935728e48679680e.jpg
    └── ...
```

本地当前工作区里，示例脚本默认指向：

```text
../mycode/4.1
```

这个目录下已经有：

```text
labels.csv
sample_submission.csv
train/
test/
```

原始图片、模型权重、TensorBoard 日志和生成的 submission 不建议提交到 GitHub，已经在 `.gitignore` 里忽略。

## 安装

进入项目目录：

```bash
cd caninevision-pytorch
```

安装依赖：

```bash
python -m pip install -r requirements.txt
```

如果希望以可编辑包的方式安装：

```bash
python -m pip install -e .
```

如果不安装包，也可以通过 `PYTHONPATH=src` 运行：

```bash
PYTHONPATH=src python -m dogbreed.train --help
```

## 数据体检

训练前建议先检查 `labels.csv`、`train/` 和 `test/` 是否对齐：

```bash
PYTHONPATH=src python -m dogbreed.inspect_data \
  --data-dir ../mycode/4.1 \
  --output-json outputs/data_report.json
```

或者使用 Makefile：

```bash
make check-data
```

数据体检会检查：

- 类别数量
- 训练/测试图片数量
- `labels.csv` 中有标签但图片缺失的样本
- 训练图片中没有对应标签的样本
- 每个类别的样本数量分布
- 抽样图片的尺寸和颜色模式

当前本地数据检查结果：

```text
classes=120
labels=10222
train_images=10222
test_images=10357
missing_train_images=0
orphan_train_images=0
```

## 训练

基础训练命令：

```bash
PYTHONPATH=src python -m dogbreed.train \
  --data-dir ../mycode/4.1 \
  --output-dir outputs/resnet50 \
  --batch-size 32 \
  --epochs 10 \
  --lr 0.001
```

也可以直接运行脚本：

```bash
bash scripts/train.sh
```

训练输出目录：

```text
outputs/resnet50/
├── checkpoints/
│   ├── best.pt
│   └── last.pt
├── tensorboard/
├── label_mapping.json
└── metrics.json
```

默认训练策略是冻结 ResNet50 的 backbone，只训练最后的分类头。如果想进一步微调最后一个残差阶段，可以加：

```bash
PYTHONPATH=src python -m dogbreed.train \
  --data-dir ../mycode/4.1 \
  --output-dir outputs/resnet50-layer4 \
  --unfreeze-layer4
```

如果只是想快速检查训练链路是否能跑通，可以用一个很小的 smoke run：

```bash
PYTHONPATH=src python -m dogbreed.train \
  --data-dir ../mycode/4.1 \
  --output-dir outputs/readme-demo \
  --batch-size 4 \
  --epochs 1 \
  --image-size 64 \
  --num-workers 0 \
  --no-pretrained \
  --max-train-samples 16 \
  --max-valid-samples 8
```

这个 smoke run 不是为了模型效果，只是为了快速验证数据读取、模型构建、训练循环、checkpoint 保存等流程是否正常。

## TensorBoard

训练时会写入 TensorBoard 日志。启动方式：

```bash
tensorboard --logdir outputs/resnet50/tensorboard --port 6006
```

然后打开：

```text
http://localhost:6006
```

如果页面里看不到曲线，通常是 `SummaryWriter(log_dir=...)` 和 `tensorboard --logdir ...` 指向的目录不一致。这个坑单独写在了 [docs/tensorboard_logdir.md](docs/tensorboard_logdir.md)。

## 预测

单张图片预测：

```bash
PYTHONPATH=src python -m dogbreed.predict \
  --checkpoint outputs/resnet50/checkpoints/best.pt \
  --image ../mycode/4.1/test/000621fb3cbb32d8935728e48679680e.jpg
```

对整个测试集目录批量预测：

```bash
PYTHONPATH=src python -m dogbreed.predict \
  --checkpoint outputs/resnet50/checkpoints/best.pt \
  --image-dir ../mycode/4.1/test \
  --output-csv outputs/predictions.csv
```

## 生成 Kaggle Submission

```bash
PYTHONPATH=src python -m dogbreed.make_submission \
  --data-dir ../mycode/4.1 \
  --checkpoint outputs/resnet50/checkpoints/best.pt \
  --output-csv outputs/submission.csv
```

生成的 CSV 包含一列 `id`，以及每个狗品种对应的一列概率。

## 使用 Forward Hook 导出特征

项目可以把 ResNet50 当成特征提取器。`extract_features.py` 会在 `model.avgpool` 上注册 forward hook，模型前向传播时自动收集中间层特征。

```bash
PYTHONPATH=src python -m dogbreed.extract_features \
  --data-dir ../mycode/4.1 \
  --checkpoint outputs/resnet50/checkpoints/best.pt \
  --split valid \
  --layer avgpool_output \
  --output-dir outputs/features
```

输出：

```text
outputs/features/
├── valid_avgpool_output_features.npy
├── valid_labels.npy
└── valid_ids.txt
```

更多解释见 [docs/forward_hooks.md](docs/forward_hooks.md)。

## 生成 Grad-CAM 风格解释图

训练完成后，可以为单张图片生成 Grad-CAM 风格热力图：

```bash
PYTHONPATH=src python -m dogbreed.explain \
  --checkpoint outputs/resnet50/checkpoints/best.pt \
  --image ../mycode/4.1/test/000621fb3cbb32d8935728e48679680e.jpg \
  --output-dir outputs/explanations
```

输出：

```text
outputs/explanations/
├── *_heatmap.png
└── *_gradcam.png
```

说明见 [docs/model_explainability.md](docs/model_explainability.md)。

## 绘制训练曲线

可以把 `metrics.json` 绘制成 README 或报告中使用的图片：

```bash
PYTHONPATH=src python -m dogbreed.plot_metrics \
  --metrics-json outputs/resnet50/metrics.json \
  --output-png docs/assets/training_curves.png
```

## 测试与 CI

运行单元测试：

```bash
PYTHONPATH=src pytest -q
```

或者：

```bash
make test
```

项目包含 GitHub Actions 配置：

```text
.github/workflows/ci.yml
```

推送到 GitHub 后可以自动运行测试。

## Makefile 快捷命令

```bash
make help
make check-data
make train
make tensorboard
make submission
make features
make plot-metrics
make test
```

## GitHub 提交建议

不要提交 Kaggle 原始图片、模型权重、TensorBoard 日志和生成的 submission。这些文件已经被 `.gitignore` 忽略。

建议提交：

- `src/`
- `scripts/`
- `docs/`
- `configs/`
- `tests/`
- `README.md`
- `README_EN.md`
- `requirements.txt`
- `pyproject.toml`
- `Makefile`
- `LICENSE`

本地生成但不建议提交：

- `outputs/`
- `train/`
- `test/`
- `*.pt`
- `*.npy`
- `events.out.tfevents.*`

## 后续计划

- 提交 Kaggle，记录 public leaderboard 分数。
- 增加 `layer4` fine-tuning 的对比实验。
- 增加学习率调度器，例如 cosine scheduler。
- 增加 per-class accuracy 和混淆矩阵。
- 增加 test-time augmentation。
- 尝试 EfficientNet、ConvNeXt 等更强 backbone。

## License

MIT License. See [LICENSE](LICENSE).
