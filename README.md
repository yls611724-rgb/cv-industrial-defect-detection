# Industrial Surface Defect Detection

**基于 YOLO26n 的工业表面缺陷检测项目**

本项目使用 NEU-DET 钢材表面缺陷数据集，基于 Ultralytics YOLO26n 完成数据处理、模型训练、实验对比、错误分析、独立测试集评估，以及单张图片和批量图片推理。

项目重点是构建相对完整的工业视觉目标检测实验流程，而不仅仅是完成一次模型训练。

## 1. 项目介绍

工业表面缺陷检测是工业视觉质量检测中的重要应用。针对钢材表面不同类型缺陷的识别与定位问题，本项目使用 YOLO26n 构建六类别目标检测模型。

### 检测类别

| 类别 | 缺陷名称 |
|---|---|
| crazing | 龟裂 |
| inclusion | 夹杂 |
| patches | 斑块 |
| pitted_surface | 麻面 |
| rolled-in_scale | 氧化铁皮压入 |
| scratches | 划痕 |

## 2. 数据集与数据处理

使用 NEU-DET 数据集，包含1800张钢材表面图像，原始图像尺寸为200×200。

### 数据处理流程

1. 解析 Pascal VOC XML 标注。
2. 检查图片与 XML 标注文件的匹配关系。
3. 将 VOC 边界框转换为 YOLO 归一化坐标。
4. 检查类别、坐标范围和异常标注。
5. 按类别进行分层数据划分。
6. 检查训练集、验证集和测试集之间是否存在图片重复。

### 数据划分

| 数据集 | 图片数量 |
|---|---:|
| Train | 1258 |
| Val | 271 |
| Test | 271 |
| Total | 1800 |

### 数据质量审计

原始标注共包含4189个目标框。

后续全量审计发现3个完全重复的标注框，涉及3张图片。已在 VOC 转 YOLO 脚本中增加重复标注过滤逻辑，重新转换后得到4186个唯一目标框，并生成重复标注审计报告：

`outputs/data_quality/duplicate_annotation_report.csv`

**数据版本说明：**

重新转换后的 `images/all` 和 `labels/all` 已应用重复标注过滤逻辑，而此前划分得到的 Train、Val、Test 目录仍保留历史划分时的标签版本。

例如，`crazing_120` 在清洗后的 all 标签中有4条唯一标注，而历史 test 标签中仍有5条标注，其中包含1条重复标注。独立测试集评估时，Ultralytics 自动移除了该重复标签。

因此，已有模型实验仍对应此前的训练、验证和测试数据版本，没有基于此次清洗后的 all 数据重新训练或评估。不能将4186个目标框直接描述为此前模型实际使用的标注数量。

详细记录见 `experiments/data_quality_audit.md`。

## 3. 模型与实验设计

使用 Ultralytics YOLO26n 作为基础检测模型。

### 实验环境

| 参数 | 设置 |
|---|---|
| 模型 | YOLO26n |
| Framework | Ultralytics 8.4.251 |
| PyTorch | 2.16.0 |
| Python | 3.14.7 |
| 训练设备 | Apple M3 MPS |
| 输入尺寸 | 320 / 640 |
| Epochs | 50 |
| Batch Size | 8 |
| 随机种子 | 42 |
| Optimizer | Ultralytics 默认配置 |

### 实验一：Baseline

采用默认 Mosaic 数据增强策略，输入尺寸为320。

### 实验二：No Mosaic

关闭 Mosaic 数据增强，输入尺寸为320，其他主要训练配置保持一致。

Baseline 配置为 `mosaic=1.0, close_mosaic=10`，训练前40个 Epoch 使用 Mosaic，最后10个 Epoch 关闭 Mosaic。

No Mosaic 配置为 `mosaic=0.0`，从训练开始就不使用 Mosaic。

本实验主要研究训练前期是否使用 Mosaic 对检测性能的影响。

### 实验三：No Mosaic + 640

在 No Mosaic 配置基础上，将输入尺寸从320提高到640，研究输入分辨率对检测性能的影响。

## 4. 实验结果

### 验证集结果

| 实验 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Baseline 320 | 0.681 | 0.697 | 0.749 | 0.445 |
| No Mosaic 320 | 0.691 | 0.727 | 0.754 | 0.454 |
| No Mosaic 640 | 0.735 | 0.759 | 0.788 | 0.454 |

No Mosaic 640 在验证集整体 Precision、Recall 和 mAP50 上取得了当前实验中的较好结果。

但 mAP50-95 与 No Mosaic 320 持平，说明提高输入分辨率并没有使所有定位指标同步改善。

不同类别的表现也存在差异，目前实验均为单次训练，不能据此认为某种配置在所有场景下都具有普遍优势。

### 独立测试集结果

使用 No Mosaic 640 最佳权重，在独立 Test 集上进行评估。

| 指标 | Test |
|---|---:|
| Precision | 0.7211 |
| Recall | 0.7059 |
| mAP50 | 0.7541 |
| mAP50-95 | 0.4276 |

测试集包含271张图片，评估过程中自动移除了重复标注。

### 各类别测试结果

| 类别 | Precision | Recall | AP50 | AP50-95 |
|---|---:|---:|---:|---:|
| crazing | 0.445 | 0.262 | 0.355 | 0.134 |
| inclusion | 0.749 | 0.762 | 0.797 | 0.421 |
| patches | 0.813 | 0.901 | 0.907 | 0.575 |
| pitted_surface | 0.854 | 0.697 | 0.824 | 0.489 |
| rolled-in_scale | 0.698 | 0.670 | 0.703 | 0.343 |
| scratches | 0.767 | 0.944 | 0.939 | 0.603 |

当前将 No Mosaic 640 作为最终模型候选。

## 5. 错误分析

针对验证集预测结果进行逐类别分析，采用 IoU≥0.5 的一对一匹配规则统计 TP、FP、FN。

主要发现：

- crazing 是当前模型表现较弱的类别。
- crazing 在独立测试集上的 Recall 为0.262，AP50 为0.355。
- 不同类别的检测效果存在明显差异。
- 对 crazing 漏检样本进行分析，发现部分样本存在预测框重叠但定位质量不足的情况，也有部分样本没有有效预测框。
- 单张样本诊断发现，模型可能产生定位较准确但置信度低于推理阈值的预测结果。

错误分析结果保存在：

- `outputs/error_analysis/`
- `outputs/error_analysis_no_mosaic/`
- `outputs/error_analysis_640/`

通过错误分析，不仅关注整体 mAP，还进一步分析具体类别的漏检、误检和定位质量。

注意：上述自定义固定阈值 TP/FP/FN 统计与 Ultralytics 官方 AP/mAP 计算口径不同，不应直接混用。

## 6. 推理系统

项目提供单张图片和文件夹批量推理功能。

推理脚本：`src/predict.py`

默认模型权重路径：

`runs/industrial_defect/yolo26n_no_mosaic_640/weights/best.pt`

### 推理配置

| 参数 | 设置 |
|---|---:|
| imgsz | 640 |
| conf | 0.25 |
| iou | 0.7 |
| device | MPS |

### 单张图片推理

```bash
python src/predict.py --source datasets/NEU-DET/某张图片.jpg
```

将 `某张图片.jpg` 替换为实际存在的图片路径。

### 文件夹批量推理

```bash
python src/predict.py --source datasets/NEU-YOLO/images/test
```

脚本会递归读取指定文件夹中的图片。

### 推理输出

结果保存在：

`outputs/predictions/inference/`

输出包括：

- 检测结果可视化图片。
- `predictions.csv`：逐个预测框的类别、置信度和坐标。
- `image_summary.csv`：逐张图片的检测数量和检测状态。

本项目已完成271张测试图片的批量推理，生成641条预测框记录和271条图片级统计记录，其中9张图片未检测到目标。

预测框数量不能直接代表检测准确率，模型评估仍以独立测试集指标及正确的预测框匹配结果为准。

## 7. 项目结构

```text
cv-industrial-defect-detection/
├── datasets/                    # 本地数据集，不上传
├── src/
│   ├── audit_duplicate_annotations.py
│   ├── analyze_errors.py
│   ├── check_dataset.py
│   ├── check_yolo_config.py
│   ├── convert_voc_to_yolo.py
│   ├── evaluate_test.py
│   ├── inspect_model.py
│   ├── predict.py
│   ├── split_dataset.py
│   ├── train.py
│   ├── verify_split.py
│   ├── verify_yolo_labels.py
│   └── visualize_annotations.py
├── experiments/
│   ├── data_quality_audit.md
│   └── experiment_comparison.md
├── outputs/
│   ├── data_quality/
│   ├── error_analysis/
│   ├── error_analysis_640/
│   ├── error_analysis_no_mosaic/
│   ├── annotation_preview.jpg
│   └── yolo_verify.jpg
├── runs/                        # 本地训练结果，不上传
├── .gitignore
├── requirements.txt
└── README.md
```

## 8. 环境依赖与运行

实验环境：

- Python 3.14.7
- PyTorch 2.16.0
- Ultralytics 8.4.251
- Apple M3 MPS

安装依赖：

```bash
pip install -r requirements.txt
```

注意：项目依赖文件记录的是当前 Apple M3 实验环境中的版本。其他操作系统或硬件环境可能需要根据 PyTorch 官方安装方式调整安装命令。

### 训练

```bash
python src/train.py
```

训练脚本中的模型、数据集配置和实验参数以实际代码为准。

### 推理

```bash
python src/predict.py --source datasets/NEU-YOLO/images/test
```

运行推理前，需要准备 NEU-DET 数据集及对应的模型权重，并确保脚本中的默认模型路径存在。

## 9. 项目总结与局限性

本项目完成了从原始工业图像标注处理、YOLO 模型训练、实验对比、错误分析、独立测试集评估到推理系统开发的完整流程。

当前模型在 patches、scratches 等类别上取得了较好的检测效果，但 crazing 类别仍存在明显漏检问题，整体 mAP50-95 也有提升空间。

目前仍存在以下局限：

1. 实验主要基于 NEU-DET 数据集，数据规模和场景多样性有限。
2. 当前实验主要为单次训练，尚未验证不同随机种子下的稳定性。
3. crazing 类别的检测效果较弱，仍需进一步分析。
4. 尚未完成真实工业生产环境部署、跨设备泛化验证和推理服务压力测试。
5. 尚未完成 ONNX、TensorRT 等模型部署优化。

后续可围绕类别不平衡、难样本分析、检测结果稳定性以及模型部署展开研究。

## 10. 声明

本项目主要用于工业视觉目标检测学习与实验研究。实验结果仅代表当前数据集、训练配置和评估环境下的表现，不代表模型已经达到真实工业生产部署标准。