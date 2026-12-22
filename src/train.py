
from pathlib import Path

import torch
from ultralytics import YOLO


# =========================
# 1. 路径配置
# =========================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_YAML = ROOT_DIR / "datasets" / "NEU-YOLO" / "neu.yaml"

PROJECT_DIR = ROOT_DIR / "runs" / "industrial_defect"

MODEL_PATH = PROJECT_DIR / "yolo26n_no_mosaic_640" / "weights" / "best.pt"


# =========================
# 2. 设备检查
# =========================

if torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("训练设备：", device)
print("PyTorch版本：", torch.__version__)
print("数据集配置：", DATA_YAML)


# =========================
# 3. 加载预训练模型
# =========================

model = YOLO("yolo26n.pt")

print("YOLO26n模型加载成功")


# =========================
# 4. 开始训练
# =========================

results = model.train(
    data=str(DATA_YAML),

    epochs=50,
    imgsz=640,
    batch=8,
    mosaic=0.0,

    device=device,
    workers=0,

    optimizer="auto",
    patience=15,

    seed=42,
    deterministic=True,

    project=str(PROJECT_DIR),
    name="yolo26n_no_mosaic_640",
    exist_ok=False,

    save=True,
    plots=True,
    verbose=True
)


# =========================
# 5. 训练结果
# =========================

print("\n========== 训练完成 ==========")
print("最佳模型路径：")
print(MODEL_PATH)