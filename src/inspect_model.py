from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent

WEIGHTS_PATH = (
    PROJECT_ROOT
    / "runs/industrial_defect/yolo26n_no_mosaic/weights/best.pt"
)

model = YOLO(str(WEIGHTS_PATH))

print("========== 模型结构检查 ==========")
print(model.model.yaml)

print("\n========== 模型信息 ==========")
model.info()