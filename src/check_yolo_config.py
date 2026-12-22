
from ultralytics.data.utils import check_det_dataset
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT_DIR / "datasets" / "NEU-YOLO" / "neu.yaml"

data = check_det_dataset(str(DATA_YAML))

print("========== YOLO 数据配置检查 ==========")
print("类别数量：", data["nc"])
print("类别名称：", data["names"])
print("训练集路径：", data["train"])
print("验证集路径：", data["val"])
print("测试集路径：", data["test"])
