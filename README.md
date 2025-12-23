肺癌和结肠癌组织病理学图像数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e8634af653ed40b7a73f011858b3b1dc.png)


此数据集包含 25，000个组织病理学图像，共 5 个类。所有图像的大小均为 768 x 768 像素，并且采用 jpeg 文件格式。图像来自符合 HIPAA 并经验证的源的原始样本， 包括750张肺组织（250个良性肺组织、250个肺腺癌和250个肺鳞状细胞癌）和500张结肠组织（250个良性结肠组织和250个结肠腺癌）的总图像，并使用包装增加到25，000张。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2b8fcabc1c434b2c8ba80448368fd52f.png)


以文件夹分类，无标签。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c1be4388b6584d20b4a0a2e0c28ea163.png)

下面代码仅供参考
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4087caff74404fccb00de2c40ae02664.png)

处理这个肺癌和结肠癌组织病理学图像数据集，我们需要执行以下步骤：

1. **环境准备**：
   - 安装必要的库。
   - 组织数据集并创建标签文件。

2. **数据预处理**：
   - 创建一个包含类别信息的 CSV 文件作为标签。
   - 将图像路径和类别标签映射到 CSV 文件中。

3. **模型定义与训练**：
   - 使用YOLOv8进行目标检测或分类任务。

4. **评估与可视化**：
   - 评估模型性能。
   - 可视化结果。

### 环境准备

首先，我们需要安装必要的库。您可以使用以下命令来设置环境：

```bash
pip install ultralytics pandas opencv-python-headless
```

### 数据组织

假设您的数据集已经按照类别进行了组织，并且每个类别的图像存储在单独的文件夹中。以下是文件夹结构示例：

```
datasets/lung_colon_cancer/
├── benign_lung/
│   ├── image0.jpg
│   ├── image1.jpg
│   └── ...
├── adenocarcinoma_lung/
│   ├── image0.jpg
│   ├── image1.jpg
│   └── ...
├── squamous_cell_carcinoma_lung/
│   ├── image0.jpg
│   ├── image1.jpg
│   └── ...
├── benign_colon/
│   ├── image0.jpg
│   ├── image1.jpg
│   └── ...
└── adenocarcinoma_colon/
    ├── image0.jpg
    ├── image1.jpg
    └── ...
```

### 创建标签文件

我们需要创建一个包含图像路径和类别标签的CSV文件。以下是生成标签文件的脚本 `create_labels_csv.py`:

```python
[<title="Create Labels CSV for Lung and Colon Cancer Pathology Images">]
import os
import pandas as pd
from pathlib import Path

# Define paths
base_path = Path('datasets/lung_colon_cancer')
output_csv = base_path / 'labels.csv'

# Class names and their corresponding IDs
class_names = {
    'benign_lung': 0,
    'adenocarcinoma_lung': 1,
    'squamous_cell_carcinoma_lung': 2,
    'benign_colon': 3,
    'adenocarcinoma_colon': 4
}

# Initialize lists to store file paths and labels
file_paths = []
labels = []

# Iterate over each class directory
for class_name, class_id in class_names.items():
    class_dir = base_path / class_name
    for image_file in class_dir.glob('*.jpg'):
        file_paths.append(str(image_file))
        labels.append(class_id)

# Create DataFrame
df = pd.DataFrame({
    'file_path': file_paths,
    'label': labels
})

# Save to CSV
df.to_csv(output_csv, index=False)
print(f"Labels CSV saved to {output_csv}")
```

### 划分数据集

我们将数据集划分为训练集、验证集和测试集。以下是划分数据集的脚本 `split_dataset.py`:

```python
[<title="Split Dataset into Train, Val, Test Sets">]
import os
import random
import pandas as pd
from sklearn.model_selection import train_test_split

# Define paths
base_path = 'datasets/lung_colon_cancer'
csv_path = os.path.join(base_path, 'labels.csv')

# Read the labels CSV
df = pd.read_csv(csv_path)

# Split the dataset
train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)

# Save the splits to CSV files
train_df.to_csv(os.path.join(base_path, 'train.csv'), index=False)
val_df.to_csv(os.path.join(base_path, 'val.csv'), index=False)
test_df.to_csv(os.path.join(base_path, 'test.csv'), index=False)

print("Dataset splitting completed.")
```

### 创建YAML配置文件

确保您有一个正确的YAML配置文件 `lung_colon_cancer.yaml` 来描述数据集。以下是示例配置文件：

```yaml
[<title="YOLOv8 Configuration File for Lung and Colon Cancer Pathology Image Classification">]
train: ../datasets/lung_colon_cancer/train.csv
val: ../datasets/lung_colon_cancer/val.csv

nc: 5
names: ['benign_lung', 'adenocarcinoma_lung', 'squamous_cell_carcinoma_lung', 'benign_colon', 'adenocarcinoma_colon']
```

将上述内容保存为 `datasets/lung_colon_cancer/lung_colon_cancer.yaml`。

### 模型定义与训练

我们将使用YOLOv8进行分类任务。以下是训练脚本 `train_classification.py`:

```python
[<title="Training Script for Lung and Colon Cancer Pathology Image Classification using YOLOv8">]
from ultralytics import YOLO

# Load a model
model = YOLO('yolov8n-cls.pt')  # load a pretrained classification model (recommended for training)

# Train the model
results = model.train(
    data='../datasets/lung_colon_cancer/lung_colon_cancer.yaml',
    epochs=50,
    imgsz=768,
    batch=16,
    project='../runs/train',
    name='lung_colon_cancer_classification'
)

# Evaluate the model
metrics = model.val()
results = model.export(format='onnx')  # export the trained model to ONNX format
```

### 评估与可视化

使用YOLOv8自带的评估脚本来评估分类模型。

```python
[<title="Evaluation Script for Lung and Colon Cancer Pathology Image Classification using YOLOv8">]
from ultralytics import YOLO

# Load the best model
best_model = YOLO('../runs/train/lung_colon_cancer_classification/weights/best.pt')

# Evaluate the model on the validation dataset
metrics = best_model.val(data='../datasets/lung_colon_cancer/lung_colon_cancer.yaml', conf=0.5)
print(metrics)
```

### 用户界面

我们将使用 PyQt5 创建一个简单的 GUI 来加载和运行模型进行实时预测。以下是用户界面脚本 `ui.py`:

```python
[<title="PyQt5 Main Window for Lung and Colon Cancer Pathology Image Classification">]
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt
from ultralytics import YOLO

# Load model
classification_model = YOLO('../runs/train/lung_colon_cancer_classification/weights/best.pt')

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("肺癌和结肠癌组织病理学图像分类系统")
        self.setGeometry(100, 100, 800, 600)

        self.initUI()

    def initUI(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.layout = QVBoxLayout()

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.image_label)

        self.load_image_button = QPushButton("加载图像", self)
        self.load_image_button.clicked.connect(self.load_image)
        self.layout.addWidget(self.load_image_button)

        self.predict_button = QPushButton("开始预测", self)
        self.predict_button.clicked.connect(self.start_prediction)
        self.layout.addWidget(self.predict_button)

        self.central_widget.setLayout(self.layout)

        self.image_path = None

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图像文件", "", "Images (*.png *.jpg *.jpeg);;All Files (*)", options=options)
        if file_name:
            self.image_path = file_name
            self.display_image(file_name)

    def display_image(self, path):
        pixmap = QPixmap(path)
        scaled_pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(scaled_pixmap)

    def start_prediction(self):
        if self.image_path is not None:
            original_image = cv2.imread(self.image_path)
            image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

            # Prediction
            results = classification_model.predict(image_rgb, size=768)[0]

            # Map class ID to name
            class_names = ['良性肺组织', '肺腺癌', '肺鳞状细胞癌', '良性结肠组织', '结肠腺癌']
            class_id = int(results.probs.argmax())
            class_name = class_names[class_id]
            confidence = float(results.probs.max())

            # Display result
            font = cv2.FONT_HERSHEY_SIMPLEX
            text = f'{class_name} ({confidence:.2f})'
            cv2.putText(image_rgb, text, (10, 50), font, 1, (0, 255, 0), 2)

            h, w, ch = image_rgb.shape
            bytes_per_line = ch * w
            qt_image = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            scaled_pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
            self.image_label.setPixmap(scaled_pixmap)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

请确保将路径替换为您实际的路径。

### 使用说明

1. **配置路径**：
   - 确保 `datasets/lung_colon_cancer` 目录结构正确，并且包含 `train.csv`, `val.csv`, 和 `test.csv` 文件。
   - 确保 `runs/train/lung_colon_cancer_classification/weights/best.pt` 是训练好的 YOLOv8 分类模型权重路径。

2. **运行脚本**：
   - 在终端中运行 `create_labels_csv.py` 脚本来生成标签CSV文件。
   - 在终端中运行 `split_dataset.py` 脚本来划分数据集。
   - 在终端中运行 `check_dataset.py` 脚本来检查数据集的有效性。
   - 在终端中运行 `train_classification.py` 脚本来训练分类模型。
   - 在终端中运行 `evaluate_classification.py` 来评估分类模型性能。
   - 在终端中运行 `ui.py` 来启动 GUI 应用程序。

3. **注意事项**：
   - 确保所有必要的工具箱已安装，特别是 `ultralytics` 和 `PyQt5`。
   - 根据需要调整参数，如 `epochs` 和 `batch_size`。

### 示例

假设您的数据文件夹结构如下：
```
datasets/
└── lung_colon_cancer/
    ├── benign_lung/
    │   ├── image0.jpg
    │   ├── image1.jpg
    │   └── ...
    ├── adenocarcinoma_lung/
    │   ├── image0.jpg
    │   ├── image1.jpg
    │   └── ...
    ├── squamous_cell_carcinoma_lung/
    │   ├── image0.jpg
    │   ├── image1.jpg
    │   └── ...
    ├── benign_colon/
    │   ├── image0.jpg
    │   ├── image1.jpg
    │   └── ...
    ├── adenocarcinoma_colon/
    │   ├── image0.jpg
    │   ├── image1.jpg
    │   └── ...
    ├── labels.csv
    ├── train.csv
    ├── val.csv
    └── test.csv
```

并且每个数据集中包含相应的图像和标签文件。运行 `ui.py` 后，您可以点击按钮来加载图像并进行肺癌和结肠癌组织病理学图像分类。




