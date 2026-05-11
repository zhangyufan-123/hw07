# 人工智能导论 作业07
## 胸部X光肺炎影像二分类实验

### 项目目录结构
- train.py              模型训练、测试、绘图主程序
- report.md             实验报告（任务一 + 任务二）
- README.md             运行说明
- requirements.txt      依赖库
- chest_xray/            数据集文件夹
- figures/              
  - curves.png          训练损失与准确率曲线
  - cm.png              混淆矩阵图片

### 运行环境
Python 3.x
依赖库：
tensorflow
numpy
matplotlib
seaborn
scikit-learn
Pillow

### 运行步骤
1. 安装依赖
pip install -r requirements.txt

2. 运行训练与测试
python train.py

3. 程序自动输出
- 训练曲线 & 混淆矩阵图片
- 测试集准确率、精确率、召回率、F1分数

### 数据集
数据集：Chest X-Ray Images (Pneumonia)
类别：正常(Normal) / 肺炎(Pneumonia)
训练集：5216张
测试集：624张
从训练集按8:2划分验证集

### 实验结果（真实运行结果）
- 测试准确率：81.25%
- 肺炎召回率：99%
- 肺炎F1分数：87%