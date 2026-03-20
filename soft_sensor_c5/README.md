# SE-LLM Soft Sensor for C5 Quality Prediction

基于SE-LLM的C5软测量系统，将时序序列转换为语义嵌入进行质量预测。

## 项目结构

```
soft_sensor_c5/
├── data_provider/          # 数据加载模块
│   ├── data_loader.py     # C5数据集加载器
│   └── data_factory.py    # 数据工厂
├── models/                 # 模型模块
│   ├── se_soft_sensor.py  # SE-LLM软测量模型
│   ├── layers.py          # MLP和时间适配器
│   └── fusion.py          # 语义对齐和融合模块
├── exp/                    # 实验模块
│   └── exp_soft_sensor.py # 训练和测试逻辑
├── utils/                  # 工具模块
│   ├── tools.py           # 早停等工具
│   └── metrics.py         # 评估指标
└── run.py                  # 主运行脚本
```

## 数据说明

- **数据集**: C5.csv (位于 `../dataset/C5/`)
- **列结构**:
  - 第1列: 日期时间
  - 第2-44列: 43个过程参数
  - 第45列: C5目标变量
- **任务**: 使用过程参数的历史窗口预测C5质量变量

## 快速开始

### 1. 训练模型

```bash
cd soft_sensor_c5
python run.py --is_training 1 --seq_len 96 --token_len 48 --batch_size 32
```

### 2. 测试模型

```bash
python run.py --is_training 0
```

## 关键参数

- `--seq_len`: 输入序列长度（默认96）
- `--token_len`: token长度（默认48）
- `--batch_size`: 批次大小（默认32）
- `--learning_rate`: 学习率（默认0.0001）
- `--train_epochs`: 训练轮数（默认50）
- `--patience`: 早停耐心值（默认5）

## 模型特点

1. **语义嵌入**: 使用Qwen-0.5B LLM将时序数据转换为语义空间
2. **跨模态融合**: 通过注意力机制融合时序特征和文本原型
3. **时间适配器**: 为LLM添加时间感知能力
4. **软测量设计**: 专门针对工业过程的质量预测任务

## 输出结果

训练完成后，结果保存在 `./results/{setting}/`:
- `metrics.txt`: 评估指标（MSE, MAE, RMSE, MAPE, R²）
- `preds.npy`: 预测值
- `trues.npy`: 真实值
