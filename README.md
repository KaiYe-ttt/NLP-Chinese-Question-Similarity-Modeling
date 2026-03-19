本项目实现了一个中文句子对语义匹配模型，基于：
BiLSTM（双向长短期记忆网络）
Attention 机制
对比学习（Contrastive Learning）
用于判断两个句子是否语义相似（0/1 二分类任务）。
无需任何预训练模型（如 BERT），完全从零训练，适合课程实验与项目实践。

整体流程如下：
输入句子对 (s1, s2)
        ↓
Embedding（随机初始化）
        ↓
BiLSTM（双向编码）
        ↓
Attention（加权句向量）
        ↓
句向量交互：
[h1, h2, |h1-h2|, h1*h2]
        ↓
全连接层（分类）
        ↓
输出 logits

项目结构
├── data/
│   ├── train.tsv
│   ├── val.tsv
│   └── test.tsv
│
├── model.py          # 模型定义（BiLSTM + Attention）
├── dataset.py        # 数据加载
├── loss.py           # 对比学习损失
├── train.py          # 训练入口
├── utils.py          # 构建词表
│
├── best_model.pth    # 保存的最佳模型（训练后生成）
├── training_curve.png # 训练曲线（训练后生成）
└── README.md

数据采用 TSV 格式：
**句子1 \t 句子2 \t 标签**
