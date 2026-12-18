<div align="center">

# Stanford CS231n (2025) 中文精读讲义

**Deep Learning for Computer Vision · 从线性分类器、反向传播到现代 CNN 架构与训练工程**

[![Course](https://img.shields.io/badge/Stanford-CS231n%202025-8C1515?style=flat-square&logo=academia&logoColor=white)](https://cs231n.stanford.edu/)
[![Typesetting](https://img.shields.io/badge/Typeset-XeLaTeX%20%2B%20CTeX-008080?style=flat-square&logo=latex&logoColor=white)](https://www.tug.org/xetex/)
[![Lectures](https://img.shields.io/badge/已整理讲次-2%20讲%20(67%20页)-2563EB?style=flat-square)](#讲义目录)
[![Figures](https://img.shields.io/badge/去字幕高清配图-68%20张-059669?style=flat-square)](#讲义目录)
[![Status](https://img.shields.io/badge/状态-持续更新中-F59E0B?style=flat-square)](#后续更新计划)

</div>

---

## 简介

本仓库持续整理斯坦福大学 **CS231n: Deep Learning for Computer Vision（2025 版）** 的中文精读讲义（PDF），面向希望系统打牢计算机视觉与深度学习基础的读者。每份讲义均基于完整课程视频与课件重构教学逻辑，具备以下特点：

- **读者优先的逻辑重构**：围绕核心问题组织章节，去掉口语冗余，保留课堂高频 Q&A 与工程经验判断；
- **完整数学与代码闭环**：保留关键公式推导并附即时符号说明，还原课堂核心 NumPy / PyTorch 代码与横向对比表；
- **去字幕高清课件配图**：精选核心教学幻灯片并裁去底部字幕遮挡，每张插图均标注精确视频时间区间；
- **专业 LaTeX 排版**：使用 `XeLaTeX + CTeX` 双遍编译，内置目录、要点/警示框与同页溯源脚注，适合打印或平板精读。

---

## 知识脉络

```mermaid
flowchart LR
    L4["Lec 04 · 神经网络与反向传播<br/>MLP · 激活函数 · 计算图 · 隐式雅可比"] --> L6A["Lec 06 上 · 搭建 CNN<br/>归一化 · Dropout · VGG/ResNet · Kaiming 初始化"]
    L6A --> L6B["Lec 06 下 · 训练 CNN<br/>预处理 · 数据增强/TTA · 迁移学习 · 超参调优"]
    L6B --> NEXT["后续拓展<br/>检测分割 · Vision Transformer · 生成模型"]

    style L4 fill:#EFF6FF,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    style L6A fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#065F46
    style L6B fill:#FFFBEB,stroke:#D97706,stroke-width:2px,color:#78350F
    style NEXT fill:#F3F4F6,stroke:#6B7280,stroke-dasharray: 5 5,color:#374151
```

---

## 讲义目录

| 讲次 | 讲义主题 | 主讲教师 | 篇幅 / 配图 | PDF 下载与阅读 |
| :---: | --- | :---: | :---: | :---: |
| **Lec 04** | 神经网络与反向传播 | Ehsan Adeli | 35 页 · 33 图 | [打开 PDF](./斯坦福CS231n_2025_第4讲_神经网络与反向传播.pdf) |
| **Lec 06** | 训练 CNN 与经典 CNN 架构 | Zane Durante | 32 页 · 35 图 | [打开 PDF](./斯坦福CS231n_2025_第6讲_训练CNN与经典CNN架构.pdf) |

---

## 各讲核心提要

<details open>
<summary><strong>📘 Lecture 04 · 神经网络与反向传播（Neural Networks and Backpropagation）</strong></summary>

> **核心问题**：如何从只能切出直线边界的线性分类器扩展出多层非线性神经网络，并借助计算图与反向传播高效、模块化地计算标量、向量乃至矩阵运算的解析梯度？

1. **目标函数与优化回顾**：Softmax 与 SVM/Hinge Loss（间隔 $1$）对比、数值梯度检验与解析梯度分工、小批量 SGD（32/64/128/256）、动量/RMSProp/Adam 与学习率调度（Step / Cosine / Linear / Inverse sqrt）。
2. **多层网络与激活函数**：极坐标非线性直觉、两层/三层 MLP 维度链、CIFAR-10 跨类别共享局部模板（3072→100→10）、无激活时的线性坍缩证明，以及 7 种激活函数（ReLU / Leaky ReLU / ELU / Sigmoid / Tanh / GELU / SiLU）对比。
3. **实现、容量、正则化与生物类比**：三层前向与约 20 行 NumPy 两层训练完整闭环；为什么用正则化 $\lambda$ 而非缩减网络防过拟合；生物神经元启发与大脑类比边界（Xie et al. 2019、London & Hausser）。
4. **标量反向传播与 PyTorch 接口**：$f(x,y,z)=(x+y)z$ 与 Sigmoid 神经元初等门/复合门完整数值追踪、四大梯度流门电路（加法分配器、乘法交换器、复制求和器、最大值路由器）与 `torch.autograd.Function` 前向缓存机制。
5. **向量与矩阵自动微分**：梯度与原变量同形不变量、4D ReLU 稀疏对角雅可比、$N=64, D=M=4096$ 显式雅可比 256 GB 显存爆炸分析，以及矩阵乘法闭式公式 $\frac{\partial L}{\partial x}=(\frac{\partial L}{\partial y})w^T$、$\frac{\partial L}{\partial w}=x^T(\frac{\partial L}{\partial y})$ 的逐元素推导。

</details>

<details open>
<summary><strong>📗 Lecture 06 · 训练 CNN 与经典 CNN 架构（Training CNNs and CNN Architectures）</strong></summary>

> **核心问题**：如何把卷积、池化、归一化、Dropout、激活函数与权重初始化组合成能稳定训练的深度 CNN（如 VGGNet 与 ResNet），并通过数据预处理、数据增强、迁移学习与超参数协议高效落地？

1. **CNN 核心层组件**：卷积与池化回顾、归一化层统一两步范式（LayerNorm 公式及 Batch / Layer / Instance / Group Norm 维度切片对比）、Dropout 冗余表征与 $2^{4096}$ 指数集成解释及测试阶段缩放。
2. **激活函数演进**：Sigmoid 饱和区梯度消失、ReLU 正区不饱和与约 $6\times$ 收敛加速及 Dead ReLU、GELU 与 SiLU 零点平滑特性及激活层放置位置。
3. **经典 CNN 架构深度革命**：ILSVRC 2010–2017 错误率演进（28.2% → 2.3%，超越人类 5.1%）；VGGNet 三层 $3\times 3$ 卷积等效 $7\times 7$ 感受野与参数对比（$27C^2$ vs $49C^2$）；ResNet 深层退化优化归因、残差块 $H(x)=F(x)+x$ 与 152 层里程碑（3.57% Top-5 错误率）。
4. **权重初始化**：6 层 4096 宽 ReLU 网络中 $\mathrm{std}=0.01$ 坍缩与 $\mathrm{std}=0.05$ 爆炸（$\mathrm{std}=109.24$）实验，以及 Kaiming / MSRA 初始化公式 $\mathrm{std}=\sqrt{2/D_{\text{in}}}$。
5. **数据预处理与数据增强**：RGB 三通道零均值单位方差标准化、水平翻转语义边界、ResNet 随机缩放裁剪（短边 $[256,480]$ 裁 $224\times 224$）与 5 尺度 10 裁剪 TTA（+1%~2% 增益）、色彩抖动与 Cutout。
6. **迁移学习与超参数调优**：4096 维特征空间 L2 近邻检索、冻结主干 vs 全网微调、2×2 迁移决策矩阵与 LoRA 中间路线、PyTorch/HuggingFace Model Zoo；六步超参数调优协议、Train/Val 曲线诊断与随机搜索完胜网格搜索（Bergstra & Bengio, 2012）。

</details>

---

## 后续更新计划

- [x] Lecture 04：神经网络与反向传播（Neural Networks and Backpropagation）
- [x] Lecture 06：训练 CNN 与经典 CNN 架构（Training CNNs and CNN Architectures）
- [ ] Lecture 05：卷积神经网络基础（Convolutional Neural Networks）
- [ ] 后续课程（Vision Transformer、目标检测与语义分割、生成模型等）持续补充

---

## 课程与参考来源

- **官方课程**：Stanford University [CS231n: Deep Learning for Computer Vision (2025)](https://cs231n.stanford.edu/)
- **视频参考**：[Bilibili 斯坦福 CS231n 2025 中配重制合集（BV1W1Jc6FErS）](https://www.bilibili.com/video/BV1W1Jc6FErS)

> 本仓库仅用于个人课程学习与知识整理，课件原图版权归 Stanford CS231n 课程组及原作者所有。
