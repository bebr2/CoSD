<div align="center">

<h1>🎯 CoSD: <u>Co</u>ntrastive <u>S</u>elf-<u>D</u>istillation</h1>
<h3>基于用户反馈的对比自蒸馏训练框架</h3>

<p>
  <a href="https://arxiv.org/abs/2612.35151"><img src="https://img.shields.io/badge/arXiv-2612.35151-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.35151"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Papers-2612.35151-FFD21E?style=for-the-badge" alt="HF Papers"></a>
  <a href="https://www.alphaxiv.org/abs/2612.35151"><img src="https://img.shields.io/badge/alphaXiv-2612.35151-2EA44F?style=for-the-badge" alt="alphaXiv"></a>
  <a href="https://iclr.cc/"><img src="https://img.shields.io/badge/ICLR%202027-Accepted%20%F0%9F%8E%89-2171B5?style=for-the-badge" alt="ICLR 2027"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-E5534B?style=for-the-badge" alt="English README"></a>
</p>

<p>
  <b>Changyue Wang</b><sup>1*</sup>,
  <b>Qingyao Ai</b><sup>1†</sup>,
  <b>Mo Yu</b><sup>2</sup>,
  <b>Blaze Chen</b><sup>2</sup>,<br>
  <b>Weihang Su</b><sup>1</sup>,
  <b>Min Zhang</b><sup>1</sup>,
  <b>Yiqun Liu</b><sup>1</sup>
</p>

<p>
  <sup>1</sup>清华大学计算机科学与技术系 &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup>腾讯混元（Tencent Hunyuan）<br>
  <sub><sup>*</sup>本工作完成于腾讯混元实习期间。 &nbsp;&nbsp; <sup>†</sup>通讯作者（<code>aiqy@tsinghua.edu.cn</code>）。</sub>
</p>

<p>
  <a href="#-最新动态">最新动态</a> ·
  <a href="#-核心亮点">核心亮点</a> ·
  <a href="#-主要实验结果">实验结果</a> ·
  <a href="#-目录结构">目录结构</a> ·
  <a href="#-环境安装">环境安装</a> ·
  <a href="#-数据格式">数据格式</a> ·
  <a href="#-启动训练">启动训练</a> ·
  <a href="#-引用">引用</a>
</p>

<img src="assets/overview.png" alt="CoSD 逐 Token 优势对比示意图" width="96%" />

</div>

---

## 📢 最新动态

- **[2026.12]** 🎉 **好消息：本文已被 ICLR 2027 录用！** 论文现已上线 [arXiv (`2612.35151`)](https://arxiv.org/abs/2612.35151)、[Hugging Face Papers](https://huggingface.co/papers/2612.35151) 与 [alphaXiv](https://www.alphaxiv.org/abs/2612.35151)，同步开源主实验训练脚本（[`train.py`](train.py)）。

> ⭐ 如果 **CoSD** 对你的科研或上线后持续对齐实践有帮助，欢迎点一颗 Star 支持一下！

---

## ✨ 核心亮点

线上部署的大语言模型每天都会产生海量真实交互日志，用户的自然追问往往隐含着纠错、风格偏好或不满信号。以 **SDPO** 为代表的反馈自蒸馏方法让模型读完后续消息 `o+` 后重新给原回答 `y` 打分，并将得分变化 `log p(y | c, T(o+)) - log p(y | c)` 蒸馏回策略。然而我们发现，这一得分变化中混杂着严重的系统性背景偏移：哪怕只塞入空模板或完全无关的随机消息，也会在不同回答上引发不可忽视且随回答变化的分数漂移。**CoSD** 通过极其简洁的对比构造彻底解决该问题：

- **⚖️ 沿反馈轴精确消去消息无关背景**：不再与“无反馈原策略”做差，而是将真实追问下的得分与从其他交互中长度匹配采样的 `k = 3` 条参考消息的平均得分做差：
  ```text
  C_t = log p(y_t | c, T(o+)) - (1/k) * sum_{j=1..k} log p(y_t | c, T(o-_j))
  ```
  任何不依赖具体消息内容的加性偏移（模板效应、发声模型归一化项 `-log Z(c, y)` 等）无需估计即可逐 Token 精确抵消。
- **🧩 安全引入跨会话用户历史**：由于所有打分分支共享同一段前置上下文，历史引入的用户级偏移会在对比中自动抵消，只保留历史对“理解当前反馈含义”的增益；训练时拼接用户最多 5 条其他会话的历史追问（`c = (H, x)`），**线上部署无需任何历史**。
- **🪶 纯日志驱动、极简零依赖**：**无需外部奖励模型**、**无需人工偏好标注**、**无需额外采样生成**，单个约 190 行脚本直接读取交互日志完成端到端训练。
- **🛡️ 跨骨干、跨模板、跨 On/Off-Policy 稳定提升**：在 Qwen3-4B、Qwen3-8B、Olmo-3-7B-Instruct 以及 SDPO 严重崩塌的 Gemma3-12B 上，跨 WildChat 与 WildFeedback 双真实语料，以及模拟用户的 On-Policy / Off-Policy 设定下均稳定超越 Base 与 SDPO。

<details>
<summary>🔍 <b>为什么传统反馈自蒸馏（SDPO）会混入与反馈无关的背景信号？</b>（点击展开预实验测量结果）</summary>
<br>
<div align="center">
  <img src="assets/background.png" alt="WildChat 预实验背景偏移测量" width="94%" />
  <p><sub>在 2,000 条 WildChat 回复（Qwen3-4B 与 Qwen3-8B）上，空模板与无关参考消息都能产生与真实追问同量级的得分变化，且跨背景十分位与总偏移高度同步。全局均值中心化只能去掉 22%（4B）和 6%（8B）的均方背景，而 <b>CoSD</b> 的逐样本对比可以精确消除这一分量。</sub></p>
</div>
</details>

---

## 📊 主要实验结果

### 真实交互日志主实验（纯日志方法，论文 Table 1）

| 骨干模型 | 训练语料 | 方法 | AlpacaEval LC | Arena-Hard | Arena Creative | IFEval | MMLU-Pro |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | — | Base | 32.75 | 6.50 | 9.05 | 78.19 | 58.47 |
| | WC | SDPO | 42.88 | 6.07 | 11.63 | 74.31 | 60.53 |
| | WC | **CoSD** | **45.41** | **7.17** | **15.76** | 76.52 | **61.59** |
| | WF | SDPO | 33.85 | 5.52 | 9.53 | **80.04** | 58.24 |
| | WF | **CoSD** | **44.56** | **6.73** | **11.40** | 79.48 | **60.76** |
| **Qwen3-8B** | — | Base | 44.47 | 9.02 | 17.98 | 81.52 | 63.00 |
| | WC | SDPO | 42.08 | 7.56 | 8.96 | 80.04 | 61.85 |
| | WC | **CoSD** | **57.22** | **9.20** | **23.39** | **82.62** | **64.31** |
| | WF | SDPO | 35.13 | 7.71 | 11.82 | 81.15 | 61.34 |
| | WF | **CoSD** | **52.18** | **9.75** | **21.90** | **81.89** | **63.88** |
| **Olmo-3-7B-Instruct** | — | Base | 43.70 | 5.39 | 15.91 | 81.15 | 53.57 |
| | WC | SDPO | 46.88 | 5.36 | 17.76 | 82.26 | **54.32** |
| | WC | **CoSD** | **47.67** | 5.20 | **21.51** | 81.70 | 54.23 |
| | WF | SDPO | 45.37 | 5.31 | 18.19 | 80.78 | 53.95 |
| | WF | **CoSD** | **47.33** | **5.87** | **18.22** | **83.55** | **54.17** |

<sub>WC = WildChat（约 5 万条交互），WF = WildFeedback（约 5 万条交互）。CoSD 在全部 6 个设定上的 AlpacaEval LC 同样领先需要额外生成的基线（SRSFT、DPO、SimPO），且在 Gemma3-12B 上避免了 SDPO 的全面崩塌。</sub>

### On-Policy 与 Off-Policy 模拟用户实验（Olmo-3-7B-Instruct，论文 Figure 5）

<div align="center">
  <img src="assets/controlled.png" alt="Olmo-3-7B-Instruct On-Policy 与 Off-Policy 实验结果" width="94%" />
  <p><sub>在 TL;DR 摘要任务、两种用户画像下随 250 轮交互推进的对 Base 胜率曲线（阴影为 ±1 SE）。</sub></p>
</div>

---

## 📁 目录结构

本仓库刻意保持极简，**仅包含主实验的完整自包含训练代码**：

```text
CoSD/
├── train.py            # CoSD 完整训练入口（长度匹配参考采样、跨会话用户历史拼接、对比自蒸馏损失）
├── requirements.txt    # 实测通过的训练依赖版本
├── assets/             # README 展示插图
├── README.md           # 英文说明文档
└── README_zh.md        # 中文说明文档
```

---

## 🔧 环境安装

```bash
git clone https://github.com/bebr2/CoSD.git
cd CoSD
pip install -r requirements.txt
pip install --no-build-isolation flash-attn==2.7.4
```

实测环境：`torch==2.7.1`、`transformers==4.57.6`、`accelerate==1.6.0`、`bitsandbytes==0.46.1`、`flash-attn==2.7.4`（BF16，NVIDIA H20 GPU）。

---

## 📚 数据格式

`train.py` 直接读取单个 UTF-8 JSONL 文件，每行代表一条交互日志 `(u, x, y, o+)`。同时兼容标准 `role`/`content` 与 ShareGPT 风格 `from`/`value` 消息格式，以及 WildChat 的 `conversation_hash` / `hashed_ip` 字段名：

```json
{
  "id": "conv_0001_turn_1",
  "session_id": "conv_0001",
  "user_id": "user_hash_a1b2",
  "prompt": [
    {"role": "user", "content": "Summarize the key features of Apple Watch."}
  ],
  "completion": {"role": "assistant", "content": "Here are the main features... ### Conclusion ..."},
  "user_response": {"role": "user", "content": "Remove the conclusion and keep only the main bullet points."}
}
```

| 字段 | 是否必填 | 说明 |
| :--- | :---: | :--- |
| `id` | 必填 | 当前交互记录的唯一 ID |
| `session_id`（或 `conversation_hash`） | 必填 | 会话 ID，用于保证参考消息与用户历史均严格执行留一会话（leave-one-session-out） |
| `user_id`（或 `hashed_ip`） | 可选 | 匿名用户标识，用于拼接跨会话历史 `H`；为空或 `null` 时自动退化为无历史 CoSD 训练 |
| `prompt` | 必填 | 当前对话上文消息列表 `x` |
| `completion` | 必填 | 日志中的助手原回答 `y` |
| `user_response` | 必填 | 用户的真实后续消息 `o+`（不可为空） |

> 如需严格复现确定性参考抽样，请**保持输入 JSONL 行顺序固定**：`train.py` 在训练开始前一次性构造全部样本的 `k = 3` 条跨会话长度匹配参考消息（64 候选窗，随机种子 `1214`）与用户跨会话历史（最多 5 条其他会话追问，截断至 100 tokens），并在各轮复用。对于 WildFeedback 语料，跨会话 `user_id` 需按论文附录 C 的规则匹配回 WildChat 获取（不提供则自动退化为无历史对比训练）。

---

## 🚀 启动训练

使用论文主实验统一配方（有效 batch `128`、学习率 `2e-6`、`2 epochs`、`k = 3`、余弦退火 + 5% warmup、8-bit AdamW、BF16、梯度检查点、FlashAttention-2、`seed = 42`）：

```bash
# 4 卡训练（单卡 batch 4 × 梯度累积 8 × 4 卡 = 128）
torchrun --standalone --nproc_per_node=4 train.py \
  --model Qwen/Qwen3-4B \
  --data /path/to/interactions.jsonl \
  --output ./checkpoints/cosd-qwen3-4b

# 8 卡训练（单卡 batch 4 × 梯度累积 4 × 8 卡 = 128）
torchrun --standalone --nproc_per_node=8 train.py \
  --model Qwen/Qwen3-8B \
  --data /path/to/interactions.jsonl \
  --output ./checkpoints/cosd-qwen3-8b
```

<details>
<summary>📐 <b>实现细节与硬件约束说明</b></summary>

- **GPU 卡数要求**：脚本固定 `per_device_train_batch_size = 4` 并自动设置 `gradient_accumulation_steps = 128 // (4 * WORLD_SIZE)` 以保持有效 batch 恒为 `128`，因此 `4 * WORLD_SIZE` 需整除 `128`（支持 `1 / 2 / 4 / 8 / 16 / 32` 卡）。
- **非思考对话模板**：所有分支均以 `enable_thinking=False` 渲染对话模板，与论文训练与评测协议一致。
- **截断与损失掩码**：上下文左截断至 `2048` tokens，回答右截断至 `2048` tokens（末尾追加 EOS），计算损失时跳过回答前 `2` 个 token，与官方 SDPO 代码库保持一致。
- **保存产物**：训练结束后，完整模型权重、分词器与 `trainer_state.json` 直接保存至 `--output` 目录。

</details>

---

## 📝 引用

如果 **CoSD** 对你的研究有所启发，欢迎引用我们的论文：

```bibtex
@misc{wang2026contrastiveselfdistillationuserfeedback,
      title={Contrastive Self-Distillation from User Feedback}, 
      author={Changyue Wang and Qingyao Ai and Mo Yu and Blaze Chen and Weihang Su and Min Zhang and Yiqun Liu},
      year={2026},
      eprint={2612.35151},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.35151}, 
}
```
