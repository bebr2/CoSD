<div align="center">

<h1>🎯 CoSD: <u>Co</u>ntrastive <u>S</u>elf-<u>D</u>istillation</h1>
<h3>Contrastive Self-Distillation from User Feedback</h3>

<p>
  <a href="https://arxiv.org/abs/2612.35151"><img src="https://img.shields.io/badge/arXiv-2612.35151-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.35151"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Papers-2612.35151-FFD21E?style=for-the-badge" alt="HF Papers"></a>
  <a href="https://www.alphaxiv.org/abs/2612.35151"><img src="https://img.shields.io/badge/alphaXiv-2612.35151-2EA44F?style=for-the-badge" alt="alphaXiv"></a>
  <a href="https://iclr.cc/"><img src="https://img.shields.io/badge/ICLR%202027-Accepted%20%F0%9F%8E%89-2171B5?style=for-the-badge" alt="ICLR 2027"></a>
  <a href="README_zh.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-E5534B?style=for-the-badge" alt="中文文档"></a>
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
  <sup>1</sup>Department of Computer Science and Technology, Tsinghua University &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup>Tencent Hunyuan<br>
  <sub><sup>*</sup>Work done during an internship at Tencent Hunyuan. &nbsp;&nbsp; <sup>†</sup>Corresponding author (<code>aiqy@tsinghua.edu.cn</code>).</sub>
</p>

<p>
  <a href="#-news">News</a> ·
  <a href="#-highlights">Highlights</a> ·
  <a href="#-main-results">Results</a> ·
  <a href="#-repository-structure">Structure</a> ·
  <a href="#-installation">Installation</a> ·
  <a href="#-data-format">Data Format</a> ·
  <a href="#-training">Training</a> ·
  <a href="#-citation">Citation</a>
</p>

<img src="assets/overview.png" alt="CoSD Token-Level Advantage Comparison" width="96%" />

</div>

---

## 📢 News

- **[2026.12]** 🎉 **CoSD has been accepted to ICLR 2027!** Our paper is now live on [arXiv (`2612.35151`)](https://arxiv.org/abs/2612.35151), [Hugging Face Papers](https://huggingface.co/papers/2612.35151), and [alphaXiv](https://www.alphaxiv.org/abs/2612.35151), alongside the main-experiment training code ([`train.py`](train.py)).

> ⭐ If you find **CoSD** useful for your research or post-deployment alignment workflows, please consider starring this repository!

---

## ✨ Highlights

Deployed LLMs accumulate vast logs of natural user follow-up messages that correct errors, adjust formatting, or signal dissatisfaction. Feedback-driven self-distillation methods such as **SDPO** re-score the prior response `y` after reading the follow-up `o+` and distill the score shift `log p(y | c, T(o+)) - log p(y | c)`. However, we uncover a systematic confound: even empty templates or unrelated messages induce sizable, response-dependent score shifts (`b_Q(c, y)`). **CoSD** resolves this cleanly:

- **⚖️ Exact Cancellation Along the Feedback Axis**: Instead of comparing against the no-feedback policy, CoSD contrasts the real follow-up against `k = 3` length-matched reference follow-ups sampled from other interactions:
  ```text
  C_t = log p(y_t | c, T(o+)) - (1/k) * sum_{j=1..k} log p(y_t | c, T(o-_j))
  ```
  Any message-independent additive term (template shift, log-normalizer `-log Z(c, y)`) cancels token by token without needing to estimate it.
- **🧩 Safe Cross-Session User History**: Because shared-context effects cancel identically across all scoring branches, CoSD prepends the user's follow-ups from up to 5 other sessions (`c = (H, x)`) to interpret the current feedback accurately during training—while requiring **no user history at deployment**.
- **🪶 Log-Only & Zero Extra Dependencies**: Requires **no external reward model**, **no preference annotations**, and **no extra response generation**—operating directly on logged interactions with a single ~190-line PyTorch/HuggingFace script.
- **🛡️ Stable Across Backbones, Templates & Regimes**: Consistently improves over Base and outperforms SDPO across Qwen3-4B, Qwen3-8B, Olmo-3-7B-Instruct, and Gemma3-12B (where SDPO collapses), across both WildChat and WildFeedback, and in both on-policy and off-policy simulated-user training.

<details>
<summary>🔍 <b>Why does standard feedback self-distillation (SDPO) contain a confounding background?</b> (Click to view preliminary measurements)</summary>
<br>
<div align="center">
  <img src="assets/background.png" alt="Preliminary Background Measurements on WildChat" width="94%" />
  <p><sub>Across 2,000 WildChat replies (Qwen3-4B & Qwen3-8B), both an empty template and unrelated reference messages induce shifts comparable to the real follow-up, tracking the total shift across background deciles. Subtracting a single global mean removes only 22% (4B) and 6% (8B) of its mean square, whereas per-sample contrastive subtraction in <b>CoSD</b> cancels it exactly.</sub></p>
</div>
</details>

---

## 📊 Main Results

### Real-World Interaction Logs (Log-Only Methods, Table 1)

| Backbone | Corpus | Method | AlpacaEval LC | Arena-Hard | Arena Creative | IFEval | MMLU-Pro |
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

<sub>WC = WildChat (~50k triples), WF = WildFeedback (~50k triples). CoSD also leads generation-requiring baselines (SRSFT, DPO, SimPO) on AlpacaEval LC in all 6 settings and avoids SDPO's collapse on Gemma3-12B.</sub>

### On-Policy & Off-Policy Simulated-User Training (Olmo-3-7B-Instruct, Figure 5)

<div align="center">
  <img src="assets/controlled.png" alt="On-Policy and Off-Policy Results on Olmo-3-7B-Instruct" width="94%" />
  <p><sub>Win rate vs. Base over 250 interactions on TL;DR summarization across two user personas. Shading = ±1 SE.</sub></p>
</div>

---

## 📁 Repository Structure

This repository intentionally releases **only the minimal, self-contained training code** for the main real-world log experiments:

```text
CoSD/
├── train.py            # Complete CoSD training entrypoint (reference sampling, user history, contrastive loss)
├── requirements.txt    # Tested training dependencies
├── assets/             # Figures for README
├── README.md           # English documentation
└── README_zh.md        # Chinese documentation
```

---

## 🔧 Installation

```bash
git clone https://github.com/bebr2/CoSD.git
cd CoSD
pip install -r requirements.txt
pip install --no-build-isolation flash-attn==2.7.4
```

Tested environment: `torch==2.7.1`, `transformers==4.57.6`, `accelerate==1.6.0`, `bitsandbytes==0.46.1`, `flash-attn==2.7.4` on BF16 NVIDIA H20 GPUs.

---

## 📚 Data Format

`train.py` reads a single UTF-8 JSONL file where each line is one logged interaction `(u, x, y, o+)`. Both `role`/`content` and ShareGPT-style `from`/`value` message formats are supported, as are WildChat's `conversation_hash` and `hashed_ip` field names:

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

| Field | Required | Description |
| :--- | :---: | :--- |
| `id` | Yes | Unique identifier for the interaction row |
| `session_id` (or `conversation_hash`) | Yes | Conversation/session ID used to enforce leave-one-session-out for both references and user history |
| `user_id` (or `hashed_ip`) | Optional | Anonymized user ID for building cross-session history `H`; set to `null` / `""` to train with contrast alone |
| `prompt` | Yes | List of prior dialogue messages `x` |
| `completion` | Yes | Logged assistant response `y` to be re-scored and updated |
| `user_response` | Yes | User's real follow-up message `o+` (must be non-empty) |

> **Keep input row order fixed** if you want exact deterministic reproducibility: `train.py` draws `k = 3` length-matched cross-session reference messages (from a 64-candidate window, seed `1214`) and builds each row's cross-session history (up to 5 other sessions, capped at 100 tokens) once before training. For WildFeedback, cross-session `user_id` values are recovered by matching conversations back to WildChat as described in Appendix C (or left empty to train with contrast alone).

---

## 🚀 Training

Launch the main paper recipe (`effective batch size = 128`, `lr = 2e-6`, `2 epochs`, `k = 3`, cosine schedule with 5% warmup, 8-bit AdamW, BF16, gradient checkpointing, FlashAttention-2, `seed = 42`):

```bash
# 4 GPUs (per-device batch 4 × grad_accum 8 × 4 GPUs = 128)
torchrun --standalone --nproc_per_node=4 train.py \
  --model Qwen/Qwen3-4B \
  --data /path/to/interactions.jsonl \
  --output ./checkpoints/cosd-qwen3-4b

# 8 GPUs (per-device batch 4 × grad_accum 4 × 8 GPUs = 128)
torchrun --standalone --nproc_per_node=8 train.py \
  --model Qwen/Qwen3-8B \
  --data /path/to/interactions.jsonl \
  --output ./checkpoints/cosd-qwen3-8b
```

<details>
<summary>📐 <b>Implementation Notes & Hardware Requirements</b></summary>

- **GPU count constraint**: `train.py` keeps `per_device_train_batch_size = 4` and sets `gradient_accumulation_steps = 128 // (4 * WORLD_SIZE)` to preserve the exact effective batch size of `128`, so `4 * WORLD_SIZE` must divide `128` (i.e., `1, 2, 4, 8, 16, 32` GPUs).
- **Non-thinking chat template**: All branches render with `enable_thinking=False` to match the paper's training and evaluation protocol.
- **Truncation & loss masking**: Contexts are left-truncated at `2048` tokens, completions are right-truncated at `2048` tokens (with EOS appended), and the first `2` completion tokens are skipped in the loss, matching the official SDPO codebase.
- **Saved artifacts**: At the end of training, the full model weights, tokenizer, and `trainer_state.json` are saved directly into `--output`.

</details>

---

## 📝 Citation

If you find **CoSD** helpful in your research, please consider citing our paper:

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
