# 🎙️ LLM 课程语音克隆项目

使用 **Whisper + 大语言模型 + CosyVoice** 实现全流程自动化：将英文 LLM 课程视频转写、翻译为中文讲课稿，并用你的声音克隆生成中文配音。

---

## 📁 项目结构

```
.
├── 1.py                          # 任务1：Whisper 英文音频转写
├── 2.py                          # 任务2：LLM 翻译 + 课程风格优化
├── 3.py                          # 任务3：CosyVoice 零样本声音克隆
├── myvoice.wav                   # 你的参考音频（需自备，用于克隆音色）
├── llm.mp4                       # 输入的英文课程视频/音频（需自备）
├── llm_lecture1_original.md      # 输出的原始英文文稿
├── llm_lecture1_chinese.md      # 输出的中文优化配音稿
├── llm_course_clone_voice.wav   # 最终克隆语音输出
├── CosyVoice/                    # CosyVoice 仓库（首次运行自动下载模型）
└── ffmpeg-8.1-essentials_build/  # ffmpeg 工具（如需处理音视频）
```

---

## 🚀 快速开始

### 1. 环境准备

- Python 3.10+
- NVIDIA GPU（建议 6G+ 显存）
- CUDA 环境

```bash
# 创建 conda 环境（推荐）
conda create -n cosyvoice python=3.10
conda activate cosyvoice

# 安装核心依赖
pip install openai-whisper torch torchaudio
pip install openai python-dotenv
pip install modelscope
```

### 2. 配置 API 密钥

在项目根目录创建 `.env` 文件：

```env
LLM_API_KEY=your_api_key_here
LLM_API_BASE=https://api.openai.com/v1
LLM_MODEL=gpt-4o
```

### 3. 准备输入文件

- 将你的声音参考音频放入 `myvoice.wav`（建议 10~30 秒清晰人声）
- 将英文课程视频放入 `llm.mp4`

### 4. 按顺序运行

```bash
# 步骤1：提取英文原文
python 1.py

# 步骤2：翻译为中文讲课稿
python 2.py

# 步骤3：声音克隆生成配音
python 3.py
```

---

## 🛠️ 各模块说明

### 1.py — Whisper 英文转写

- 使用 `whisper medium` 模型在 CUDA 上运行
- 将 `llm.mp4` 转写为 `llm_lecture1_original.md`
- 如需更高精度可改用 `large-v3`（需更大显存）

### 2.py — LLM 翻译优化

- 读取 Whisper 生成的英文 MD
- 按句子边界智能分段（每段约 2500 字符）
- 调用 LLM API 翻译为**适合配音朗读**的中文讲课稿
- 保留讲师语气，专业术语准确

### 3.py — CosyVoice 声音克隆

- 使用 **CosyVoice-300M** 模型（零样本克隆）
- 自动从 `llm_lecture1_chinese.md` 截取约 1000 字用于配音
- 用 Whisper 识别 `myvoice.wav` 内容作为 prompt 文本
- 输出 `llm_course_clone_voice.wav`

---

## ⚙️ 技术栈

| 模块 | 技术 |
|------|------|
| 语音识别 | OpenAI Whisper |
| 文本翻译 | OpenAI API / 兼容接口 |
| 语音合成 | CosyVoice-300M（零样本克隆） |
| 深度学习框架 | PyTorch |

---

## 💡 注意事项

1. **显存要求**：Whisper medium + CosyVoice-300M 在 6G 显存上可稳定运行
2. **参考音频**：`myvoice.wav` 质量直接影响克隆效果，建议使用安静环境下的清晰人声
3. **模型下载**：首次运行 `3.py` 会自动从 ModelScope 下载 CosyVoice-300M（约 1.2GB）
4. **长文本处理**：若配音文本过长，CosyVoice 会自动分段合成后拼接

---

## 📄 许可证

本项目仅供学习和研究使用。
