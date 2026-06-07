"""
任务1：使用 Whisper 模型提取斯坦福 LLM 课程第一讲音频的英文原文，生成 MD 文件。
"""

import whisper
import torch
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
AUDIO_FILE = PROJECT_DIR / "llm.mp4"
OUTPUT_FILE = PROJECT_DIR / "llm_lecture1_original.md"

torch.cuda.empty_cache()

# medium 模型在 6G 显存上较稳定；如需更高精度可改用 large-v3 并设置 fp16=False
model = whisper.load_model("medium", device="cuda")

result = model.transcribe(
    str(AUDIO_FILE),
    language="en",
    fp16=False,
    temperature=0.0,
    verbose=False,
)

original_text = result["text"]
md_content = f"""# 斯坦福LLM课程第一讲 - 原始英文文稿

{original_text}
"""

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(md_content)

print(f"✅ 英文转写完成，已生成 {OUTPUT_FILE.name}")
