"""
任务3：使用 CosyVoice 零样本声音克隆，将中文优化稿约1000字合成为克隆语音 wav。
环境：D:\\anaconda\\envs\\whisper
模型：CosyVoice-300M（约 6G 显存可运行）
"""

import re
import sys
from pathlib import Path

import torch
import torchaudio
import whisper

PROJECT_DIR = Path(__file__).parent
COSYVOICE_DIR = PROJECT_DIR / "CosyVoice"
MODEL_DIR = COSYVOICE_DIR / "pretrained_models" / "CosyVoice-300M"
REF_AUDIO = PROJECT_DIR / "myvoice.wav"
CHINESE_MD = PROJECT_DIR / "llm_lecture1_chinese.md"
OUTPUT_WAV = PROJECT_DIR / "llm_course_clone_voice.wav"
TARGET_CHARS = 1000

sys.path.insert(0, str(COSYVOICE_DIR))
sys.path.insert(0, str(COSYVOICE_DIR / "third_party" / "Matcha-TTS"))

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402


def extract_chinese_text(md_path: Path, max_chars: int) -> str:
    """从中文 MD 中提取正文，截取约 max_chars 个汉字用于配音。"""
    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()
    lines = content.split("\n", 1)
    body = lines[1].strip() if len(lines) > 1 else content.strip()
    body = re.sub(r"\s+", "", body)
    return body[:max_chars]


def transcribe_ref_audio(audio_path: Path) -> str:
    """用 Whisper 识别参考音频内容，作为 CosyVoice 零样本 prompt 文本。"""
    import numpy as np

    waveform, sample_rate = torchaudio.load(str(audio_path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != 16000:
        waveform = torchaudio.transforms.Resample(sample_rate, 16000)(waveform)
    audio_np = waveform.squeeze().numpy().astype(np.float32)

    model = whisper.load_model("base", device="cuda" if torch.cuda.is_available() else "cpu")
    result = model.transcribe(audio_np, language="zh", fp16=torch.cuda.is_available())
    prompt = result["text"].strip()
    if not prompt:
        prompt = "你好，这是一段用于声音克隆的参考录音。"
        print("[警告] 参考音频识别为空，使用默认 prompt 文本")
    print(f"[参考音频] {prompt}")
    return prompt


def ensure_model():
    """若本地无模型则从 ModelScope 下载 CosyVoice-300M。"""
    if MODEL_DIR.exists() and any(MODEL_DIR.iterdir()):
        return
    print("[下载] 首次运行，正在下载 CosyVoice-300M 模型（约 1.2GB）...")
    from modelscope import snapshot_download

    snapshot_download("iic/CosyVoice-300M", local_dir=str(MODEL_DIR))
    print("[完成] 模型下载完成")


def main():
    if not REF_AUDIO.exists():
        raise FileNotFoundError(f"未找到参考音频: {REF_AUDIO}")
    if not CHINESE_MD.exists():
        raise FileNotFoundError(f"未找到中文稿: {CHINESE_MD}")

    ensure_model()
    tts_text = extract_chinese_text(CHINESE_MD, TARGET_CHARS)
    prompt_text = transcribe_ref_audio(REF_AUDIO)
    print(f"[文本] 配音长度: {len(tts_text)} 字")
    print(f"[预览] {tts_text[:80]}...")

    torch.cuda.empty_cache()
    cosyvoice = AutoModel(model_dir=str(MODEL_DIR))

    audio_segments = []
    for _, output in enumerate(
        cosyvoice.inference_zero_shot(
            tts_text,
            prompt_text,
            str(REF_AUDIO),
            stream=False,
        )
    ):
        audio_segments.append(output["tts_speech"])

    if not audio_segments:
        raise RuntimeError("CosyVoice 未生成任何音频片段")

    merged = torch.cat(audio_segments, dim=1)
    torchaudio.save(str(OUTPUT_WAV), merged, cosyvoice.sample_rate)
    print(f"[完成] 声音克隆输出: {OUTPUT_WAV}")


if __name__ == "__main__":
    main()
