"""
任务2：调用 LLM API 将 Whisper 英文转写稿翻译为中文，并进行课程风格优化。
支持长文本分段翻译，避免 API 输出截断。
"""

from openai import OpenAI
from dotenv import load_dotenv
import os
import re

load_dotenv()

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_API_BASE"),
)

CHUNK_SIZE = 2500  # 每段英文字符数，防止单次输出过长被截断


def read_english_text(path: str) -> str:
    """读取 Whisper 生成的英文 MD，去掉标题行。"""
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    lines = content.split("\n", 1)
    return lines[1].strip() if len(lines) > 1 else content.strip()


def split_text(text: str, chunk_size: int) -> list[str]:
    """按句子边界分段，尽量保持语义完整。"""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= chunk_size:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def translate_chunk(english: str, part_idx: int, total: int) -> str:
    """翻译并优化单个分段。"""
    prompt = f"""你是一名 AI 学术翻译专家，专门翻译斯坦福大学 LLM 课程内容。
请将下面英文翻译成流畅、专业、适合配音的中文讲课稿（第 {part_idx}/{total} 段）：
1. 保持讲师讲解的自然语气
2. 专业术语准确（LLM、transformer、token、embedding、attention 等）
3. 句子通顺，适合直接朗读配音
4. 只输出中文正文，不要 Markdown 标题，不要解释

英文原文：
{english}
"""
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=4096,
    )
    return response.choices[0].message.content.strip()


def main():
    english_text = read_english_text("llm_lecture1_original.md")
    chunks = split_text(english_text, CHUNK_SIZE)
    print(f"⏳ 共 {len(chunks)} 段，开始翻译...")

    chinese_parts = []
    for i, chunk in enumerate(chunks, 1):
        print(f"  正在翻译第 {i}/{len(chunks)} 段...")
        chinese_parts.append(translate_chunk(chunk, i, len(chunks)))

    chinese_text = "\n\n".join(chinese_parts)
    md_content = f"""# 斯坦福LLM课程第一讲 - 中文优化配音稿

{chinese_text}
"""
    with open("llm_lecture1_chinese.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"✅ 翻译完成，共 {len(chinese_text)} 字，已保存 llm_lecture1_chinese.md")


if __name__ == "__main__":
    main()
