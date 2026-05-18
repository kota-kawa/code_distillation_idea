# File: generate_problems.py
# ---------------------------------------------------------------------
import os
import re
import json
from json import JSONDecoder, JSONDecodeError           
from getpass import getpass
from typing import List, Dict
from vllm import LLM, SamplingParams
import multiprocessing

# ---------------------------------------------------------------------
# ★★★ 0. <think>タグ除去ユーティリティ ---------------------------
def remove_think_tags(text: str) -> str:
    """<think>...</think> タグとその中身を削除する"""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

# ---------------------------------------------------------------------
# ★★★ 1. JSON 抽出: スタック式で安全に取り出す -------------------
def parse_json_only(text: str) -> Dict[str, str]:
    """最初に現れる JSON オブジェクトを厳密に抜き取り dict で返す"""
    text = text.strip()
    text = remove_think_tags(text)
    start = text.find('{')
    if start == -1:
        raise ValueError("JSON が見つかりません")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    snippet = text[start:i+1]
                    try:
                        return JSONDecoder().decode(snippet)
                    except JSONDecodeError as e:
                        raise ValueError(f"パース失敗: {e.msg}") from e
    raise ValueError("JSON の終了 '}' が見つかりません")
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# ★★★ 2. vLLM クライアント初期化 ------------------------------------------------------------
MAX_LEN = 32_768   # VRAM に合わせて適宜変更 (例: 4 GB GPU なら 4096)

def create_llm(model_name: str) -> LLM:
    """
    DeepSeek での CUDA‑Graph OOM を回避し、必要なら Transformers 実装に
    自動フォールバックする。
    """
    base_kwargs = dict(
        model=model_name,
        trust_remote_code=True,
        tensor_parallel_size=1,
        dtype="auto",              # ★ FP16/BF16 自動判定
        enforce_eager=True,
        max_model_len=MAX_LEN,     # ★ 131 072→32 768 に制限
        gpu_memory_utilization=0.85,
    )
    try:
        return LLM(**base_kwargs)
    except RuntimeError as e:
        print(f"[Warn] eager モードでも初期化失敗: {e}\n"
              "Transformers バックエンドで再試行します...")
        return LLM(**base_kwargs, model_impl="transformers")

llm = create_llm("deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
default_sampling = SamplingParams(temperature=0.4, max_tokens=1200)

# ---------------------------------------------------------------------
# ★★★ 3. 厳格フォーマットを示す Few‑shot 付き System プロンプト
SYSTEM_PROMPT = r"""
あなたは高度数学の問題を生成する AI アシスタントです。
**出力は次の条件を厳格に満たす 1 行の純粋な JSON オブジェクトのみ** とします。

### 形式 (必ずこの例のとおりに):
{"question":"Here is a sample $x = \\frac{1}{2}$ . Prove ...","answer":"Proof: ... $\\int_a^b f(x)\\,dx = 0$."}

**必須ルール**
1. `question` と `answer` の 2 キーのみ。余分なキー・テキスト禁止。
2. オブジェクトは **1 行完結**。改行コードは文字列内部に `\\n` としてエスケープする。
3. LaTeX の `\` はすべて `\\\\` と 2 重にエスケープする。
4. ダブルクォート `"` を含める場合は `\\"` とエスケープする。
5. オブジェクト外 (前後) に一切のコメント・空白・コードブロックを付けない。

**違反がある場合、出力を修正してルールを満たすまで繰り返し**。

問題例:
1: Consider the following third‑order ordinary differential equation ...
"""

# ---------------------------------------------------------------------
# ★★★ 4. LLM 呼び出しロジック (vLLM chat API) ------------------------------------
def _generate_raw(prompt: str,
                  max_tokens: int = 1200,
                  temperature: float = 0.4) -> str:
    convo = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": prompt},
    ]
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    outputs = llm.chat(convo, sampling_params=params, use_tqdm=False)
    if outputs:
        return outputs[0].outputs[0].text.strip()
    raise RuntimeError("vLLM からの応答がありません")

# ---------------------------------------------------------------------
# ★★★ 5. 再試行ロジック (デフォルト 5 回まで)
def generate_text_with_retry(prompt: str,
                             retries: int = 5) -> Dict[str, str]:
    for attempt in range(1, retries + 1):
        raw = _generate_raw(prompt)
        try:
            return parse_json_only(raw)
        except ValueError as e:
            print(f"[Retry {attempt}/{retries}] JSON パース失敗: {e}")
            if attempt == retries:
                raise RuntimeError("再試行上限に達しました") from e
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# ★★★ 6. メイン処理
def main():    
    # 生成するトピック・難易度・問題形式のリスト定義
    topics: List[str] = ["解析学", "代数学", "幾何学・位相幾何学", "確率・統計額", "数論", "離散数学",
     "微積分", "応用数学", "ホモトピー論（高次元の位相幾何）", "トポロジカル場の理論（物理と数学の橋渡し）",
    "非可換幾何", "高次圏論（∞-カテゴリ）", "モジュラー形式や保型形式", "確率論的解析（ランダム行列理論）", "ゲージ理論・ミラー対称性"]
    difficulties: List[str] = [
        "大学院修士レベル", "大学院博士レベル", "大学院博士以上の研究レベル"]
    styles: List[str] = [
    "証明問題",
    "多肢選択問題",
    "計算問題",
    "記述式問題",
    "穴埋め問題",
    "真偽問題",
    "論述問題",
    "応用問題",
    "実装問題",
    "ケーススタディ"
    ]
    variants_per_combo = 10 # 各組み合わせあたり生成数

    os.makedirs("generated_problems", exist_ok=True)
    outfile = "generated_problems/generated_problems.json"
    total = len(topics) * len(difficulties) * len(styles)

    with open(outfile, "w", encoding="utf-8") as f:
        f.write("[\n")

    n = 0
    for topic in topics:
        for diff in difficulties:
            for style in styles:
                user_prompt = (f"Create {variants_per_combo} {style}(s) in English "
                               f"for the topic '{topic}' at '{diff}'. Provide each with its solution.")
                print(f"Generating: {topic} | {diff} | {style}")
                qa = generate_text_with_retry(user_prompt)

                record = {
                    "topic": topic,
                    "difficulty": diff,
                    "style": style,
                    "question": qa["question"],
                    "answer": qa["answer"]
                }
                n += 1

                with open(outfile, "a", encoding="utf-8") as f:
                    json.dump(record, f, ensure_ascii=False, indent=2)
                    f.write(",\n" if n < total else "\n")

    with open(outfile, "a", encoding="utf-8") as f:
        f.write("]\n")
    print(f"✔ 完了: {outfile} に {n} 件を書き込みました")

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    multiprocessing.freeze_support()
    main()

