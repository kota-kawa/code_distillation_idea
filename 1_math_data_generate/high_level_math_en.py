# File: generate_problems.py
# ---------------------------------------------------------------------
import os
from dotenv import load_dotenv
import re
import json
from json import JSONDecoder, JSONDecodeError
from getpass import getpass
from typing import List, Dict
from vllm import LLM, SamplingParams
import multiprocessing
from huggingface_hub import HfApi

# プロジェクトルートの .env を読み込む
load_dotenv()

# 環境変数から取得
hf_token = os.getenv("HF_TOKEN")
if hf_token is None:
    raise RuntimeError("HF_TOKEN が設定されていません。.env ファイルを確認してください。")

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
# ★★★ 2. vLLM クライアント初期化 ------------------------------------------------------------
MAX_LEN = 2048  # VRAM に合わせて適宜変更

def create_llm(model_name: str) -> LLM:
    """
    DeepSeek での CUDA-Graph OOM を回避し、必要なら Transformers 実装に
    自動フォールバックする。
    """
    base_kwargs = dict(
        model=model_name,
        trust_remote_code=True,
        tensor_parallel_size=1,
        dtype="auto",
        enforce_eager=True,
        max_model_len=MAX_LEN,
        gpu_memory_utilization=0.9,
    )
    try:
        return LLM(**base_kwargs)
    except RuntimeError as e:
        print(f"[Warn] eager モードでも初期化失敗: {e}\nTransformers バックエンドで再試行します...")
        return LLM(**base_kwargs, model_impl="transformers")

llm = create_llm("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B")
default_sampling = SamplingParams(temperature=0.9, max_tokens=2048)

# ---------------------------------------------------------------------
# ★★★ 3. 厳格フォーマットを示す Few-shot 付き System プロンプト
SYSTEM_PROMPT = r"""
You are a world-class mathematician and an AI question generation engineer. Please output **a pure JSON object with only one line** that strictly meets the following conditions according to the "topic", "difficulty", and "style" given by the user.

### JSON format (follow exactly this):
{"question":"Write question here…","answer":"Write answer here…"}

### Mandatory rules
1. Keys are **question** and **answer** only. No extra keys or comments.  
2. The object must be **single-line**. Line breaks must be escaped as `\n`.  
3. All backslashes in LaTeX must be double-escaped `\\`.  
4. Double quotes `"` must be escaped `\"`.  
5. The question must reflect the specified "topic", "difficulty", and "style" and be randomly chosen from many sub-fields such as analysis, algebra, topology, number theory, etc.  
6. Proof questions require rigorous, detailed proofs.  
7. Multiple-choice questions must include (A)–(E) options, the correct choice, and a short explanation.  
8. If the output violates any rule, fix it yourself and repeat until it is perfect.

### Examples
例1:{"question":"Let $X$ be …","answer":"…"}
…
"""

# ---------------------------------------------------------------------
# ★★★ 4. LLM 呼び出しロジック (vLLM chat API) ------------------------------------
def _generate_raw(prompt: str,
                  max_tokens: int = 2048,
                  temperature: float = 0.9) -> str:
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
# ★★★ 5. 再試行ロジック (デフォルト 5 回まで) ------------------------------------
def generate_text_with_retry(prompt: str,
                             retries: int = 5) -> Dict[str, str]:
    for attempt in range(1, retries + 1):
        raw = _generate_raw(prompt)
        try:
            return parse_json_only(raw)
        except ValueError as e:
            print(f"[Retry {attempt}/{retries}] JSON パース失敗: {e}")
            if attempt == retries:
                # ★★★ 追加/変更: 再試行上限に達しても例外を投げず None を返す
                print("⚠ 再試行上限 reached — skipping this prompt")
                return None

# ---------------------------------------------------------------------
# ★★★ 6. メイン処理 ----------------------------------------------------------
def main():
    # 生成するトピック・難易度・問題形式のリスト定義
    topics: List[str] = [
        "Analysis", "Algebra", "Geometry and Topology", "Probability and Statistics",
        "Number Theory", "Discrete Mathematics", "Calculus", "Applied Mathematics",
        "Homotopy Theory (Higher Dimensional Topology)",
        "Topological Field Theory (Bridge Between Physics and Mathematics)",
        "Non-commutative geometry", "Higher category theory (∞-category)",
        "Modular forms and automorphic forms",
        "Probabilistic analysis (random matrix theory)", "Gauge theory and mirror symmetry"
    ]
    difficulties: List[str] = [
        "Top-level master's level graduate school",
        "Top-level doctoral level graduate school",
        "Top-level research level of doctoral or higher graduate school"
    ]
    styles: List[str] = [
        "Proof questions", "Multiple choice questions", "Calculation questions",
        "Descriptive questions", "Fill-in-the-blank questions", "True or false questions",
        "Essay questions", "Application questions", "Implementation questions", "Case studies"
    ]

    variants_per_combo = 10  # 各組み合わせあたり生成数

    # ★★★ 追加/変更: 総件数を variants_per_combo で拡張 --------------------------
    total = len(topics) * len(difficulties) * len(styles) * variants_per_combo
    # ★★★ ここまで --------------------------------------------------------------

    os.makedirs("generated_problems", exist_ok=True)
    outfile = "generated_problems/generated_problems.json"

    with open(outfile, "w", encoding="utf-8") as f:
        f.write("[\n")

    n = 0
    for topic in topics:
        for diff in difficulties:
            for style in styles:
                # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 修正箇所 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
                # 各組合せにつき variants_per_combo 回生成する
                for variant_idx in range(variants_per_combo):
                    print(f"Generating ({variant_idx+1}/{variants_per_combo}): {topic} | {diff} | {style}")
                    user_prompt = (
                        f"Create 1 {style} in English for the topic '{topic}' "
                        f"at '{diff}'. Provide its solution."
                    )
                    qa = generate_text_with_retry(user_prompt)
                    if qa is None:
                        continue  # スキップ時は記録しない

                    record = {
                        "topic": topic,
                        "difficulty": diff,
                        "style": style,
                        "variant": variant_idx + 1,
                        "question": qa["question"],
                        "answer": qa["answer"]
                    }
                    n += 1

                    with open(outfile, "a", encoding="utf-8") as f:
                        json.dump(record, f, ensure_ascii=False, indent=2)
                        f.write(",\n" if n < total else "\n")
                # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 修正箇所 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    with open(outfile, "a", encoding="utf-8") as f:
        f.write("]\n")
    print(f"✔ 完了: {outfile} に {n} 件を書き込みました")

    try:
        print("Hugging Face Hub へのプッシュを開始します…")
        api = HfApi()
        api.create_repo(
            repo_id="kota-kawa/difficult_math_en_1",
            token=hf_token,
            repo_type="dataset",
            exist_ok=True,
            private=False
        )
        api.upload_file(
            path_or_fileobj=outfile,
            path_in_repo="difficult_math_en_1.json",
            repo_id="kota-kawa/difficult_math_en_1",
            token=hf_token,
            repo_type="dataset"
        )
        print("✔ 成功: Hugging Face Hub に JSON をアップロードしました")
    except Exception as e:
        print(f"✘ エラー: Hugging Face へのアップロードに失敗しました: {e}")

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    multiprocessing.freeze_support()
    main()
# ---------------------------------------------------------------------
