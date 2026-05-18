# ===============================================================
# File: generate_problems.py
# ===============================================================
"""
LLM で生成した高度数学問題を
  1. 厳格 JSON (<json>…</json>) 形式で取得
  2. 失敗時は LLM に『自動で書式修正を要求』して再取得
  3. なおかつ最終手段として Problem/Solution から抽出
という三段構えで確実に保存するスクリプト。
"""

import os
import re
import json
from json import JSONDecodeError
from typing import Dict, List
from vllm import LLM, SamplingParams
import multiprocessing

# ------------------------------------------------------------------
# 1. JSON 抽出ユーティリティ
# ------------------------------------------------------------------
def _fix_backslashes(raw: str) -> str:
    """不正な単独バックスラッシュを '\\\\' へ置換して再パース可能にする"""
    return re.sub(r"\\(?![\"\\/bfnrtu])", r"\\\\", raw)

def _validate_qa(obj: Dict[str, str]) -> Dict[str, str]:
    """
    JSON から必須キー {question, answer} が抜けていないか確認し、
    ついでに両フィールドを str へ強制変換して前後空白を除去。
    """
    if not isinstance(obj, dict):
        raise ValueError("パース結果が dict ではありません")
    if "question" not in obj or "answer" not in obj:
        raise ValueError("'question' または 'answer' キーが見つかりません")
    return {
        "question": str(obj["question"]).strip(),
        "answer":   str(obj["answer"]).strip(),
    }

def _stack_json(text: str) -> Dict[str, str]:
    """スタック走査で最初の { ... } を厳密抽出 → dict"""
    start = text.find("{")
    if start == -1:
        raise ValueError("JSON 始端 '{' が見つかりません")

    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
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
                    snippet = text[start : i + 1]
                    try:
                        return _validate_qa(json.loads(snippet))
                    except JSONDecodeError:
                        return _validate_qa(json.loads(_fix_backslashes(snippet)))
    raise ValueError("JSON 終端 '}' が見つかりません")

def _problem_solution(text: str) -> Dict[str, str]:
    """**Problem:** … **Solution:** … フォールバック抽出"""

    # --- 日本語キーワードや書式揺れに対応し、より柔軟なマッチングを行う ---
    pattern = re.compile(
        r"(?is)"  # 大文字小文字を無視し、ドットが改行にもマッチするようにする
        r"^(?:[\s\S]*?)" # 先頭からキーワードまでを最短マッチで読み飛ばす
        r"(?:(?:\\*\\*|##|#)?\s*(?:problem|問題)[:：])" # Problemまたは問題
        r"\s*(.+?)\s*" # 問題文（最短マッチ）
        r"(?:(?:\\*\\*|##|#)?\s*(?:solution|answer|解答|解説)[:：])" # Solution, Answer, 解答, 解説
        r"\s*(.+)$", # 解答文（テキストの最後までマッチ）
    )
    m = pattern.search(text)
    if not m:
        raise ValueError("Problem/Solution 形式が検出できません")
    return _validate_qa({"question": m.group(1).strip(), "answer": m.group(2).strip()})

def parse_llm_output(text: str) -> Dict[str, str]:
    """
    LLM 出力から {question, answer} を抽出するメイン関数
    優先度: ```json``` → <json> → スタック走査 → Problem/Solution
    """
    # 1) ```json``` ブロック
    m = re.search(r"```json\s*([\s\S]+?)```", text, flags=re.I)
    if m:
        snippet = m.group(1).strip()
        try:
            return _validate_qa(json.loads(snippet))
        except JSONDecodeError:
            return _validate_qa(json.loads(_fix_backslashes(snippet)))

    # 2) <json> ... </json>
    m = re.search(r"<json>([\s\S]+?)</json>", text, flags=re.I)
    if m:
        snippet = m.group(1).strip()
        try:
            return _validate_qa(json.loads(snippet))
        except JSONDecodeError:
            return _validate_qa(json.loads(_fix_backslashes(snippet)))

    # 3) <think> 除去してスタック走査
    try:
        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I).strip()
        return _stack_json(cleaned)
    except Exception:
        pass

    # 4) **Problem:** / **Solution:**
    return _problem_solution(text)

# ------------------------------------------------------------------
# 2. vLLM クライアント
# ------------------------------------------------------------------
# ★★★ 追加/変更なし（依頼どおり vLLM 設定は据え置き）★★★

MAX_LEN = 2048
# 32Bの時には、2048

def create_llm(model_name: str) -> LLM:
    """
    DeepSeek‑R1 での初期化失敗を避ける:
      * enforce_eager=True (CUDA Graph 無効化)
      * dtype='auto' で BF16 重み維持
      * max_model_len を縮小
      * 失敗時は Transformers 実装へフォールバック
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
        print(f"[Warn] eager モードでも初期化失敗: {e}\n"
              "Transformers バックエンドで再試行します…")
        return LLM(**base_kwargs, model_impl="transformers")

llm = create_llm("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B")

sampling_params = SamplingParams(temperature=0.7, max_tokens=1200)

# ------------------------------------------------------------------
# 3. Few‑shot System プロンプト

# --- Few-shot 例を追加し、指示をより明確化 ---
SYSTEM_PROMPT = r"""
あなたは与えられた数学の問題を参考に、新しい高度な数学の問題を生成するAIアシスタントです。

【出力形式の厳守ルール】
1. まず、思考プロセスを `<think>` タグ内に記述します。どのような問題を作成するか、元の問題のどの要素を利用するかなどを自由に記述してください。
2. 次に、生成した問題をJSON形式で `<json>` タグ内に記述します。
3. JSONオブジェクトは `{"question": "...", "answer": "..."}` というキーを持つ必要があります。
4. JSONは必ず1行で記述してください。改行は含めないでください。
5. LaTeXのバックスラッシュ `\` は `\\` とエスケープしてください。引用符 `"` は `\"` とエスケープしてください。
6. `<json>` タグの外には、思考プロセスや挨拶など、余計なテキストを一切含めないでください。

【出力例】
<think>
ユーザーから与えられた問題は、整数論に関するフェルマーの小定理の応用問題だ。類似の問題として、オイラーのトーシェント関数と定理を利用する問題を生成しよう。素数pを2つの素数の積nに一般化し、剰余計算の難易度を少し上げる。
</think><json>{"question": "整数 $n = pq$（$p, q$ は異なる素数）について、$a$ が $n$ と互いに素であるとき、$a^{\\phi(n)} \\equiv 1 \\pmod{n}$ が成り立つことをオイラーの定理という。$13^{2025}$ を $187$ で割った余りを求めよ。", "answer": "$13^{2025} = 13^{10 \\times 202 + 5} = (13^{10})^{202} \\cdot 13^5 \\pmod{187}$。$187 = 11 \\times 17$ であり、オイラーの定理より $\\phi(187) = (11-1)(17-1) = 10 \\times 16 = 160$。よって $13^{160} \\equiv 1 \\pmod{187}$。$2025 = 160 \\times 12 + 105$ なので、$13^{2025} \\equiv 13^{105} \\pmod{187}$。計算を続けると、最終的な答えは $132$ となる。"}</json>

もしルールに違反した場合は、自己修正して上記の形式で再出力してください。
"""

# ------------------------------------------------------------------
# 4. LLM 呼び出し
# ------------------------------------------------------------------
def _chat(user_prompt: str, model_name: str = None) -> str:
    """LLM へ 1shot 投げて content を返す via vLLM chat API"""
    conversation = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]
    outputs = llm.chat(conversation, sampling_params=sampling_params, use_tqdm=False)
    if outputs:
        return outputs[0].outputs[0].text.strip()
    raise RuntimeError("No response from vLLM")

# ------------------------------------------------------------------
# 5. フォーマット自動修正付き生成
# ------------------------------------------------------------------
def generate_with_repair(prompt: str, max_rounds: int = 4) -> Dict[str, str]:
    """
    1st TRY: 通常生成 → パース成功で終了
    FAIL   : その出力を LLM に「フォーマット修正依頼」して再生成
    これを最大 max_rounds 回まで繰り返す
    """
    raw = _chat(prompt)
    for round_idx in range(1, max_rounds + 1):
        try:
            return parse_llm_output(raw)
        except Exception as e:
            print(f"[Round {round_idx}] 抽出失敗: {e}")
            # --- 修正: 修正依頼プロンプトをより具体的に ---
            fix_prompt = (
                "下記の出力はルール違反です。"
                "必ず <think>...</think><json>{\"question\":\"...\",\"answer\":\"...\"}</json> の形式で、JSONを1行で出力してください。\n"
                "-----\n"
                f"{raw}\n"
                "-----"
            )
            raw = _chat(fix_prompt)
   
    # --- 最終エラー時に、失敗した生の出力をエラーメッセージに含める ---
    raise RuntimeError(f"フォーマット修正を試みましたが取得に失敗しました。最後の出力:\n{raw}")
    # --- ここまで ---

# ------------------------------------------------------------------
# 6. メイン処理
# ------------------------------------------------------------------
def main() -> None:
    in_file  = "HARDMath_small.json"
    out_dir  = "generated_similar_problems"
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "generated_similar_problems.json")

    with open(in_file, encoding="utf-8") as f:
        seed: Dict[str, Dict[str, str]] = json.load(f)

    records: List[Dict[str, str]] = []

    for idx, (qid, item) in enumerate(seed.items(), 1):
        print(f"### ({idx}/{len(seed)}) id={qid}")
        base_prompt = (
            "与えられた問題："
            f"""{{"question":"{item.get('question','')}", "answer":"{item.get('solution','')}"}}"""
        )
        print(base_prompt)
        try:
            qa = generate_with_repair(base_prompt)
            record = {"orig_id": qid, "question": qa["question"], "answer": qa["answer"]}
            records.append(record)
        except Exception as e:
            print(f"[ERROR] id={qid} 生成失敗: {e}")

    # --- 一括書き込み ---
    with open(out_file, "w", encoding="utf-8") as f_out:
        json.dump(records, f_out, ensure_ascii=False, indent=2)

    print(f"\n✔ 生成完了: {len(records)} 件保存 （{out_file}）")

# ------------------------------------------------------------------
if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    multiprocessing.freeze_support()
    main()
# ------------------------------------------------------------------