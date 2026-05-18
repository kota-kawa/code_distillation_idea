# ---------------------------------------------------------------------
# File: generate_problems.py
# ---------------------------------------------------------------------
"""
HARDMath_small.json が {"0": {...}, "1": {...}, ...} のような辞書形式で、
各 value の "question" を LLM に投げる。
LLM 出力は必ず
  <think> ... </think>
  最終回答のみ
の2部構成を強制し、抽出できない場合は自動で再フォーマット要求を行う。

results には
  id, question(元JSONそのまま), thought(<think>含む), answer, ならびに
  q_tokens, t_tokens, a_tokens, total_tokens
を出力する。
"""

import os
import json
import re
import multiprocessing
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from huggingface_hub import HfApi   # Hugging Face 連携

# ---------------------------------------------------------------------
# 定数
PROBLEMS_JSON    = "Difficult_Math_Data2.json"
QA_OUTPUT_JSON   = "answer_data.json"            # 出力ファイル
HF_REPO_ID       = "kota-kawa/difficult_math_en_answers"  # プッシュ先リポジトリ
MODEL_NAME       = "Qwen/Qwen3-32B"
#deepseek-ai/DeepSeek-R1-Distill-Qwen-32B
# ★★★ 最大コンテキスト長を拡大 ★★★
MAX_LEN          = 16384   # 旧 2048 → 4096 に拡大
REPAIR_MAX_RETRY = 3      # <think> 欠落時の再フォーマット最大試行回数

# ---------------------------------------------------------------------
# 環境変数
load_dotenv()
hf_token = os.getenv("HF_TOKEN")
if hf_token is None:
    raise RuntimeError("HF_TOKEN が設定されていません。.env ファイルを確認してください。")

# ---------------------------------------------------------------------
# vLLM 初期化
def create_llm(model_name: str) -> LLM:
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
        print(f"[Warn] eager モードで初期化失敗: {e}\nTransformers バックエンドで再試行します…")
        return LLM(**base_kwargs, model_impl="transformers")

llm = create_llm(MODEL_NAME)

# ---------------------------------------------------------------------
# トークナイザー & トークンカウント
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=hf_token)
except TypeError:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_auth_token=hf_token)

def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))

# ---------------------------------------------------------------------
# プロンプト（厳格 2 部構成を強制）
SYSTEM_PROMPT = r"""
You are a world-class mathematician.

▼ Strict output rules
1. Output must consist of exactly two parts:
   (A) One <think> … </think> block
   (B) One line *immediately* after </think> that contains **only** the final answer.
2. Never write anything outside the two parts (no greetings, no Markdown, no JSON).

▼ Inside <think> you MUST use all five sections *in order*:
<think>
[UNDERSTAND]   Restate the problem, list all given assumptions, define symbols.
[PLAN]         Outline the strategy, cite theorems or lemmas to be used.
[DERIVATION]   Execute step-by-step calculations or proofs with full detail.
[VERIFY]       Perform at least two independent checks:
                 • Substitute the result back into the original statement.
                 • Test a limiting / special case or dimensional analysis.
[REFLECT]      Critically review the entire reasoning.
               └── If any contradiction or miscalculation is found,
                   restart the necessary parts **within this block** and
                   keep only the corrected derivation before proceeding.
</think>
<final answer here (formula, number, etc.)>

▼ Style & constraints
* Use plain text only (no Markdown symbols like “**” or “`”).
* Do NOT repeat the question outside [UNDERSTAND].
* Do NOT include explanations after </think>.


If you understand these rules, follow them exactly for every question.
""".strip()


"""
あなたは世界クラスの数学者です。

▼ 厳格な出力ルール
1. 出力は必ず2つの部分から構成されます。
(A) 1つの <think> … </think> ブロック
(B) </think> の直後に、**最終解のみ**を含む1行。
2. この2つの部分以外には何も記述しないでください（挨拶、Markdown、JSONは不可）。

▼ <think> 内では、5つのセクションすべてを*順番に*使用してください。
<think>
[理解] 問題を言い換え、与えられた仮定をすべて列挙し、記号を定義します。
[計画] 戦略の概要を示し、使用する定理または補題を引用します。
[導出] ステップごとの計算または証明を詳細に実行します。
[検証] 少なくとも2つの独立したチェックを実行します。
• 結果を元のステートメントに代入します。
• 極限解析/特殊ケース解析または次元解析をテストします。
[考察] 推論全体を批判的に見直してください。
└── 矛盾や計算ミスが見つかった場合は、
**このブロック内**で必要な部分をやり直し、
修正された導出のみを残してから先に進んでください。
</think>
<ここに最終解答（式、数値など）>

▼ スタイルと制約
* プレーンテキストのみを使用してください（「**」や「`」などのMarkdown記号は使用しないでください）。
* [理解] の外側で質問を繰り返さないでください。
* </think> の後に説明を含めないでください。

これらのルールを理解している場合は、すべての質問に対して厳密に従ってください。
"""

REPAIR_PROMPT_TMPL = r"""
The text you just produced does NOT follow the required format.

Rewrite it EXACTLY as specified below.  
• Do not add introductions, Markdown, JSON, or bullet lists.  
• Keep everything inside <think> except the single‑line final answer.

=== Original output ===
{raw}

=== Required format ===
<think>
[UNDERSTAND] ...        # Restate problem & assumptions
[PLAN] ...              # Outline strategy / theorems
[DERIVATION] ...        # Step-by-step calculations or proof
[VERIFY] ...            # At least two checks (substitution, limits, etc.)
[REFLECT] ...           # Review; if errors found, FIX THEM here
</think>
<final answer only (formula, numbers, etc.)>

Rules recap:
1. Exactly one <think> … </think> block + one final‑answer line.
2. No explanations after </think>.
3. Use plain text only.
4. Do NOT repeat the question outside [UNDERSTAND].
5. If a mistake is discovered in [REFLECT], correct the derivation **within this block** before finishing.
""".strip()

"""
出力したテキストは、必要な形式に従っていません。

以下の指定通りに書き直してください。
• 導入、Markdown、JSON、箇条書きを追加しないでください。
• 1行の最終解答以外はすべて<think>内に記述してください。

=== 元の出力 ===
{raw}

=== 必要な形式 ===
<think>
[UNDERSTAND] … # 問題と仮定を改めて述べてください。
[PLAN] … # 戦略／定理の概要を説明してください。
[DELIVIATION] … # 段階的な計算または証明を説明してください。
[VERIFY] … # 少なくとも2つの確認事項（代入、極限など）を説明してください。
[REFLECT] … # 確認し、誤りが見つかった場合はここで修正してください。
</think>
<最終解答のみ（数式、数値など）>

ルールの要約：
1. <think> … </think>ブロックを1つだけ記述し、最終解答を1行記述してください。
2. </think>の後には説明を記述しないでください。
3. プレーンテキストのみを使用してください。
4. [UNDERSTAND] の外で質問を繰り返さないでください。
5. [REFLECT] で間違いが見つかった場合は、**このブロック内** で導出を修正してから終了してください。
"""

default_sampling = SamplingParams(
    temperature=0.2,
    max_tokens=4096,
    repetition_penalty=1.2,
)

repair_sampling = SamplingParams(
    temperature=0.1,
    max_tokens=4096,
    repetition_penalty=1.2,
)

# ---------------------------------------------------------------------
def chat_once(system_prompt: str, user_prompt: str, sampling: SamplingParams) -> str:
    convo = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]
    outputs = llm.chat(
    convo,
    sampling_params=sampling,
    use_tqdm=False,
    chat_template_kwargs={"enable_thinking": True}
    )
    if outputs:
        return outputs[0].outputs[0].text.strip()
    raise RuntimeError("vLLM からの応答がありません")

def generate_raw_answer(question: str) -> str:
    return chat_once(SYSTEM_PROMPT, f"Question:\n{question}", default_sampling)

def repair_to_required_format(raw: str) -> str:
    return chat_once(SYSTEM_PROMPT, REPAIR_PROMPT_TMPL.format(raw=raw), repair_sampling)

# ---------------------------------------------------------------------
# 厳密抽出：<think> ... </think>
THINK_PATTERN = re.compile(
    r"(<\s*think\s*>.*?<\s*/\s*think\s*>)",
    flags=re.IGNORECASE | re.DOTALL,
)

def extract_thought_and_answer(raw: str) -> Tuple[str, str]:
    """
    <think>…</think> を thought（タグ込み）として抜き、直後のテキストを answer として返す。
    見つからなければ thought="", answer=raw とする。
    """
    m = THINK_PATTERN.search(raw)
    if not m:
        return "", raw.strip()
    thought = m.group(1).strip()
    answer = raw[m.end(1):].strip()
    return thought, answer

def ensure_thought_and_answer(raw: str) -> Tuple[str, str, str]:
    """
    <think>…</think> が無い／欠けている場合、自動リペアを最大 REPAIR_MAX_RETRY 回実行。
    戻り値: (final_raw, thought, answer)
    """
    cur_raw = raw
    for _ in range(REPAIR_MAX_RETRY + 1):
        thought, answer = extract_thought_and_answer(cur_raw)
        if thought and answer:
            return cur_raw, thought, answer
        cur_raw = repair_to_required_format(cur_raw)

    # フォールバック
    lines = [ln for ln in cur_raw.strip().splitlines() if ln.strip()]
    if len(lines) >= 2:
        answer_line   = lines[-1]
        thought_body  = "\n".join(lines[:-1])
        thought_fallback = f"<think>\n{thought_body}\n</think>"
        return cur_raw, thought_fallback, answer_line
    else:
        return cur_raw, f"<think>\n{cur_raw}\n</think>", ""

# ---------------------------------------------------------------------
def load_questions_from_hardmath_json(path: str) -> List[Dict[str, Any]]:
    """
    {"0": {"question": "..."}, "1": {...}, ...} → [{"id": "0", "question": "..."}]
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    problems: List[Dict[str, Any]] = []
    if isinstance(data, dict):
        def _key_sort(k: str):
            return int(k) if k.isdigit() else k
        for k in sorted(data.keys(), key=_key_sort):
            v = data[k]
            if isinstance(v, dict):
                q = v.get("question", "")
                if isinstance(q, str) and q.strip():
                    problems.append({"id": k, "question": q})
                else:
                    print(f"[Warn] key={k}: 'question' が空、または存在しないためスキップ")
            else:
                if isinstance(v, str) and v.strip():
                    problems.append({"id": k, "question": v})
                else:
                    print(f"[Warn] key={k}: 想定外の型({type(v)})をスキップ")
    elif isinstance(data, list):
        for i, v in enumerate(data):
            if isinstance(v, dict):
                q = v.get("question", "")
                if isinstance(q, str) and q.strip():
                    problems.append({"id": str(i), "question": q})
            elif isinstance(v, str):
                problems.append({"id": str(i), "question": v})
    else:
        raise ValueError("HARDMath_small.json のトップレベルが dict/list 以外です。")

    return problems

# ---------------------------------------------------------------------
def main():
    problems = load_questions_from_hardmath_json(PROBLEMS_JSON)

    # 出力ファイルを逐次書き込み用に初期化
    with open(QA_OUTPUT_JSON, "w", encoding="utf-8") as f:
        f.write("[\n")
    items_written = 0

    for item in problems:
        qid      = item["id"]
        question = item["question"]
        print(f"[{qid}] 生成中...")

        raw = generate_raw_answer(question)
        print(raw)
        final_raw, thought, answer = ensure_thought_and_answer(raw)

        q_tokens = count_tokens(question)
        t_tokens = count_tokens(thought)
        a_tokens = count_tokens(answer)
        total_tokens = q_tokens + t_tokens + a_tokens

        record = {
            "id":           qid,
            "question":     question,
            "thought":      thought,
            "answer":       answer,
            "total_tokens": total_tokens
        }

        # レコードを逐次追記
        with open(QA_OUTPUT_JSON, "a", encoding="utf-8") as f:
            if items_written > 0:
                f.write(",\n")
            json.dump(record, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        items_written += 1

        print(f"[{qid}] ✅ 完了 (累計 {items_written})")

    # JSON 配列を閉じる
    with open(QA_OUTPUT_JSON, "a", encoding="utf-8") as f:
        f.write("\n]\n")

    print(f"✔ 全 {items_written} 件を書き込みました -> {QA_OUTPUT_JSON}")
    
    """
    # Hugging Face Hub へ push
    try:
        print("Hugging Face Hub へのプッシュを開始します…")
        api = HfApi()
        api.create_repo(
            repo_id=HF_REPO_ID,
            token=hf_token,
            repo_type="dataset",
            exist_ok=True,
            private=False
        )
        api.upload_file(
            path_or_fileobj=QA_OUTPUT_JSON,
            path_in_repo=os.path.basename(QA_OUTPUT_JSON),
            repo_id=HF_REPO_ID,
            token=hf_token,
            repo_type="dataset"
        )
        print("✔ 成功: Hugging Face Hub に JSON をアップロードしました")
    except Exception as e:
        print(f"✘ エラー: Hugging Face へのアップロードに失敗しました: {e}")"""

# ---------------------------------------------------------------------
if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    multiprocessing.freeze_support()
    main()
# ---------------------------------------------------------------------
