# ---------------------------------------------------------------------
# File: generate_problems.py
# ---------------------------------------------------------------------
import os
from dotenv import load_dotenv
import re
import json
from json import JSONDecoder, JSONDecodeError
from getpass import getpass
from typing import List, Dict, Optional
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
# 0. <think>タグ除去ユーティリティ
def remove_think_tags(text: str) -> str:
    """<think>...</think> タグとその中身を削除する"""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

# ---------------------------------------------------------------------
# 1. JSON 抽出: スタック式で安全に取り出す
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
# 2. vLLM クライアント初期化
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
# 3. Few‑shot System プロンプト
SYSTEM_PROMPT = r"""
You are a world-class mathematician and AI question generation engineer.
**Output ONLY ONE LINE of a strict JSON object with ONLY the key "question".**
DO NOT include "answer" or any other keys, explanations, or comments.

### JSON format (exactly this, one line only):
{"question":"Write question here…"}

### Mandatory rules
1. The ONLY key is "question".
2. Single-line only. Line breaks must be escaped as `\n`.
3. All backslashes in LaTeX must be double-escaped `\\`.
4. Double quotes `"` must be escaped as `\"`.
5. The question must reflect the specified "topic", "difficulty", and "style".
6. If you output anything invalid, FIX IT YOURSELF and re-output until it is perfect.
"""


"""
あなたは世界クラスの数学者であり、AI問題生成エンジニアです。
**キー「question」のみを含む厳密なJSONオブジェクトを1行のみ出力してください。**
「answer」やその他のキー、説明、コメントを含めないでください。

### JSON形式（この通り、1行のみ）:
{"question":"Write question here…"}

### 必須ルール
1. キーは「question」のみです。
2. 1行のみです。改行は`\n`でエスケープする必要があります。
3. LaTeXのすべてのバックスラッシュは`\\`で二重エスケープする必要があります。
4. 二重引用符`"`は`\"`でエスケープする必要があります。
5. 質問は指定された「トピック」、「難易度」、「スタイル」を反映する必要があります。
6. 出力結果に誤りがある場合は、ご自身で修正し、完璧になるまで再出力してください。
"""
# ---------------------------------------------------------------------
# 4. LLM 呼び出しロジック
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
# 5. 再試行ロジック
# ★★★ 追加/変更: question のみを期待し、検証も question のみ ---------
def generate_text_with_retry(prompt: str,
                             retries: int = 5) -> Optional[Dict[str, str]]:
    for attempt in range(1, retries + 1):
        raw = _generate_raw(prompt)
        try:
            obj = parse_json_only(raw)
            if "question" not in obj or len(obj) != 1:
                raise ValueError("JSON は question キーのみを含む必要があります。")
            return obj
        except ValueError as e:
            print(f"[Retry {attempt}/{retries}] JSON パース失敗: {e}")
            if attempt == retries:
                print("⚠ 再試行上限 reached — skip this prompt")
                return None

# ---------------------------------------------------------------------
# 6. メイン処理
def main():
    # 生成設定"Analysis",
    # 生成するトピック・難易度・問題形式のリスト定義

    topics: List[str] = [
        "Algebra", "Geometry and Topology", "Probability and Statistics",
        "Number Theory", "Discrete Mathematics", "Calculus", "Applied Mathematics",
        "Homotopy Theory (Higher Dimensional Topology)",
        "Topological Field Theory (Bridge Between Physics and Mathematics)",
        "Non-commutative geometry", "Higher category theory (∞-category)",
        "Modular forms and automorphic forms",
        "Probabilistic analysis (random matrix theory)", "Gauge theory and mirror symmetry"
    ]
    
    """
    「代数学」、「幾何学と位相幾何学」、「確率と統計学」、「数論」、「離散数学」、「微積分学」、「応用数学」、「ホモトピー理論（高次元位相幾何学）」

    「位相場の理論（物理学と数学の架け橋）」

    「非可換幾何学」、「高次圏理論（∞圏）」

    「モジュラー形式と保型形式」

    「確率解析（ランダム行列理論）」

    「ゲージ理論とミラー対称性」
    """
    
    """
    topics: List[str] = [
    # 解析学の主要分野
    "Analysis (Real, Complex, Functional)",
    # 現象モデリングの基礎
    "Differential Equations (ODE, PDE)",
    # 代数学の基礎であり応用範囲も広い
    "Linear Algebra",
    # 現代数学の中心分野の一つ
    "Algebraic Geometry",
    # 幾何学と物理学に不可欠
    "Differential Geometry",
    # 離散数学の中核
    "Combinatorics",
    # 数学全体の基礎
    "Mathematical Logic and Set Theory",
    # 対称性を記述する強力なツール
    "Representation Theory",
    # 時間変化するシステムの研究
    "Dynamical Systems and Chaos Theory",
    # コンピュータによる近似解法
    "Numerical Analysis",
    # 最適な解を見つけるための理論
    "Optimization",
    # 作用素環論。量子力学や場の理論に関連
    "Operator Algebras"
    ]"""
    
    difficulties: List[str] = [
        "Top-level master's level graduate school",
        "Top-level doctoral level graduate school",
        "Top-level research level of doctoral or higher graduate school"
    ]
    
    """
    「トップレベルの修士課程大学院」、「トップレベルの博士課程大学院」、「トップレベルの博士課程以上の大学院の研究レベル」
    """
    styles: List[str] = [
        "Proof questions", "Multiple choice questions", "Calculation questions",
        "Descriptive questions", "Fill-in-the-blank questions", "True or false questions",
        "Essay questions", "Application questions", "Implementation questions", "Case studies"
    ]
    
    """
    「証明問題」、「多肢選択問題」、「計算問題」、「記述問題」、「穴埋め問題」、「正誤問題」、「エッセイ問題」、「応用問題」、「実装問題」、「ケーススタディ」
    """
    
    #1つのセットの問題をいくつ生成するのかを決定
    variants_per_combo = 5

    total = len(topics) * len(difficulties) * len(styles) * variants_per_combo

    os.makedirs("generated_problems", exist_ok=True)
    outfile = "generated_problems/questions_only_en.json"
    
    # JSON 配列開始
    with open(outfile, "w", encoding="utf-8") as f:
        f.write("[\n")

    # ★★★ 追加/変更: "最後のカンマ" 問題を避けるため first_record フラグを導入
    first_record = True
    written = 0
    # ★★★ ここまで -------------------------------------------------------

    for topic in topics:
        for diff in difficulties:
            for style in styles:
                for idx in range(variants_per_combo):
                    print(f"Generating ({idx+1}/{variants_per_combo}): {topic} | {diff} | {style}")

                    user_prompt = (
                        f"Create 1 {style} in English for topic '{topic}' at '{diff}'. "
                        f"**Output ONLY the question**. DO NOT include the answer. "
                        f"Remember: the JSON must contain ONLY {{\"question\": \"...\"}}."
                    )

                    qa = generate_text_with_retry(user_prompt)
                    if not qa or "question" not in qa:
                        print(f"⚠ Invalid response, skipping: {qa}")
                        continue

                    record = {
                        "topic": topic,
                        "question": qa["question"]
                    }

                    with open(outfile, "a", encoding="utf-8") as f:
                        if not first_record:
                            f.write(",\n")
                        json.dump(record, f, ensure_ascii=False, indent=2)
                        first_record = False
                        written += 1

    with open(outfile, "a", encoding="utf-8") as f:
        f.write("\n]\n")

    print(f"✔ 完了: {outfile} に {written} 件の question を書き込みました")

    # Hugging Face Hub へのアップロード（省略可）
    """"
    try:
        api = HfApi()
        # ★★★ 追加/変更: repo とアップロード先ファイル名を質問専用に --------
        repo_id = "kota-kawa/difficult_math_en_questions_only"
        path_in_repo = "questions_only_en.json"
        # ★★★ ここまで -------------------------------------------------------

        api.create_repo(
            repo_id=repo_id,
            token=hf_token,
            repo_type="dataset",
            exist_ok=True,
            private=False
        )
        api.upload_file(
            path_or_fileobj=outfile,
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            token=hf_token,
            repo_type="dataset"
        )
        print("✔ 成功: Hugging Face Hub にアップロードしました")
    except Exception as e:
        print(f"✘ エラー: Hugging Face へのアップロードに失敗しました: {e}")
    """

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    multiprocessing.freeze_support()
    main()
