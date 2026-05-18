#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import time
import re
import argparse
from typing import Any, Dict, List, Optional, Tuple

# ★★★ 追加/変更: vLLM + Transformers を使用（APIは不使用） ------------------------------
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
# ★★★ ここまで -----------------------------------------------------------------------

# -----------------------------------------------------------------------------------------------
# ハイパーパラメータ（ご指定値に合わせる）
# temperature=0.2, max_tokens=4096, repetition_penalty=1.2, MAX_LEN=16384, REPAIR_MAX_RETRY=3
TEMPERATURE: float = 0.2
MAX_TOKENS: int = 4096
REPETITION_PENALTY: float = 1.2
MAX_LEN: int = 16384
REPAIR_MAX_RETRY: int = 3  # 修復プロンプト最大試行回数
# -----------------------------------------------------------------------------------------------

# -----------------------------------------------------------------------------------------------
# ラベル正規化（"good" / "bad" を頑健に抽出）
GOOD_RE = re.compile(r"\bgood\b", re.IGNORECASE)
BAD_RE  = re.compile(r"\bbad\b",  re.IGNORECASE)

# ★★★ 追加/変更: ```json ... ``` などのコードフェンスを剥がすユーティリティ -------------------
CODEFENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.IGNORECASE | re.DOTALL
)

def strip_code_fences(txt: str) -> str:
    """
    ```json ...``` や ``` ... ``` で囲まれたブロックなら中身だけ返す。
    それ以外は元の文字列を返す。
    """
    m = CODEFENCE_RE.match(txt)
    return m.group(1) if m else txt
# ★★★ ここまで ---------------------------------------------------------------------------------

def normalize_label(raw: str) -> Optional[str]:
    """
    LLM 応答文字列から 'good' or 'bad' を抽出（大文字・小文字・句読点・JSON も考慮）。
    見つからなければ None を返す。
    """
    if raw is None:
        return None

    txt = raw.strip()

    # ★★★ 追加/変更: コードフェンスを剥がしてから JSON パース ---------------------------------
    txt_for_json = strip_code_fences(txt)
    # -------------------------------------------------------------------------------------------

    # 1) JSON で返ってきた場合を処理（例: {"label":"good"}）
    try:
        data = json.loads(txt_for_json)
        if isinstance(data, dict):
            # {"label":"good"} を最優先
            if "label" in data and isinstance(data["label"], str):
                lab = data["label"].strip().lower()
                if lab in ("good", "bad"):
                    return lab
            # {"result":"good"} のようなキー名が違うケースも吸収
            for v in data.values():
                if isinstance(v, str):
                    vv = v.strip().lower()
                    if vv in ("good", "bad"):
                        return vv
    except Exception:
        pass

    # 2) 先頭語が good/bad の場合（最も信頼）
    m = re.match(r"^\s*([A-Za-z]+)", txt)
    if m:
        first = m.group(1).lower()
        if first in ("good", "bad"):
            return first

    # 3) プレーンテキスト中に good/bad が含まれている場合
    has_good = GOOD_RE.search(txt) is not None
    has_bad  = BAD_RE.search(txt)  is not None

    if has_good and not has_bad:
        return "good"
    if has_bad and not has_good:
        return "bad"
    if has_good and has_bad:
        gpos = GOOD_RE.search(txt).start()
        bpos = BAD_RE.search(txt).start()
        return "good" if gpos < bpos else "bad"

    return None
# -----------------------------------------------------------------------------------------------

# -----------------------------------------------------------------------------------------------
# LLM への問い合わせを "GOOD/BAD だけ返させる" よう厳密化

# ★★★ 追加/変更: 先頭1語で必ず "GOOD" or "BAD" を返させる強制プロンプト + few-shot -----------
SYSTEM_PROMPT = (
    "You are a STRICT binary classifier of question quality.\n"
    "Return EXACTLY ONE WORD and NOTHING ELSE.\n"
    "Output MUST be either 'GOOD' or 'BAD' (UPPERCASE, no punctuation, no quotes, no newline).\n"
    "If you add any other text, that is an error.\n"
)

FEW_SHOT_MESSAGES: List[Dict[str, str]] = [
    {"role": "user", "content": "Is 17 a prime number?"},
    {"role": "assistant", "content": "GOOD"},
    {"role": "user", "content": "asdfghjkl"},
    {"role": "assistant", "content": "BAD"},
    {"role": "user", "content": "Prove that every compact subset of R is closed."},
    {"role": "assistant", "content": "GOOD"},
]
# ★★★ ここまで ---------------------------------------------------------------------------------

def _build_messages(question: str) -> List[Dict[str, str]]:
    """
    few-shot を含めた堅牢なメッセージ列を構築。
    """
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(FEW_SHOT_MESSAGES)
    messages.append({
        "role": "user",
        # ★★★ 追加/変更: 出力位置を明示し、先頭1語のみを促す ------------------------------------
        "content": (
            "Classify the following QUESTION as GOOD or BAD.\n"
            "Answer with ONLY ONE WORD (GOOD or BAD) and nothing else.\n"
            "QUESTION:\n"
            f"{question}\n"
            "OUTPUT:"
        )
        # ---------------------------------------------------------------------------------------
    })
    return messages

# ★★★ 追加/変更: フォールバック用「修復プロンプト」 ----------------------------------------------
REPAIR_SYSTEM_PROMPT = (
    "You MUST return exactly one token: GOOD or BAD. No other text. No newline."
)

def _build_repair_messages(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
        {"role": "user",
         "content": (
            "Return ONLY 'GOOD' or 'BAD' (uppercase). No explanation.\n"
            f"QUESTION:\n{question}\n"
            "OUTPUT:"
         )},
    ]
# ★★★ ここまで ---------------------------------------------------------------------------------

# ★★★ 追加/変更: vLLM 用のメッセージ→プロンプト変換ユーティリティ ---------------------------
def _messages_to_prompt(messages: List[Dict[str, str]], tokenizer: AutoTokenizer) -> str:
    """
    Transformers の chat template が利用可能なら apply_chat_template を使用。
    ない場合は簡易テンプレートにフォールバック。
    """
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
    except Exception:
        parts: List[str] = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if role == "system":
                parts.append(f"[SYSTEM]\n{content}")
            elif role == "user":
                parts.append(f"[USER]\n{content}")
            elif role == "assistant":
                parts.append(f"[ASSISTANT]\n{content}")
            else:
                parts.append(f"[{role.upper()}]\n{content}")
        parts.append("[ASSISTANT]\n")
        return "\n\n".join(parts)
# ★★★ ここまで ---------------------------------------------------------------------------------

# ★★★ 追加/変更: vLLM で 1 回生成を実行するヘルパー --------------------------------------------
def _vllm_generate_once(
    llm: LLM,
    tokenizer: AutoTokenizer,
    messages: List[Dict[str, str]],
    stop: Optional[List[str]] = None
) -> str:
    """
    vLLM で単一プロンプトを生成し、テキストを返す。
    """
    prompt = _messages_to_prompt(messages, tokenizer)
    sampling = SamplingParams(
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        top_p=1.0,
        repetition_penalty=REPETITION_PENALTY,
        stop=stop or ["\n"]
    )
    outs = llm.generate([prompt], sampling)
    if not outs or not outs[0].outputs:
        return ""
    return (outs[0].outputs[0].text or "").strip()
# ★★★ ここまで ---------------------------------------------------------------------------------

# ★★★ 追加/変更: evaluate_question を vLLM 版に刷新 ---------------------------------------------
def evaluate_question(question: str,
                      llm: LLM,
                      tokenizer: AutoTokenizer,
                      max_retries: int = 3,
                      sleep_sec: float = 1.0) -> str:
    """
    vLLM を使って問題文を 'good' か 'bad' で評価して返す（正規化付き）。
    """
    messages = _build_messages(question)

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = _vllm_generate_once(llm, tokenizer, messages, stop=["\n"])
            label = normalize_label(raw)
            if label is None:
                last_err = ValueError(f"Could not parse label from response: {raw!r}")
                raise last_err
            return label
        except Exception as e:
            last_err = e
            print(f"[Retry {attempt}/{max_retries}] 評価に失敗: {e}", file=sys.stderr)
            time.sleep(sleep_sec)

    # 通常リトライで失敗した場合、修復プロンプトを最大 REPAIR_MAX_RETRY 回再試行
    for r in range(1, REPAIR_MAX_RETRY + 1):
        try:
            repair_messages = _build_repair_messages(question)
            raw = _vllm_generate_once(llm, tokenizer, repair_messages, stop=["\n"])
            label = normalize_label(raw)
            if label is not None:
                return label
            else:
                print(f"[WARN] 修復プロンプトでもパース失敗({r}/{REPAIR_MAX_RETRY}): {raw!r}", file=sys.stderr)
        except Exception as e2:
            print(f"[WARN] 修復プロンプトの呼び出しに失敗({r}/{REPAIR_MAX_RETRY}): {e2}", file=sys.stderr)
        time.sleep(sleep_sec)

    print(f"[WARN] 評価に失敗したため 'bad' とみなします: {last_err}", file=sys.stderr)
    return "bad"
# ★★★ ここまで ---------------------------------------------------------------------------------

# -----------------------------------------------------------------------------------------------
# Jupyter / Colab の `-f` など未知引数を無視するため parse_known_args を採用
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter 'good' math questions from a JSON file using vLLM.")
    parser.add_argument("--input",  "-i", default="questions_only_en.json", help="入力 JSON ファイル（配列を想定）")
    parser.add_argument("--output", "-o", default="good_questions.json", help="出力 JSON ファイル")
    # vLLM で使うモデル（HF リポ名 or ローカルパス）Qwen/Qwen2.5-7B-Instruct
    parser.add_argument(
        "--model", "-m",
        default="Qwen/Qwen3-32B",
        help="vLLM で使うモデル（Hugging Face のリポ名 or ローカルパス）"
    )
    parser.add_argument("--sleep",  type=float, default=0.0, help="各 判定 呼び出し間のスリープ秒数")
    parser.add_argument("--max-retries", type=int, default=3, help="各判定の通常リトライ回数")
    parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size (GPU 複数枚時)")
    # ★★★ 追加/変更: dtype 選択肢を vLLM の許容値に拡張 ----------------------------------------
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "half", "float16", "bfloat16", "float", "float32", "fp16", "bf16", "fp32"],
        help="推論 dtype（'auto' 推奨）。同義語: fp16→float16, bf16→bfloat16, fp32→float32"
    )
    parser.add_argument("--gpu-mem-util", type=float, default=0.90, help="GPU メモリ利用率の上限 (0-1)")
    parser.add_argument("--max-model-len", type=int, default=MAX_LEN, help="max_model_len（コンテキスト長）")
    return parser.parse_known_args()[0] if argv is None else parser.parse_args(argv)
# -----------------------------------------------------------------------------------------------

# ★★★ 追加/変更: dtype を正規化（None を渡さず必ず文字列 or 許容値で渡す） -------------------
_ALLOWED_DTYPES = {"auto", "half", "float16", "bfloat16", "float", "float32"}

def _normalize_dtype(dtype_str: str) -> str:
    s = (dtype_str or "auto").strip().lower()
    # 同義語を正規化
    if s == "fp16":
        s = "float16"
    elif s in ("bf16",):
        s = "bfloat16"
    elif s == "fp32":
        s = "float32"
    # 許容リスト外は auto にフォールバック
    return s if s in _ALLOWED_DTYPES else "auto"
# -----------------------------------------------------------------------------------------------

# ★★★ 追加/変更: vLLM 初期化（モデル自動ダウンロード＆ローカル評価） ---------------------------
def init_vllm(model_id: str,
              tp_size: int = 1,
              dtype: str = "auto",
              gpu_mem_util: float = 0.90,
              max_model_len: int = MAX_LEN) -> Tuple[LLM, AutoTokenizer]:
    """
    vLLM を初期化し、LLM とトークナイザを返す。
    モデルは Hugging Face から自動ダウンロード（要: アクセス権・HF_TOKEN 環境変数が必要な場合あり）。
    """
    resolved_dtype = _normalize_dtype(dtype)
    print(f"[vLLM] model={model_id}, tensor_parallel_size={tp_size}, dtype={resolved_dtype}, "
          f"gpu_memory_utilization={gpu_mem_util}, max_model_len={max_model_len}")

    llm = LLM(
        model=model_id,
        tensor_parallel_size=tp_size,
        dtype=resolved_dtype,              # ← None を渡さない（auto を文字列で渡す）
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        trust_remote_code=True,
    )
    tokenizer: AutoTokenizer = llm.get_tokenizer()
    return llm, tokenizer
# ★★★ ここまで ---------------------------------------------------------------------------------

def run_filter(input_file: str,
               output_file: str,
               model: str = "Qwen/Qwen2.5-7B-Instruct",
               sleep: float = 0.0,
               max_retries: int = 3,
               tp_size: int = 1,
               dtype: str = "auto",
               gpu_mem_util: float = 0.90,
               max_model_len: int = MAX_LEN) -> int:
    """
    スクリプト本体ロジックを関数化。Jupyter からも直接呼べる。
    戻り値: 0 = 正常終了, それ以外 = 異常終了
    """

    # vLLM を初期化
    try:
        llm, tokenizer = init_vllm(
            model_id=model,
            tp_size=tp_size,
            dtype=dtype,
            gpu_mem_util=gpu_mem_util,
            max_model_len=max_model_len,
        )
    except Exception as e:
        print(f"Error: vLLM の初期化に失敗しました: {e}", file=sys.stderr)
        return 1

    # 入力 JSON 読み込み
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            questions = json.load(f)
        if not isinstance(questions, list):
            raise ValueError("入力 JSON は配列（list）である必要があります。")
    except Exception as e:
        print(f"Error: 入力ファイル '{input_file}' の読み込みに失敗しました: {e}", file=sys.stderr)
        return 1

    good_questions: List[Dict[str, Any]] = []
    total = len(questions)
    print(f"判定開始: {total} 件")

    for idx, item in enumerate(questions, start=1):
        question_text = (item.get("question") or "").strip()
        if not question_text:
            print(f"[{idx}/{total}] skip (question が空)", file=sys.stderr)
            continue

        label = evaluate_question(
            question=question_text,
            llm=llm,
            tokenizer=tokenizer,
            max_retries=max_retries,
        )

        print(f"[{idx}/{total}] label={label}")
        if label.lower() == "good":
            good_questions.append(item)

        if sleep > 0:
            time.sleep(sleep)

    # Good のみを書き出し
    try:
        out_dir = os.path.dirname(output_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(good_questions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error: 出力ファイル '{output_file}' の書き込みに失敗しました: {e}", file=sys.stderr)
        return 1

    print(f"完了: 全 {total} 件中 {len(good_questions)} 件を '{output_file}' に出力しました。")
    return 0

def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return run_filter(
        input_file=args.input,
        output_file=args.output,
        model=args.model,
        sleep=args.sleep,
        max_retries=args.max_retries,
        tp_size=args.tp_size,
        dtype=args.dtype,
        gpu_mem_util=args.gpu_mem_util,
        max_model_len=args.max_model_len,
    )

if __name__ == "__main__":
    # ここでは 0 以外のときだけ sys.exit することで、Jupyter でも SystemExit: 0 を出さない
    code = main()
    if code != 0:
        sys.exit(code)
