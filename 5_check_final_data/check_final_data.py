#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ファイル: filter_qa.py
# 入力 JSON に含まれる {"question", "thought", "answer"} 3 要素の整合性を
# vLLM + Qwen/Qwen3-32B で判定し、妥当 (“good”) と評価されたものだけを出力 JSON に保存する。

import os
import sys
import json
import time
import re
import argparse
from typing import Any, Dict, List, Optional

# -----------------------------------------------------------------------------------------------
# ラベル正規化（"good" / "bad" を頑健に抽出）
GOOD_RE = re.compile(r"\bgood\b", re.IGNORECASE)
BAD_RE  = re.compile(r"\bbad\b",  re.IGNORECASE)

def normalize_label(raw: str) -> Optional[str]:
    """
    LLM 応答文字列から 'good' or 'bad' を抽出（大文字・小文字・句読点・JSON も考慮）。
    見つからなければ None を返す。
    """
    if raw is None:
        return None

    txt = raw.strip()

    # 1) JSON で返ってきた場合を処理（例: {"label":"good"}）
    try:
        data = json.loads(txt)
        if isinstance(data, dict):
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

    # 2) プレーンテキストに good/bad が含まれている場合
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
SYSTEM_PROMPT = (
    "You are a strict data quality evaluator for (question, thought, answer) triples used in "
    "LLM alignment.  Given a JSON object with exactly three keys:\n"
    "  - question : the user query\n"
    "  - thought  : the model’s chain-of-thought (not shown to users)\n"
    "  - answer   : the model’s final answer shown to users\n\n"
    "Judge whether the *answer* correctly and sufficiently answers the *question*, and whether "
    "the *thought* is a reasonable, logically consistent derivation of that answer.  "
    "If BOTH are satisfactory, respond with **only one word**:\n"
    "  good\n"
    "Otherwise respond with **only one word**:\n"
    "  bad\n\n"
    "Return **ONLY** 'good' or 'bad' (lowercase, no punctuation, no explanation)."
)

"""
日本語補足:
あなたは（question, thought, answer）トリプルの厳密なデータ品質評価者です。
"answer" が "question" に十分に答えており、かつ "thought" がその導出として妥当なら "good"、
そうでなければ "bad"。出力は小文字で 1 語のみ。
"""

# -----------------------------------------------------------------------------------------------
# vLLM / Transformers
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# 指示に合わせたデフォルト値
DEFAULT_MODEL_NAME     = "Qwen/Qwen3-32B"
DEFAULT_MAX_LEN        = 16384        # MAX_LEN
DEFAULT_TEMPERATURE    = 0.2
DEFAULT_MAX_TOKENS     = 4096
DEFAULT_REP_PENALTY    = 1.2
DEFAULT_REPAIR_RETRY   = 3            # REPAIR_MAX_RETRY

# -----------------------------------------------------------------------------------------------
# ★★★ 追加: 堅牢ローダ ---------------------------------------------------------
def robust_load_items(path: str) -> List[Dict[str, Any]]:
    """
    入力ファイルを堅牢にパースして List[Dict] を返す。
    サポート:
      - 純粋な JSON 配列: [ {...}, {...}, ... ]
      - 連結 JSON: 複数のトップレベル JSON 値が連なっている
      - NDJSON (JSON Lines): 1行に1オブジェクト
      - 末尾カンマの救済: ", }" や ", ]" を修正
    """
    import io
    with open(path, "rb") as f:
        raw = f.read()
    txt = raw.decode("utf-8-sig", errors="replace")  # BOM 対応

    # 1) 素直にロード
    try:
        v = json.loads(txt)
        if isinstance(v, list):
            return [x for x in v if isinstance(x, dict)]
        if isinstance(v, dict) and "data" in v and isinstance(v["data"], list):
            return [x for x in v["data"] if isinstance(x, dict)]
    except Exception:
        pass

    # 2) 複数トップレベル JSON 値を順次 decode
    try:
        dec = json.JSONDecoder()
        pos = 0
        n = len(txt)
        items: List[Dict[str, Any]] = []
        while True:
            m = re.compile(r"\s*", re.DOTALL).match(txt, pos)
            pos = m.end()
            if pos >= n:
                break
            val, end = dec.raw_decode(txt, pos)
            if isinstance(val, list):
                items.extend([x for x in val if isinstance(x, dict)])
            elif isinstance(val, dict):
                items.append(val)
            pos = end
        if items:
            return items
    except Exception:
        pass

    # 3) NDJSON (1行=1オブジェクト) として試行
    try:
        items: List[Dict[str, Any]] = []
        for line in io.StringIO(txt):
            s = line.strip()
            if not s:
                continue
            if s in ("[", "]", ",", "[,", "],", "],,"):
                continue
            s = re.sub(r",\s*$", "", s)  # 行末の余分なカンマ救済
            try:
                v = json.loads(s)
                if isinstance(v, dict):
                    items.append(v)
            except Exception:
                continue
        if items:
            return items
    except Exception:
        pass

    # 4) 末尾カンマ救済を全体に適用して再パース
    try:
        sanitized = re.sub(r",(\s*[}\]])", r"\1", txt)
        v = json.loads(sanitized)
        if isinstance(v, list):
            return [x for x in v if isinstance(x, dict)]
    except Exception as e:
        raise ValueError(f"入力の解析に失敗しました。JSON/NDJSON いずれの形式としても読めません: {e}")

    raise ValueError("入力の解析に失敗しました。対応形式（JSON配列/NDJSON/連結JSON）ではないようです。")

# -----------------------------------------------------------------------------------------------
def evaluate_item(item: Dict[str, Any],
                  llm: LLM,
                  tokenizer: AutoTokenizer,
                  sampling_params: SamplingParams,
                  max_retries: int = DEFAULT_REPAIR_RETRY,
                  sleep_sec: float = 1.0) -> str:
    
    """
    vLLM を使って (question, thought, answer) triple を 'good' or 'bad' で評価して返す（正規化付き）。
    """
    payload = json.dumps({
        "question": item.get("question", "").strip(),
        "thought":  item.get("thought", "").strip(),
        "answer":   item.get("answer", "").strip(),
    }, ensure_ascii=False, indent=None)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": payload},
    ]

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
            outs = llm.generate([prompt], sampling_params)
            raw = outs[0].outputs[0].text if outs and outs[0].outputs else ""
            label = normalize_label(raw)
            if label is None:
                last_err = ValueError(f"Could not parse label from response: {raw!r}")
                raise last_err
            return label
        except Exception as e:
            last_err = e
            print(f"[Retry {attempt}/{max_retries}] 評価に失敗: {e}", file=sys.stderr)
            time.sleep(sleep_sec)

    print(f"[WARN] 評価に失敗したため 'bad' とみなします: {last_err}", file=sys.stderr)
    return "bad"

# -----------------------------------------------------------------------------------------------
# Jupyter / Colab の `-f` など未知引数を無視するため parse_known_args を採用
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter high-quality (question, thought, answer) triples from a JSON file using vLLM (Qwen/Qwen2.5-7B-Instruct)."
    )
    parser.add_argument("--input",  "-i", default="answer_data-2.json", help="入力 JSON/NDJSON ファイル（配列/NDJSON/連結JSONを自動判定）")
    parser.add_argument("--output", "-o", default="difficult_math_qwen2.5-7b.json", help="出力 JSON ファイル")
    parser.add_argument("--model",  "-m", default=DEFAULT_MODEL_NAME, help="vLLM で使うモデル名 or ローカルパス")
    parser.add_argument("--sleep",  type=float, default=0.0, help="各評価呼び出し間のスリープ秒数")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_REPAIR_RETRY, help="各判定のリトライ回数（REPAIR_MAX_RETRY）")

    # vLLM / SamplingParams 関連
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN, help="max_model_len (コンテキスト長, MAX_LEN)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="温度（temperature）")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="生成トークン上限（max_tokens）")
    parser.add_argument("--repetition-penalty", type=float, default=DEFAULT_REP_PENALTY, help="repetition_penalty")

    if argv is None:
        args, _ = parser.parse_known_args()
    else:
        args = parser.parse_args(argv)
    return args

# -----------------------------------------------------------------------------------------------
def run_filter(input_file: str,
               output_file: str,
               model: str = DEFAULT_MODEL_NAME,
               sleep: float = 0.0,
               max_retries: int = DEFAULT_REPAIR_RETRY,
               max_len: int = DEFAULT_MAX_LEN,
               temperature: float = DEFAULT_TEMPERATURE,
               max_tokens: int = DEFAULT_MAX_TOKENS,
               repetition_penalty: float = DEFAULT_REP_PENALTY) -> int:
    """
    スクリプト本体ロジックを関数化。Jupyter からも直接呼べる。
    戻り値: 0 = 正常終了, それ以外 = 異常終了
    """

    # 入力 JSON 読み込み（堅牢）
    try:
        data_items = robust_load_items(input_file)
        if not isinstance(data_items, list):
            raise ValueError("内部エラー: data_items が list ではありません。")
    except Exception as e:
        print(f"Error: 入力ファイル '{input_file}' の読み込みに失敗しました: {e}", file=sys.stderr)
        return 1

    # Tokenizer / vLLM 初期化（最初の一度だけ）
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model,
            trust_remote_code=True,
            use_fast=False
        )
        if not getattr(tokenizer, "chat_template", None):
            print("[WARN] tokenizer に chat_template が見つかりません。モデルの指示に従いメッセージ整形が必要です。", file=sys.stderr)

        llm = LLM(
            model=model,
            trust_remote_code=True,
            dtype="auto",
            max_model_len=max_len,
            gpu_memory_utilization=0.90
        )

        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty
        )
    except Exception as e:
        print(f"Error: vLLM/Tokenizer の初期化に失敗しました: {e}", file=sys.stderr)
        return 1

    good_items: List[Dict[str, Any]] = []
    total = len(data_items)
    print(f"判定開始: {total} 件")

    for idx, item in enumerate(data_items, start=1):
        # question / thought / answer のいずれかが欠けていればスキップ
        if not (item.get("question") and item.get("thought") and item.get("answer")):
            print(f"[{idx}/{total}] skip (欠損フィールドあり)", file=sys.stderr)
            continue

        label = evaluate_item(
            item=item,
            llm=llm,
            tokenizer=tokenizer,
            sampling_params=sampling_params,
            max_retries=max_retries,
            sleep_sec=max(0.0, sleep)
        )

        print(f"[{idx}/{total}] label={label}")
        if label == "good":
            good_items.append(item)

        if sleep > 0:
            time.sleep(sleep)

    # Good のみを書き出し
    try:
        out_dir = os.path.dirname(output_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(good_items, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error: 出力ファイル '{output_file}' の書き込みに失敗しました: {e}", file=sys.stderr)
        return 1

    print(f"完了: 全 {total} 件中 {len(good_items)} 件を '{output_file}' に出力しました。")
    return 0

# -----------------------------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return run_filter(
        input_file=args.input,
        output_file=args.output,
        model=args.model,
        sleep=args.sleep,
        max_retries=args.max_retries,
        max_len=args.max_len,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        repetition_penalty=args.repetition_penalty,
    )

if __name__ == "__main__":
    # ここでは 0 以外のときだけ sys.exit することで、Jupyter でも SystemExit: 0 を出さない
    code = main()
    if code != 0:
        sys.exit(code)
