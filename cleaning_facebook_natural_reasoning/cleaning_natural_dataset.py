#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NaturalReasoning (facebook/natural_reasoning) を
question / thought / answer の JSONL に整形して書き出すスクリプト。

- 既定では thought を含めない（チェーン・オブ・ソートの新規生成は行わず、既存文のコピーもオフ）
- 参照解(reference_answer)が空の場合は、responses[0].response から最終解を正規表現で抽出
- 大規模なので逐次書き出し。--max-rows で件数を制限可能（None で全件）

依存:
  pip install datasets regex tqdm

ライセンス:
  入力データのライセンス CC-BY-NC-4.0 に従ってください。
"""

import argparse
import json
import os
import re
from typing import Any, Dict, Optional

from datasets import load_dataset
from tqdm import tqdm

# --- 最終解の抽出器 ---------------------------------------------------------

# よくある表現を広めにカバー（最後に出現したものを優先）
FINAL_PATTERNS = [
    r"(?:final answer\s*(?:is|:)\s*)?\$?\\boxed\{([^}]*)\}",  # \boxed{...}
    r"(?:final\s*answer\s*(?:is|:)\s*)([^\n]+)",              # final answer is: ...
    r"(?:answer\s*(?:is|:)\s*)([^\n]+)",                      # answer is: ...
    r"(?:Therefore,?\s*)?the\s*answer\s*(?:is|:)\s*([^\n]+)", # the answer is ...
]

def extract_final_answer(text: str) -> Optional[str]:
    if not text:
        return None
    last_match_val = None
    for pat in FINAL_PATTERNS:
        for m in re.finditer(pat, text, flags=re.IGNORECASE | re.DOTALL):
            candidate = m.group(1).strip()
            # 数式の囲いを軽く掃除
            candidate = re.sub(r"^\$+|^\*+|^[:=\s]+", "", candidate)
            candidate = re.sub(r"\$+$|\*+$", "", candidate)
            # TeX の不要な空白や改行を軽減
            candidate = re.sub(r"\s+", " ", candidate)
            last_match_val = candidate
    if last_match_val:
        # 末尾の句点や囲い記号を軽くトリム
        return last_match_val.strip(" .;,:")
    return None

# --- 変換処理 ---------------------------------------------------------------

def transform_record(rec: Dict[str, Any],
                     include_thought: bool = False) -> Optional[Dict[str, Any]]:
    """
    1レコードを triplet に変換。
    include_thought=True のときのみ、responses[0].response を thought としてコピー。
    """
    q = (rec.get("question") or "").strip()
    ref_ans = (rec.get("reference_answer") or "").strip()

    # responses は [{ "response_model": ..., "response": "..." }, ...] の想定
    responses = rec.get("responses") or []
    first_resp_text = None
    if isinstance(responses, list) and len(responses) > 0:
        first = responses[0] or {}
        first_resp_text = (first.get("response") or "").strip()

    # answer の決定
    ans = ref_ans
    ans_source = "reference_answer"
    if not ans:
        # responses の末尾に多い "The final answer is: \boxed{...}" などから抽出
        cand = extract_final_answer(first_resp_text or "")
        if cand:
            ans = cand
            ans_source = "parsed_from_response"
        else:
            # それでも取れない場合は None
            ans = None
            ans_source = "missing"

    # thought の扱い（既存の長文解説をそのままコピーするかどうか）
    thought_val = first_resp_text if include_thought else None

    # 空質問はスキップ
    if not q:
        return None

    return {
        "question": q,
        "answer": ans,
        "answer_source": ans_source,
        "thought": thought_val,  # include_thought=False の場合は None
        # メタ情報
        "has_reference_answer": bool(ref_ans),
        "response_model": (responses[0].get("response_model") if responses else None),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--subset", default=None, help="将来のサブセット名用（現状 default のみ）")
    ap.add_argument("--out", default="nr_triplets.jsonl")
    ap.add_argument("--include-thought", action="store_true",
                    help="responses[0].response を thought としてコピー（既定は含めない）")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="先頭からの最大件数（None で全件）")
    args = ap.parse_args()

    # データ読み込み
    ds = load_dataset("facebook/natural_reasoning", split=args.split)

    cnt_in = 0
    cnt_out = 0
    with open(args.out, "w", encoding="utf-8") as fw:
        for rec in tqdm(ds, desc="transforming"):
            cnt_in += 1
            out = transform_record(rec, include_thought=args.include_thought)
            if out is None:
                continue
            fw.write(json.dumps(out, ensure_ascii=False) + "\n")
            cnt_out += 1
            if args.max_rows is not None and cnt_out >= args.max_rows:
                break

    print(f"read: {cnt_in}, wrote: {cnt_out}")
    print(f"output: {os.path.abspath(args.out)}")

if __name__ == "__main__":
    main()
