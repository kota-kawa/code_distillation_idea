#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ファイルパス: ./generate_answers.py

"""
vLLM によるローカル推論。JSON は開始時に作成し、各サンプルごとに1件ずつ追記保存。
モデルは Hugging Face Hub から自動ダウンロードします。

既定ハイパーパラメータ:
  temperature=0.2, max_tokens=4096, repetition_penalty=1.2
  MAX_LEN=16384 (max_model_len), REPAIR_MAX_RETRY=3
"""

# ===== ここ最重要: vLLM import 前に 'spawn' を強制 & 環境変数設定 =====
import os as _os
_os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
_os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")  # 必要なら "DEBUG"

# ★★★ 追加/変更: os を通常名でも import（後半で os.fsync / os.makedirs を使用） ------
import os
# ★★★ ここまで ---------------------------------------------------

import multiprocessing as _mp
try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass
# ======================================================================

import sys
import json
import time
import argparse
from typing import Any, Dict, List, Optional
import re

from dotenv import load_dotenv
load_dotenv()

# ===== vLLM / Transformers =====
# pip install vllm>=0.5.4 transformers>=4.44.0 python-dotenv
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# SYSTEM_PROMPT: <think> は内部思考用。出力は <answer> のみ。
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a strict answer generator.\n"
    "You will be provided two fields: 'Question' and 'Thought'.\n"
    "\n"
    "Rules you MUST follow:\n"
    "1. Do ALL of your private reasoning ONLY inside the <think>...</think> tags.\n"
    "2. Never expose or copy any content that appears inside <think> tags to the user.\n"
    "3. Outside the <think> tags you must output ONLY the final answer—no explanations, "
    "no reasoning, no additional text.\n"
    "4. If the 'Question' ever conflicts with the 'Thought', always prioritize the 'Question'.\n"
    "\n"
    "Your final response MUST therefore consist of ONLY:\n"
    "    <answer>the final answer only</answer>\n"
    "Do NOT include <think> in your output. Return ONLY what belongs inside <answer>."
)

# 既定ハイパーパラメータ
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 4096
DEFAULT_REPETITION_PENALTY = 1.2
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_REPAIR_MAX_RETRY = 3


def build_prompt(question: str, thought: str) -> str:
    """
    vLLM の generate() に渡す単一プロンプト文字列を構築
    """
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Question:\n{question}\n\n"
        f"Thought:\n<think>{thought}</think>\n\n"
        f"Answer:\n<answer>"
    )
    return prompt


def remove_think_and_extract_answer(text: str) -> str:
    """
    返答テキストから <think>…</think> を除去し、<answer>…</answer> を抽出。
    <answer> が無い場合は、<think> 除去後のテキスト全体をフォールバック利用。
    """
    if not text:
        return ""

    text_wo_think = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    m = re.search(r"<answer>(.*?)</answer>", text_wo_think, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()

    m2 = re.search(r"<answer>(.*)$", text_wo_think, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()

    return text_wo_think.strip()


def generate_answer_vllm(
    llm: LLM,
    sampling_params: SamplingParams,
    question: str,
    thought: str,
    max_retries: int = DEFAULT_REPAIR_MAX_RETRY,
    sleep_sec: float = 0.0,
) -> str:
    """
    vLLM を用いて question と thought から answer を生成。
    <answer> の抽出に失敗/空だった場合は最大 max_retries 回まで修復リトライ。
    """
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[Attempt {attempt}] Generating with vLLM...", file=sys.stderr)
            prompt = build_prompt(question, thought)
            outputs = llm.generate([prompt], sampling_params=sampling_params)
            if not outputs or not outputs[0].outputs:
                raise RuntimeError("vLLM returned no outputs")

            text = outputs[0].outputs[0].text or ""
            answer = remove_think_and_extract_answer(text)

            if answer:
                print(f"[Attempt {attempt}] Received answer.", file=sys.stderr)
                return answer

            print(
                f"[Retry {attempt}/{max_retries}] empty or malformed <answer>; retrying...",
                file=sys.stderr,
            )
            time.sleep(sleep_sec)

        except Exception as e:
            last_err = e
            print(
                f"[Retry {attempt}/{max_retries}] vLLM generation failed: {e}",
                file=sys.stderr,
            )
            time.sleep(sleep_sec)

    print(f"[WARN] Failed to obtain valid answer: {last_err}", file=sys.stderr)
    return ""


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="vLLM を用いて question と thought から answer を生成し、JSON に保存（ストリーミング出力対応）"
    )
    parser.add_argument(
        "-i", "--input", default="answer_data.json",
        help="入力 JSON ファイル（配列、各要素に question と thought を含む）"
    )
    parser.add_argument(
        "-o", "--output", default="answer_data-2.json",
        help="出力 JSON ファイル（ストリーミングで1件ずつ追記）"
    )
    parser.add_argument(
        "-m", "--model", default="Qwen/Qwen3-32B",
        help="使用モデル名（Hugging Face のリポジトリID）例: Qwen/Qwen2.5-7B-Instruct, deepseek-ai/DeepSeek-R1-Distill-Llama-70B など"
    )
    # vLLM 構成
    parser.add_argument(
        "--tensor-parallel-size", type=int, default=1,
        help="vLLM の tensor_parallel_size（複数GPU使用時に設定）"
    )
    parser.add_argument(
        "--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN,
        help=f"モデルの最大コンテキスト長（max_model_len）。既定: {DEFAULT_MAX_MODEL_LEN}"
    )
    parser.add_argument(
        "--dtype", type=str, default="auto",
        choices=["auto", "half", "float16", "bfloat16", "float", "float32"],
        help="精度 (dtype)。vLLM が受け付ける値のみ選択可。既定: auto"
    )
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=0.90,
        help="GPU メモリ利用率上限 (0.0-1.0)。既定: 0.90"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="乱数シード（再現性が必要な場合に指定）"
    )
    # 生成ハイパーパラメータ
    parser.add_argument(
        "--temperature", type=float, default=DEFAULT_TEMPERATURE,
        help=f"温度。既定: {DEFAULT_TEMPERATURE}"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
        help=f"最大生成トークン数。既定: {DEFAULT_MAX_TOKENS}"
    )
    parser.add_argument(
        "--repetition-penalty", type=float, default=DEFAULT_REPETITION_PENALTY,
        help=f"反復ペナルティ。既定: {DEFAULT_REPETITION_PENALTY}"
    )
    parser.add_argument(
        "--sleep", type=float, default=0.0,
        help="各生成の間のスリープ秒数（修復リトライ時にも利用）"
    )
    parser.add_argument(
        "--repair-max-retry", type=int, default=DEFAULT_REPAIR_MAX_RETRY,
        help=f"不正な出力時の修復リトライ回数。既定: {DEFAULT_REPAIR_MAX_RETRY}"
    )

    if argv is None:
        args, _ = parser.parse_known_args()
    else:
        args = parser.parse_args(argv)
    return args


def run_process(
    input_file: str,
    output_file: str,
    model: str,
    tp_size: int,
    max_model_len: int,
    dtype: str,
    gpu_mem_util: float,
    seed: Optional[int],
    temperature: float,
    max_tokens: int,
    repetition_penalty: float,
    sleep: float,
    repair_max_retry: int,
) -> int:
    """
    入力 JSON を読み込み、各要素の question と thought から vLLM で answer を生成。
    **ストリーミング出力**で 1 件ずつ JSON ファイルへ追記保存する。
    戻り値: 0 = 正常, 1 = 異常
    """
    # 入力 JSON 読み込み
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            items = json.load(f)
        if not isinstance(items, list):
            raise ValueError("入力 JSON は配列である必要があります。")
    except Exception as e:
        print(f"Error: 入力ファイル読み込み失敗: {e}", file=sys.stderr)
        return 1

    total = len(items)
    print(f"処理開始: {total} 件", file=sys.stderr)

    # vLLM 初期化
    try:
        llm = LLM(
            model=model,
            trust_remote_code=True,
            tensor_parallel_size=tp_size,
            max_model_len=max_model_len,
            dtype=dtype,  # 'auto' を含む文字列をそのまま渡す
            gpu_memory_utilization=gpu_mem_util,
            seed=seed,
        )
    except Exception as e:
        print(f"Error: vLLM 初期化に失敗しました: {e}", file=sys.stderr)
        print(
            "ヒント: Jupyter / IPython で実行中に CUDA が既に初期化されていると失敗することがあります。\n"
            "対処: (1) カーネル再起動 → 最初に本スクリプトのみ実行, もしくは\n"
            "      (2) シェルから `python generate_answers.py ...` を実行。\n"
            "      (3) VRAM 不足の可能性 → `--gpu-memory-utilization 0.80` や `--max-model-len 8192` に下げる。\n"
            "      (4) モデルID/権限の確認（HUGGINGFACE_HUB_TOKEN が必要な場合あり）。",
            file=sys.stderr,
        )
        return 1

    # 生成ハイパーパラメータ
    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        repetition_penalty=repetition_penalty,
        stop=["</answer>"],
    )

    # トークナイザ
    tokenizer: Optional[AutoTokenizer] = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, use_fast=True)
    except Exception as e:
        print(f"[WARN] Tokenizer のロードに失敗（トークン数は -1 になります）: {e}", file=sys.stderr)

    # 出力 JSON (ストリーミング)
    try:
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        f_out = open(output_file, 'w', encoding='utf-8')
        f_out.write('[')
        f_out.flush(); os.fsync(f_out.fileno())
        first_entry = True
    except Exception as e:
        print(f"Error: 出力ファイル初期化に失敗: {e}", file=sys.stderr)
        return 1

    written = 0
    try:
        for idx, item in enumerate(items, start=1):
            question = (item.get("question") or "").strip()
            thought = (item.get("thought") or "").strip()
            if not question or not thought:
                print(f"[{idx}/{total}] skip: question または thought が空", file=sys.stderr)
                continue

            print(f"[{idx}/{total}] Generating answer...", file=sys.stderr)

            answer = generate_answer_vllm(
                llm=llm,
                sampling_params=sampling_params,
                question=question,
                thought=thought,
                max_retries=repair_max_retry,
                sleep_sec=sleep,
            )

            # 念のため最終クレンジング
            answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL | re.IGNORECASE).strip()

            # トークン数計測
            prompt_text = f"{question}\n{thought}\n{answer}"
            if tokenizer is not None:
                try:
                    total_tokens = len(tokenizer.encode(prompt_text))
                except Exception as e:
                    print(f"[{idx}/{total}] Tokenizer.encode 失敗: {e}", file=sys.stderr)
                    total_tokens = -1
            else:
                total_tokens = -1

            # 1件ずつ追記
            entry = {
                "question": question,
                "thought": thought,
                "answer": answer,
                "total_tokens": total_tokens,
            }
            try:
                if not first_entry:
                    f_out.write(',\n')
                else:
                    first_entry = False
                json.dump(entry, f_out, ensure_ascii=False, indent=2)
                f_out.flush(); os.fsync(f_out.fileno())
                written += 1
                print(f"[{idx}/{total}] total_tokens={total_tokens}, entry written ({written}).", file=sys.stderr)
            except Exception as e:
                print(f"[{idx}/{total}] Error: 追記に失敗: {e}", file=sys.stderr)
                continue

    finally:
        # JSON 配列の終端
        try:
            f_out.write(']\n')
            f_out.flush(); os.fsync(f_out.fileno())
            f_out.close()
        except Exception as e:
            print(f"[WARN] 出力ファイル終端の書き込みに失敗: {e}", file=sys.stderr)

    print(f"完了: 全 {total} 件中 {written} 件を '{output_file}' に出力しました。", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)

    return run_process(
        input_file=args.input,
        output_file=args.output,
        model=args.model,
        tp_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
        gpu_mem_util=args.gpu_memory_utilization,
        seed=args.seed,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        repetition_penalty=args.repetition_penalty,
        sleep=args.sleep,
        repair_max_retry=args.repair_max_retry,
    )


if __name__ == "__main__":
    code = main()
    if code != 0:
        sys.exit(code)
