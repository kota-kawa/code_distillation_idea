#!/bin/bash
#
# ─── Slurm ジョブ設定 ───────────────────────────────────────────
#SBATCH --job-name=answer_data_generate           # ジョブ名（任意）
#SBATCH --partition=P09                           # パーティション
#SBATCH --nodes=1                                 # ノード数
#SBATCH --nodelist=osk-gpu77                      # 指定ノード
#SBATCH --gres=gpu:1                              # GPU 数
#SBATCH --time=23:59:00                           # 実行時間上限
#SBATCH --output=%x-%j.out                        # 標準出力ファイル
#SBATCH --error=%x-%j.err                         # 標準エラーファイル
#
# ─── 実行コマンド ───────────────────────────────────────────────
python3 /home/Competition2025/P09/P09U012/code_distillation_idea/3_think_data_generate/think_data_generate.py
