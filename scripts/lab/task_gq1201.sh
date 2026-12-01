#!/bin/bash
# 12-01 Gemini 提問包（紀錄/給Gemini_現行算法優化_1130.md）回覆後的離線量測（使用者 12-01「照你說的排」；都不訓練，Q3 除外見下）
#   q1    rkvr 全場景純訓練 +4.3% 拆解：tools/probe/step_cost_1201.py，b1／b4，解析度 0.5／1.0，模式 none／vc／rkvr
#         組合：共用環境（f32 編譯）× 最終版｜rac1129 × 最終版｜rac1129 × rkvr 全場景｜shw1129 × 最終版
#         => 同模型換光柵器＝編譯差；同光柵器換模型＝模型效應；同模型同光柵器 vc -> rkvr＝R 累加的 kernel 成本
#   q5    4x4 一塊 vs 2x2 一塊 vs 全場景的每步時間與峰值顯存（新預設 fs1130_shw，shw1129）；2x2 分區檔沒有就先產生（CPU 約 20 s）
#         區域：4x4 的 0 1 4 5（＝2x2 的 0）與 2 3 6 7（高樓；＝2x2 的 1）、2x2 的 0 與 1、全場景；附 fused-SSIM 計時
#   rank  rkvr 的兩個離線名次變體（11-28 存的 V／C／R，最終版；同 11-28 的工具與環境）
#   fp16  Depth Anything V2 FP16 推論的誤差與時間
#   sheet 張面可化約度（使用者 12-01）：最終版全場景，共面相鄰面元壓成「共用平面＋成員低維參數」後 MatrixCity test 741 幀（不重訓）；tools/probe/sheet_reduce_1201.py
# 用法（佇列）：[solo] bash scripts/lab/task_gq1201.sh q1｜[solo] bash scripts/lab/task_gq1201.sh q5｜bash scripts/lab/task_gq1201.sh rank｜[solo] bash scripts/lab/task_gq1201.sh fp16｜[solo] bash scripts/lab/task_gq1201.sh sheet
# Q3（300 步 profiler 的完整版）不在這裡：用 task_mech_time.sh 的 MT_TUNE_ARMS 模式跑一整塊 17k（佇列另一行）
case "${1:-}" in -h|--help) exec bash "$(dirname "$0")/../_help.sh" "$0" ;; "") bash "$(dirname "$0")/../_help.sh" "$0"; exit 2 ;; esac
set -u
cd "$(dirname "$0")/../.." || exit 1
PY="conda run -n gspl --no-capture-output python"
FINAL=outputs/lab/fs1122_base10_f32/checkpoints/merged.ckpt
RKVR=outputs/lab/fs1129_rkvr/checkpoints/merged.ckpt
NEWD=outputs/lab/fs1130_shw/checkpoints/merged.ckpt
P22=data/matrix_city/aerial/train/block_all/partition/partitions-dim_2_2_visibility_0.08/partitions.pt
filt () { grep -E "^\[(光柵器|模型|相機|步成本|差|SSIM)\]|Error|error|Traceback|⛔|DONE"; }
case "$1" in
  q1)
    L=logs/gq1201_q1_$(date +%m%d_%H%M).log
    {
      echo "=== Q1 rkvr 時間拆解 $(date) ==="
      for B in 1 4; do
        echo "──── 4x4 b$B"
        $PY tools/probe/step_cost_1201.py --ckpt $FINAL --blocks $B --views 80 --modes none vc --scales 0.5 1.0 --label "b${B}·共用環境·最終版" 2>&1 | filt
        PYTHONPATH=/root/rast_alt/rac1129 $PY tools/probe/step_cost_1201.py --ckpt $FINAL --blocks $B --views 80 --modes none vc rkvr --scales 0.5 1.0 --label "b${B}·rac1129·最終版" 2>&1 | filt
        PYTHONPATH=/root/rast_alt/rac1129 $PY tools/probe/step_cost_1201.py --ckpt $RKVR --blocks $B --views 80 --modes none vc rkvr --scales 0.5 1.0 --label "b${B}·rac1129·rkvr模型" 2>&1 | filt
        PYTHONPATH=/root/rast_alt/shw1129 $PY tools/probe/step_cost_1201.py --ckpt $FINAL --blocks $B --views 80 --modes none vc rkvr --scales 0.5 1.0 --label "b${B}·shw1129·最終版" 2>&1 | filt
      done
    } 2>&1 | tee "$L" ;;
  q5)
    L=logs/gq1201_q5_$(date +%m%d_%H%M).log
    [ -f "$P22" ] || $PY utils/partition_from_colmap.py data/matrix_city/aerial/train/block_all --block_dim 2 2 --content_threshold 0.08 > logs/partition22_1201.log 2>&1
    export PYTHONPATH=/root/rast_alt/shw1129
    {
      echo "=== Q5 分塊數的每步成本（新預設 fs1130_shw）$(date) ==="
      for B in 0 1 4 5 2 3 6 7; do
        $PY tools/probe/step_cost_1201.py --ckpt $NEWD --blocks $B --views 60 --scales 0.5 1.0 --label "4x4·b$B" 2>&1 | filt
      done
      for B in 0 1; do
        $PY tools/probe/step_cost_1201.py --ckpt $NEWD --partition $P22 --blocks $B --views 60 --scales 0.5 1.0 --label "2x2·b$B" 2>&1 | filt
      done
      $PY tools/probe/step_cost_1201.py --ckpt $NEWD --blocks all --views 60 --scales 0.5 1.0 --ssim_bench --label "全場景" 2>&1 | filt
    } 2>&1 | tee "$L" ;;
  rank)
    $PY tools/probe/removal_value_1129.py --load outputs/lab/removal_value_1129.pt --crit V/C rankVC_R rankVC_RC rankVC_R_cq85 rankVC_R_cq95 > logs/gq1201_rank.log 2>&1 ;;
  fp16)
    $PY tools/probe/da2_fp16_1201.py --n 120 > logs/gq1201_fp16.log 2>&1 ;;
  sheet)
    $PY tools/probe/sheet_reduce_1201.py --ckpt $FINAL --blocks all --eval_test --no_fid --pair_views 20 \
      --settings ${SHEET_SETTINGS:-10:0.25 20:0.5 30:1.0} --ranks -1 2 > logs/gq1201_sheet.log 2>&1 ;;
  *) echo "⛔ 不認得 $1（q1／q5／rank／fp16／sheet）"; exit 2 ;;
esac
