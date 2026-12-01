#!/bin/bash
# 12-01 Q6：Depth Anything V2 改 FP16 推論，下游整條重做，b1／b4 看分數有沒有掉（使用者 12-01「Q6 用 lab 跑兩塊看分數有沒有掉再決定要不要跑 4x4」）
#   前提量測（本機 60 張，tools/probe/da2_fp16_1201.py）：每張 −28% 時間；原始輸出相對差中位 0.039%、p99 3.2% => 尾巴要看下游會不會放大
#   資料夾：DST＝<現行資料>_fp16（不動現行資料）；深度無關的產出（分區、SfM 補點底與裁盒、預縮影像、960 快取）用符號連結
#   depth      FP16 單目深度 -> DST/estimated_depths（GPU，約 2 GB；寫 .complete）
#   prep       等 depth 完成 -> 單目尺度 -> scripts/prep_pipeline.sh 第 3、6～11 步（PREP_NODO=1）-> 上限遮罩 cap_masks_flat（CPU；寫 DST/.prep_complete）
#   train <B>  等 prep 完成 -> 新預設的臂在 DST 上訓練（跑次 lab/st1201_fp16）
#   eval <B>   對照 fs1130_nol2（新預設、原資料、同光柵器 shw1129）的同一塊：換塊評測＋F1 等（要載合併模型 => [solo]）
# 用法（佇列）：bash scripts/lab/task_fp16depth.sh depth｜[cpu] bash scripts/lab/task_fp16depth.sh prep｜bash scripts/lab/task_fp16depth.sh train 1｜[solo] bash scripts/lab/task_fp16depth.sh eval 1
case "${1:-}" in -h|--help) exec bash "$(dirname "$0")/../_help.sh" "$0" ;; "") bash "$(dirname "$0")/../_help.sh" "$0"; exit 2 ;; esac
set -u
cd "$(dirname "$0")/../.." || exit 1
SRC=data/matrix_city/aerial/train/block_all
DST=${FP16_DST:-${SRC}_fp16}
PY="conda run -n gspl --no-capture-output python -u"
ARM=s17g70+np16+tricap0p5+cmflat+trimask+lres3+geo8+log0+sea3dt+capfc+sbox+pbw+seabackt+seafl+seafl2+seafl3+seaflb+geo50+regvis+nodo+c15+nogate+nohf+m39+shb8+aihh+shw+nol2
RUN=st1201_fp16
waitfor () {   # waitfor <檔> <說明>：最多等 12 h
  for i in $(seq 1 1440); do [ -f "$1" ] && return 0; [ "$i" = 1 ] && echo "⏳ 等 $2（$1）$(date)"; sleep 30; done
  echo "⛔ 等 12 h 仍沒有 $1"; exit 3
}
case "$1" in
  depth)
    mkdir -p "$DST"
    for x in input sparse input_r1.2 input_r960 partition sfmfill_sweep44 sfmfill_sweep44_crop; do
      [ -e "$DST/$x" ] || { [ -e "$SRC/$x" ] && ln -s "$(realpath "$SRC/$x")" "$DST/$x"; }
    done
    ls -la "$DST"
    t0=$(date +%s)
    $PY utils/run_depth_anything_v2.py "$DST/input" --output "$DST/estimated_depths" --fp16 || exit 1
    n=$(ls "$DST/estimated_depths" | grep -c '\.npy$'); m=$(ls "$SRC/estimated_depths" | grep -c '\.npy$')
    echo "[fp16] 單目深度 $n 張（現行 $m 張）$(( $(date +%s) - t0 )) s（共用卡，時間不可比）"
    [ "$n" = "$m" ] || { echo "⛔ 張數不符"; exit 2; }
    touch "$DST/estimated_depths/.complete" ;;
  prep)
    waitfor "$DST/estimated_depths/.complete" "FP16 單目深度"
    $PY utils/get_depth_scales.py "$DST" --depth_dir "$DST/estimated_depths" --output "$DST/estimated_depth_scales.json" || exit 1
    PREP_ONLY="3 6 7 8 9 10 11" PREP_NODO=1 bash scripts/prep_pipeline.sh "$SRC" "$DST" 8 || exit 1
    $PY tools/make_cap_masks.py --data "$DST" --blocks $(seq 0 15) --kind flat --nproc 8 || exit 1
    for f in estimated_depths_tri/.  estimated_depths_tri_rel/.  block_masks44_tri/.  estimated_depths_plane/.  sea_object_v9/.  sfmfill_tri44sea9nd_crop/.  cap_masks_flat/.  water_bodies.npz; do
      [ -e "$DST/$f" ] || { echo "⛔ 缺 $DST/$f"; exit 2; }
    done
    touch "$DST/.prep_complete"; echo "[fp16] 資料準備完成 $(date)" ;;
  train)
    B=${2:?塊}
    waitfor "$DST/.prep_complete" "FP16 資料準備"
    test -f /root/rast_alt/shw1129/.built_from || { echo "⛔ 沒有 /root/rast_alt/shw1129"; exit 2; }
    PYTHONPATH=/root/rast_alt/shw1129 CITYGS_DATA="$DST" CITYGS_DEMO=1 CITYGS_RUN_NAME=lab/$RUN bash scripts/lab/task_tune25.sh "$B" "$ARM" ;;
  eval)
    B=${2:?塊}
    # ★ 12-01 換塊的底＝新預設的合併模型（不設 SWAP_MERGED 會找已刪的 full44_best => 換塊評測 IndexError，第一次評估只剩 CPU 項）
    SWAP_MERGED=outputs/lab/fs1130_nol2 PYTHONPATH=/root/rast_alt/shw1129 TUNE_BASE=fs1130_nol2 TUNE_BASE_LBL=新預設 TUNE_EXTRA="FP16深度=$RUN" bash scripts/lab/task_tune25.sh eval "$B" fp16 ;;
  *) echo "⛔ 不認得 $1（depth／prep／train／eval）"; exit 2 ;;
esac
