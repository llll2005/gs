#!/bin/bash
# 12-07 使用者「跑實驗看海面多浮塊是否會拖累訓練、造成資源浪費（要放進痛點）」。
#   train：最終版配方（fs1207_final）拿掉海面機制（起點換回 dense；去掉 sea3dt／seabackt／seafl／seafl2／seafl3／seaflb／nodo／seacapa，同 12-04 st1204_nosea 的拿法），
#          有海面物件的 12 塊各訓練一次（獨佔、demo、預讀下一塊）=> outputs/lab/sea1207_nosea；對照 fs1207_final 同一塊的 run_summary（純訓練、峰值、顆數）
#   cost ：tools/probe/sea_floater_cost_1207.py --gpu，完整方法／拿掉海面／CityGS 三個模型：浮塊顆數、Σo·面積、拿掉浮塊前後的算繪時間與 Σtiles、浮塊遮住訓練畫面的比例
#          => logs/seacost1207/b<塊>.json、logs/seacost1207.log
# 用法：[solo] bash scripts/lab/task_sea1207.sh train ｜ [solo] bash scripts/lab/task_sea1207.sh cost   （SEA_BLOCKS="1 4" 只跑幾塊）
set -e
cd "$(dirname "$0")/../.."
test -f /root/rast_alt/bwc1206/.verified
BL=(${SEA_BLOCKS:-0 1 2 3 4 7 8 11 12 13 14 15})
ARM=s16g70+np16+tricap0p5+cmflat+trimask+lres3+geo8+log0+dense+capfc+sbox+pbw+geo50+regvis+c21+nogate+nohf+m39+shb8+aihh+shw+unseen+tsat3i+fres65+mgu85+bwc2+app2
case "$1" in
  train)
    for i in "${!BL[@]}"; do b=${BL[$i]}; nx=${BL[$((i+1))]:-}
      [ -f outputs/lab/sea1207_nosea/blocks/block_$b/run_summary.json ] && { echo "b$b 已跑過，跳過"; continue; }
      PYTHONPATH=/root/rast_alt/bwc1206 CITYGS_DATA=data/matrix_city/aerial/train/block_all_fp16 CITYGS_SH_BASIS=configs/sh_basis_matrixcity_aerial.npz \
        CITYGS_DEMO=1 CITYGS_PREFETCH_NEXT=$nx CITYGS_RUN_NAME=lab/sea1207_nosea bash scripts/lab/task_tune25.sh $b $ARM
    done ;;
  cost)
    mkdir -p logs/seacost1207
    for b in "${BL[@]}"; do
      F=outputs/lab/fs1207_final/blocks/block_$b/checkpoints/*.ckpt
      PYTHONPATH=/root/rast_alt/bwc1206 conda run -n gspl --no-capture-output python tools/probe/sea_floater_cost_1207.py --block $b --gpu --cams_from "$F" \
        --ckpt "full=$F" --ckpt "nosea=outputs/lab/sea1207_nosea/blocks/block_$b/checkpoints/*.ckpt" \
        --ckpt "citygs=../cityGS_origin/outputs/citygsv2_mc_aerial_sh2_trim/blocks/block_$b/checkpoints/*.ckpt" --json logs/seacost1207/b$b.json || echo "⚠ b$b 量測失敗"
    done ;;
  *) echo "用法：$0 train|cost"; exit 2 ;;
esac
