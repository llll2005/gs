#!/usr/bin/env bash
# ★ 12-06 起點按平均 cap（k x 10 萬）重產（12-06；現行起點照預設平均 1M 產生 => c15 下只有 cap 的約 60%）。
#   旗標與 prep_pipeline.sh s11（nodo 版）相同，只多 --cap_avg 1500000、輸出到 sfmfill_tri44sea9nd_ia${K}_crop（不覆蓋原本的起點）。
#   先在第 1 塊用預設 cap 重產一次、跟現有檔比顆數（確認旗標與原本一致），再產要的塊。
# 用法：bash scripts/lab/make_init_ia.sh <k（平均 cap／10 萬，例 15、18、21）> <塊...>（預設 1 4）
set -u
cd "$(dirname "$0")/../.." || exit 1
K=${1:?k}; shift; D=data/matrix_city/aerial/train/block_all_fp16; BL="${*:-1 4}"
PY="conda run -n gspl --no-capture-output python"
F="--seed_per_block --drop_fill --plane_dir estimated_depths_plane --plane_sep --sea_object sea_object_v9"
cnt() { head -c 600 "$1" | grep -a 'element vertex' | awk '{print $3}'; }
$PY tools/make_tri_dense_init.py $D --blocks 1 $F --out tmp_init_repro1206 2>&1 | grep -viE 'warn|pkg_res|declare_ns' | tail -3
a=$(cnt $D/sfmfill_tri44sea9nd_crop/dup1/block_1.ply); b=$(cnt $D/tmp_init_repro1206/dup1/block_1.ply)
echo "[ia$K] 重產檢查 b1：現有 $a、同旗標重產 $b"
[ "$a" = "$b" ] || { echo "⛔ 重產顆數對不上（旗標或資料跟原本不同）=> 不產 ia15"; exit 3; }
for blk in $BL; do
  $PY tools/make_tri_dense_init.py $D --blocks $blk $F --cap_avg $((K * 100000)) --out sfmfill_tri44sea9nd_ia${K}_crop 2>&1 | grep -viE 'warn|pkg_res|declare_ns' | tail -2
  echo "[ia$K] b$blk：原本 $(cnt $D/sfmfill_tri44sea9nd_crop/dup1/block_$blk.ply) => 新 $(cnt $D/sfmfill_tri44sea9nd_ia${K}_crop/dup1/block_$blk.ply)"
  [ -f $D/sfmfill_tri44sea9nd_ia${K}_crop/dup1/block_${blk}_sea.npy ] || { echo "⛔ 缺 block_${blk}_sea.npy"; exit 4; }
done
echo "[ia$K] ✅ 完成"
