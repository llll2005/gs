#!/usr/bin/env bash
# ★ 12-06 使用者「看各項分數對於步數的收斂狀況」：一塊、幾個跑次，把每個中間檔（tl<k> 存的 epoch=*-step=<n>.ckpt）各做成一個
#   「假跑次」<跑次>_s<n>（ckpt 用硬連結、不占空間；小檔複製），再一起跑換塊評測（PSNR／SSIM／LPIPS、各類別）與 F1／地下／立面／海面。
#   最終檔也做一個 _s<最終步>，讓每個步數的寫法一樣。
# 用法：bash scripts/lab/task_timeline.sh <塊> <標籤> <跑次1> [跑次2 ...]
#   環境變數：TL_BASE（換塊的合併模型與對照，預設 fs1205_l2）、TL_EVAL（F1 等評測項，預設 f1,ground,facade,sea）
#   TL_DRY=1：只建假跑次、印出名單就停（檢查用）
# 輸出：換塊評測 logs/timeline_<標籤>_swap_b<塊>.log；F1 等印在標準輸出（佇列那行自己導到 log）
set -u
B=${1:?塊}; TAG=${2:?標籤}; shift 2
BASE=${TL_BASE:-fs1205_l2}
names=(); kv=()
for run in "$@"; do
  src=outputs/lab/$run/blocks/block_$B
  [ -d "$src/checkpoints" ] || { echo "⚠ 缺 $src/checkpoints"; continue; }
  for ck in $(ls "$src"/checkpoints/*step=*.ckpt 2>/dev/null | grep -v xyz_rgb); do
    st=$(echo "$ck" | grep -oE 'step=[0-9]+' | cut -d= -f2)
    nm=${run}_s$st; dst=outputs/lab/$nm/blocks/block_$B
    if [ ! -f "$dst/checkpoints/$(basename "$ck")" ]; then
      mkdir -p "$dst/checkpoints"
      for f in "$src"/*; do [ -f "$f" ] && cp -p "$f" "$dst/"; done
      ln -f "$ck" "$dst/checkpoints/" 2>/dev/null || cp "$ck" "$dst/checkpoints/"
    fi
    names+=("$nm"); kv+=("${run#fs1206_}@${st}=$nm")
  done
done
[ ${#names[@]} -ge 1 ] || { echo "⛔ 沒有中間檔"; exit 2; }
echo "[timeline] b$B：${#names[@]} 個步數點：${names[*]}"
[ "${TL_DRY:-0}" = 1 ] && { echo "[timeline] TL_DRY=1：停"; exit 0; }
SWAP_MERGED=outputs/lab/$BASE SWAP_EXTRA="--cat --delta_ref $BASE" bash scripts/lab/task_full44.sh swap "$B" "$BASE" "${names[@]}" > "logs/timeline_${TAG}_swap_b$B.log" 2>&1
echo "[timeline] 換塊評測完：logs/timeline_${TAG}_swap_b$B.log（rc=$?）"
TUNE_NOSWAP=1 TUNE_BASE=$BASE TUNE_BASE_LBL=L2加回版 TUNE_EXTRA="${kv[*]}" TUNE_EVAL_ONLY=${TL_EVAL:-f1,ground,facade,sea} \
  bash scripts/lab/task_tune25.sh eval "$B" "timeline_$TAG"
