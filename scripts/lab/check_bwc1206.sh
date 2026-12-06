#!/usr/bin/env bash
# ★ 12-06 反向截斷（bwd_wcut）驗收：舊光柵器 tsat1205 跑兩次（噪音底）、新光柵器 bwc1206 開關關／0.002／0.005 各一次，
#   同一個 ckpt（fs1206_cl3 第 1 塊 17k）、同 6 台相機、跟訓練一樣的 lean＋backward 加速旗標；
#   tools/probe/bwc_verdict_1206.py 判定：渲染逐位元相同、開關關時梯度在噪音底內、開了以後梯度方向不變 => 寫 /root/rast_alt/bwc1206/.verified。
#   佇列裡的 bwc 訓練臂用 test -f .verified 當前提，沒過就不跑。
# 用法：bash scripts/lab/check_bwc1206.sh（log 自己導）
set -u
cd "$(dirname "$0")/../.." || exit 1
OLD=/root/rast_alt/tsat1205; NEW=/root/rast_alt/bwc1206
[ -f $NEW/.built_from ] || { echo "⛔ $NEW 還沒編好"; exit 2; }
CK=$(ls outputs/lab/fs1206_cl3/blocks/block_1/checkpoints/*step=17000.ckpt | head -1)
O=logs/bwc1206; mkdir -p $O; rm -f $NEW/.verified
F=(--lean 1 --bwd-sat 1 --bwd-red 1 --pair-bit 1 --ncam 6 --repeat 10)
dump() { local pp=$1 nm=$2; shift 2
  echo "== dump $nm（$pp $*）"
  PYTHONPATH=$pp conda run --no-capture-output -n gspl python tools/check_lean_render.py dump --ckpt "$CK" --out $O/$nm.pt "${F[@]}" "$@"; }
dump $OLD A1 && dump $OLD A2 && dump $NEW B && dump $NEW C2 --bwc 2 && dump $NEW C5 --bwc 5 || { echo "⛔ dump 失敗"; exit 1; }
for x in "A1 A2 噪音底（舊跑兩次）" "A1 B 舊vs新（開關關）" "B C2 新：關vs0.002" "B C5 新：關vs0.005"; do
  set -- $x
  PYTHONPATH=$NEW conda run --no-capture-output -n gspl python tools/check_lean_render.py compare $O/$1.pt $O/$2.pt --label "$3"
done
PYTHONPATH=$NEW conda run --no-capture-output -n gspl python tools/probe/bwc_verdict_1206.py $O && touch $NEW/.verified \
  && echo "[check_bwc1206] ✅ 寫了 $NEW/.verified" || echo "[check_bwc1206] ⛔ 驗收沒過，bwc 訓練臂不會跑"
