#!/bin/bash
# ★ 11-29 資料準備去掉重複解碼：建快取＋逐檔比對＋計時（lab，[solo]；寫到 tmpver_*，不動現行檔案）
cd "$(dirname "$0")/../.." || exit 1
D=data/matrix_city/aerial/train/block_all
PY="conda run -n gspl --no-capture-output python -u"
t () { local s=$(date +%s); "$@"; echo "  ⏱ $(( $(date +%s) - s )) s：$*" | cut -c1-160; }
t $PY tools/make_rgb_cache.py $D --nproc 12
rm -rf $D/tmpver_plane $D/tmpver_v2 $D/tmpver_v2nc $D/tmpver_v9 $D/tmpver_init
t $PY tools/make_plane_depth.py $D --blocks 1 --limit 40 --nproc 4 --out tmpver_plane --force
$PY tools/verify_prep_cache_1129.py $D estimated_depths_plane tmpver_plane
t $PY tools/make_sea_object.py $D --blocks 1 --grow --out tmpver_v2
PREP_NO_CACHE=1 t $PY tools/make_sea_object.py $D --blocks 1 --grow --out tmpver_v2nc
$PY tools/verify_prep_cache_1129.py $D sea_object_v2 tmpver_v2 --glob "block_*.npz"
t $PY tools/make_sea_object.py $D --blocks 1 3 --masks --grow --gap --gap2 --gap3 --water_bodies $D/water_bodies.npz --far_levels 6 --out tmpver_v9
$PY tools/verify_prep_cache_1129.py $D sea_object_v9 tmpver_v9 --glob "block_*.npz"
$PY tools/verify_prep_cache_1129.py $D sea_object_v9 tmpver_v9 --glob "*.png"
t $PY tools/make_tri_dense_init.py $D --blocks 1 --seed_per_block --drop_fill --plane_dir estimated_depths_plane --plane_sep --sea_object sea_object_v9 --out tmpver_init
$PY tools/verify_prep_cache_1129.py $D sfmfill_tri44sea9nd_crop tmpver_init --glob "*.ply"
echo DONEVERIFY
