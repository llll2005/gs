#!/bin/bash
# 自主調參（使用者 11-10「開始自主實驗，定時抓 lab 看進度；用 25k 左右，自己調整比例跟一些參數，找到最佳解後排一次 4x4」）
#   底＝新基準（現行配方＋位置 lr x1＋拿掉 v4；_nb_recipe.sh），全長預設 25k。臂＝用 + 串起來的元件（例：g40+lowres、coarse+g40）。
#   對照＝新基準 30k（不重跑）與 A＋dist4；時間只在 [solo] 跑次之間比（coarse 起點另加 coarse 本身攤到每塊約 1 分）。
#   元件：
#     s<NN>    全長 NN k 步（預設 s25）
#     g<NN>    增生期＝全長的 NN%（預設 g50＝現行比例）
#     lowres   前段低解析度：< 全長 1/4 用 1/2、< 1/2 用 3/4，低解析度步不算 dist（11-09 在現行配方上快 12～15%）
#     coarse   起點＝輕量 coarse 裁塊（outputs/lab/coarse_g44r48sh0_crop；task_coarse.sh）
#     sbox     ★ 11-16 A-1 逐 warp 精確支撐盒跳過（光柵器 skip_box；渲染逐位元相同）｜pbw A-3 逐 warp 配對位元＋近平面判準一致（bwd_pair_bit_warp）
#     densenf  ★ 11-16 稠密起點拿掉空中隨機補點、改用凸包外也反投影的校正深度（sfmfill_tri44nf_crop；海面起點臂）
#     coarse5  ★ 11-16 起點＝新底 5 配方的 10k coarse 裁塊（outputs/lab/coarse5_s10g70r48sh0_crop；task_coarse.sh init5／coarse5／crop5）
#     np16     鄰域平面約束每 16 步
#     lr050    位置 lr 再減半（3.2e-5）
#     mvu      v4 判準搬進合併事件（＋BH 用 SfM 間距倍數）
#     mvugrow  同 mvu 但收割期不投票不刪（只在增生期搬）
#     mvugnd   同 mvu 但只動貼地／地面以下的顆粒（離地高的不動）
#     tri      深度換成 SfM 三角形校正的單目（tools/make_tri_depths.py；只留可靠三角形內的像素）——深度支撐閘門、補洞放點跟著用新深度
#     trihf    tri＋補洞放點改成「渲染比校正深度深 2% 就補」（原本 10%）、每次最多 0.5% 顆（原本 0.2%）
#     trist    tri＋單側不能看穿只留「比校正深度深 2% 就罰」那一項，每 8 步（與法向同一步，權重 0.5）
#     trigate  tri＋深度支撐閘門收緊：不要 SfM 豁免、前方 3%、從未貼面 1.5%（原本 5%／5%）
#     tribh    tri＋只擋後面的增生限制：多數有效視角裡落在校正深度表面後 1%～5% 的顆粒，MCMC 幾乎不抽它當母點（不關熵、不刪不搬；
#              SfM 豁免不套用；後 5% 以上＝隔著樓看過去，不算）。規格 紀錄/new_archived/規格與交接/規格_組合臂_表面起點增生限制深度上限_1111.md §2
#     hfd      tri＋需求地圖補貨：補洞事件依落後權重 W(p)（這個像素有多少顏色靠表面後面的顆粒撐）抽像素、新顆粒放在校正深度表面上
#              （＋原本的 α<0.5 洞；可單獨開、不加 loss）。規格 紀錄/new_archived/規格與交接/規格2_表面補貨與落後貢獻計價_1111.md §2
#     vcb      落後貢獻計價進 V/C 剪枝：分數 x max(1 − ρ, 0)，ρ＝貢獻落在校正深度表面後面的比例（光柵器逐顆帳；要有上限圖＝tricap 或 hfd）。規格 2 §3 B1
#     sbp      落後貢獻計價進 MCMC 抽母點：機率 x max(1 − ρ, 0.01)。規格 2 §3 B2
#     bpf      落後計價只算躺平的顆粒（面元法向 z 分量絕對值 > 0.8；牆與斜面的 ρ 一律 0）。11-11 §4 離線檢查：margin 1.5%＋躺平 兩條件都過（`37` §7）
#     tricap<W>[m<N>][g] tri＋逐貢獻的單側深度上限（光柵器 CAP_OFFSET；每一份混合貢獻落在校正深度後面超過 margin 就依混合權重罰）、每 8 步
#              W＝權重（小數點寫 p：tricap0p5）、m<N>＝margin N%（預設 1；小數同樣寫 p：m1p5＝1.5%）、g＝只在增生期（到 densify_until 為止）
#     dense    起點換成稠密初始化（tools/make_tri_dense_init.py：SfM＋補點之外，把可靠像素沿校正深度反投影、多視角一致的體素質心補滿到 0.9 cap）
#     sni      初始化的面元朝向用 SfM 近鄰平面（sfm_normal_init；11-08 在 30k 效果被洗掉，短排程重測）
#     trimask  塊外遮罩換成用校正深度判的那一份（block_masks44_tri；tools/block_mask44.py --depth_dir estimated_depths_tri --depth_raw）
#     cmflat   深度上限只罰躺平的先驗表面（上限遮罩 cap_masks_flat；tools/make_cap_masks.py --kind flat）；要和 tricap<W> 一起用。規格 3 §3
#     r2       兩輪流程（規格 4 §1）：第一輪 0 → S1（預設 0.6 全長）增生到 0.6 S1、顆數 0.7 cap、熵加強（雙向從 S1/6 起、權重 x2）；
#              第二輪 S1 → 全長：增生到 S1＋0.5(全長−S1)、長到 cap、母點只限表面顆粒＋第二輪出生、出生後只准沿平面移動、
#              熵只往 0 推（權重回 0.002）、不剪枝（V/C 只在第一輪）、合併只到 S1
#     r2c<NN>  第一輪顆數 NN% cap（預設 70）｜r2s<NN> S1 佔全長 NN%（預設 60）｜r2free 第二輪不限母點與平面（拆因）｜r2ent0 第二輪熵全關
#              （r2c／r2s／r2free／r2ent0 都要和 r2 一起用）
#     r2w      ★ 11-13 對照：只留 r2 改的窗口與熵（第一輪增生到 0.6 S1、合併只到 S1、熵 x2 雙向從 S1/6 起），**不開第二輪**（round2_from 0、
#              熵的第二輪段也關）、名額 100% cap => 拆「兩輪流程省的時間是窗口還是第二輪」；要和 r2 一起用（寫在哪個位置都一樣，旗標最後才加）
#     r2wl     ★ 11-13 r2w 的重測（r2w 連 S1 之後「熵只往 0、0.002」也關了，不是乾淨對照）：只關第二輪的增生（round2_from 0），
#              S1 之後的弱熵照兩輪流程；名額 100%。要和 r2 一起用、不能和 r2w／r2c 一起用
#              r2w＋r2s<NN>＝不分輪次、窗口依比例縮放：合併到 NN%、增生到 0.6 x NN%、熵雙向從 NN%／6 起（11-13 使用者「分配不同比例的跑次」）
#     規格 5 §2 配方瘦身（每個只關底的一項）：nogate 深度支撐閘門＋增生取樣｜nohf 補洞放點｜noip 增生方向限面內｜nonm 法向一致性｜
#              nonp 不帶 np16（拿掉鄰域平面；只是名字，旗標同不寫 np16）｜nomg 合併整個關掉｜nol2 L1 混 L2｜nopx 點精靈下限｜nohp 刪死顆粒｜
#              mge1 合併改成只併渲染誤差 < 0.1、不設額度、不透明質量守恆（11-08 MMR）
#     v4f      ★ 11-15 v4 只投浮塊票（全部相機、每次事件重投；地下票關掉＝不傷少 SfM 的牆；不開不准往上）——v5 的效果與時間對照
#     v5／v5e<k> ★ 11-15 v5（使用者「v4 改進版、解決時間」）：每步（v5e<k>＝每 k 步）只用當前訓練相機投浮塊票、逐顆累積，事件時用累積票判浮塊、
#              判完累積 x 0.5；新增／搬家的繼承母點的票（sfm_vis_stream；TIDI-GS 式逐步累積證據）。使用者 11-15 viewer：b1 海岸外浮塊只有開 v4 的跑次沒有
#     v5s<k>   ★ 11-15（乙）v5 軟化：母點機率 x max((1-phi)^k, 0.01)，phi＝累積浮塊票／有證據的相機數（取代判到就 x 0.01）
#     rs<k>    ★ 11-15 深夜 校正深度可靠度的斜率級上限放寬到 k（預設 1；4＝SfM 凸包外的外插也用）：b1 海岸外那團在斜視角裡落在凸包外的遠方海面，
#              那裡的校正深度其實準（與海面差 −0.3%）但被判無效 => 閘門投不到票；加校正深度前單目在那裡有值、那團只有約 60 顆
#     ncs<k>   ★ 11-15 深夜 完全沒有幾何約束的顆粒往下沉：閘門視窗內看得到、但從沒碰到可靠先驗也從沒碰到 SfM => 高度上限每個視窗降 k 個像素長度
#              （b1 海岸外那團 100% 沒有 SfM 證據、可靠深度全無效；有 SfM 或可靠深度的地方一律不動）
#     dsf      ★ 11-15（丙）深度支撐閘門的 SfM 備援：先驗深度不可靠／沒有的顆粒改用 SfM 觀測格投空區票（一個閘門、兩種參考；使用者「融進去、只保留一個」）
#     capfc    ★ 11-13 規格 3 §4-3「只補前面」（使用者 11-13「作」；光柵器 depth_cap_grad_mode 3，要重編）：深度上限 B 的梯度只給在上限前面的貢獻、
#              只經由 α（前面變更不透明 => 後面分到的 T 變小）；落在上限後面的貢獻收不到 B 的梯度。loss 與 forward 不變。要和 tricap<W> 一起用
#     mgtrim   ★ 11-13 合併事件照同樣的規則選配對，但不合併：留下兩顆中不透明質量大的那顆（參數、Adam 狀態不動）、小的直接刪（cap 照樣扣）
#              => 與合併同顆數、同時機，只差「併成一顆」還是「刪掉一顆」（使用者「一樣用合併的門檻，分別使用合併跟 trim」）
#     合併借鑑（11-13 使用者「三點採用、記得標來源」；出處 紀錄/new_archived/機制出處_至2026-11-19.md）：mgl2 合併後不透明度用 L2 最佳值 o*＝<f,G_m>／<G_m,G_m>｜
#              mgtex 只在 k 近鄰顏色平均絕對偏差 < 0.03 的平滑區域合併（LocoADC 的局部顏色一致性）｜mgrel 併掉的名額不扣、交給 MCMC 搬到需要的地方（merge_prune false）｜
#              mgline 再加線狀合併（燈桿上下段；使用者 11-13）｜mgpx 距離門檻改用像素（最近可見相機裡 MG_PX＝1 像素；px_floor 的量；使用者 11-13）
#     規格 5 §3 加速組合（11-13 使用者「排」）：log0 訓練中不每步記 train/*（只在第 50 步與最後一步記，eval 的「純訓練」計時與底同起訖）｜
#              geo8 dist 每 4 步 -> 每 8 步（權重自動 x 8＝相對 x2，與法向、深度上限落在同一步）｜lowres、s20g70 是現成的
#     noev<k>  ★ 11-13 視線一致性「沒證據」投票＋不准往上，任何階段每 k 步投一次（sfm_vis，不改抽樣：eps 1）｜sink<p> 沒證據就往下沉：每次投票上限再降 p 像素長度
#   TUNE_RESUME_SRC／TUNE_RESUME_NAME／TUNE_RESUME_STEPS：接續模式（使用者 11-13「把機制打開接在已經有的 ckpt 跑幾百步」）——
#     把 outputs/lab/<SRC>/blocks/block_<B> 的終點 ckpt 硬連結到 outputs/lab/<NAME>，從那一步再跑 STEPS 步（Lightning --ckpt_path；不跑圖表資料包）
#   TUNE_PROFILE_STEPS／TUNE_PROFILE_WARMUP／TUNE_PROFILE_NAME：逐段計時模式（task_mech_time.sh MT_TUNE_ARMS 用；規格 5 §1）
#   合併窗口跟著全長縮放（3k ～ 全長 x 0.9；現行配方寫死 27k＝30k 的 90%）；二元熵切雙向（全長／3）與位置 lr 排程由 task_cmp 跟著全長縮放。
# 用法：[solo] bash scripts/lab/task_tune25.sh <塊> <臂>
#       [solo] bash scripts/lab/task_tune25.sh eval <塊> <標籤> <臂>...   （只比跑完的臂；對照新基準 30k、A＋dist4）
case "${1:-}" in -h|--help) exec bash "$(dirname "$0")/../_help.sh" "$0" ;; "") bash "$(dirname "$0")/../_help.sh" "$0"; exit 2 ;; esac
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/lab/_common.sh >/dev/null
source scripts/lab/_nb_recipe.sh
SUF=best1maskdistrfed10b4
A_RUN=g44s30ksfm10fssh16di4_$SUF

# 臂字串 => 全域 S（步數）、G（增生 %）、XT（其餘元件）、FAM（家族）、LBL（評估用名稱）
parse() {
  S=25; G=50; XT=()
  local t
  for t in ${1//+/ }; do
    if [[ $t =~ ^s([0-9]+)g([0-9]+)$ ]]; then S=${BASH_REMATCH[1]}; G=${BASH_REMATCH[2]}       # 3x3 的格子寫法 s20g40
    elif [[ $t =~ ^s([0-9]+)$ ]]; then S=${BASH_REMATCH[1]}
    elif [[ $t =~ ^g([0-9]+)$ ]]; then G=${BASH_REMATCH[1]}
    else
      case "$t" in
        lowres|lres2|lres3|geo50|coarse|coarse5|sbox|pbw|densenf|densepl|densepl2|densedo|densedf|densepl2nd|denserg|pcs|pcsf|sea3d|sea3dg|sea3dh|sea3df|sea3dx|sea3dw|sea3dv|sea3du|sea3dt|seaback|seabackg|seabackh|seabackf|seabackx|seabackw|seabackv|seabacku|seabackt|seafl|seafl2|seaflb|seaflbl|seafront|seanop|np16|lr050|mvu|mvugrow|mvugnd|tri|trihf|trist|trigate|tribh|hfd|vcb|sbp|bpf|dense|sni|trimask|cmflat|r2|r2free|r2ent0|r2w|r2wl) XT+=("$t") ;;
        nogate|nohf|noip|nonm|nonp|nomg|nol2|nopx|nohp|mge1|log0|geo8|capfc|mgtrim|mgl2|mgtex|mgrel|mgline|mgpx|fp16|cskip|pxdel|pxabs|pxdelf|pxabsf|nodo|seafl3|notrim|vccx|vcvm|cadr|vwa|mgvc|vcva|srres|capres|lrhold|nob|entsg|tex|rmv|rmvr|rkvr|isgc|isg|a999|a1|thid|capland0|shw|cab|caa|nodist|noent|sh1|capmono|maskmono|seacapa|unseen|hub|tsat2|tsat3i|csg) XT+=("$t") ;;
        vpcr[0-9]*) [[ $t =~ ^vpcr[0-9]+$ ]] || { echo "⛔ 寫法：vpcr<k>（每次增生事件把最新 V/C 最低的 k% 搬走）"; return 2; }; XT+=("$t") ;;
        noev[0-9]*|sink[0-9]*) [[ $t =~ ^(noev|sink)[0-9]+$ ]] || { echo "⛔ 寫法：noev<k>／sink<p>"; return 2; }; XT+=("$t") ;;
        sinkh[0-9]*) [[ $t =~ ^sinkh[0-9]+$ ]] || { echo "⛔ 寫法：sinkh<H>"; return 2; }; XT+=("$t") ;;
        v4f|v5|dsf) XT+=("$t") ;;
        bwc2|bwc5|ps) XT+=("$t") ;;
        ic[0-9]*) [[ $t =~ ^ic[0-9]+$ ]] || { echo "⛔ 寫法：ic<k>（起點按平均 cap k x 10 萬重產；例 ic15、ic18）"; return 2; }; XT+=("$t") ;;
        app[0-9]*) [[ $t =~ ^app[0-9]+$ ]] || { echo "⛔ 寫法：app<k>（增生結束後 SH 底色／高階 SH／不透明度 lr x k/10）"; return 2; }; XT+=("$t") ;;
        mlf[0-9]*) [[ $t =~ ^mlf[0-9]+$ ]] || { echo "⛔ 寫法：mlf<k>（位置 lr 最小值＝k x 1e-7；預設 6.4e-7）"; return 2; }; XT+=("$t") ;;
        lgeo[0-9]*) [[ $t =~ ^lgeo[0-9]+$ ]] || { echo "⛔ 寫法：lgeo<k>（最後 25% 法向／dist 改每 k 步）"; return 2; }; XT+=("$t") ;;
        ar[0-9]*) [[ $t =~ ^ar[0-9]+$ ]] || { echo "⛔ 寫法：ar<k>（MCMC 每次增生 x k/100；預設 105）"; return 2; }; XT+=("$t") ;;
        lrx[0-9]*) [[ $t =~ ^lrx[0-9]+$ ]] || { echo "⛔ 寫法：lrx<k>（位置／SH 底色／不透明度／尺度／旋轉 lr x k/100）"; return 2; }; XT+=("$t") ;;
        mlr[0-9]*) [[ $t =~ ^mlr[0-9]+$ ]] || { echo "⛔ 寫法：mlr<k>（位置 lr 初值＝k x 1e-6；最小值不變）"; return 2; }; XT+=("$t") ;;
        lr3e[0-9]*) [[ $t =~ ^lr3e[0-9]+$ ]] || { echo "⛔ 寫法：lr3e<P>（lres3 三段等分到 P%：P/3、2P/3、P）"; return 2; }; XT+=("$t") ;;
        fres[0-9]*) [[ $t =~ ^fres[0-9]+$ ]] || { echo "⛔ 寫法：fres<P>（lres3 的全解析度提前到全長 P%；預設 75）"; return 2; }; XT+=("$t") ;;
        mgu[0-9]*) [[ $t =~ ^mgu[0-9]+$ ]] || { echo "⛔ 寫法：mgu<P>（最後一次合併在全長 P%，額度不變；預設 90）"; return 2; }; XT+=("$t") ;;
        mgr[0-9]*) [[ $t =~ ^mgr[0-9]+$ ]] || { echo "⛔ 寫法：mgr<P>（合併額度 2% 線性升到不設限、最後一次合併在全長的 P%）"; return 2; }; XT+=("$t") ;;
        tl[0-9]*) [[ $t =~ ^tl[0-9]+$ ]] || { echo "⛔ 寫法：tl<k>（時間軸：每 k x 1000 步存中間檔；診斷用）"; return 2; }; XT+=("$t") ;;
        denseor) XT+=("$t") ;;
        hubd[0-9]*) [[ $t =~ ^hubd[0-9]+$ ]] || { echo "⛔ 寫法：hubd<k>（Huber 固定 δ＝k/1000，取代 L1；L2 要關就另加 nol2）"; return 2; }; XT+=("$t") ;;
        c[0-9]*) [[ $t =~ ^c[0-9]+$ ]] || { echo "⛔ 寫法：c<k>（平均 cap＝k x 10 萬，照 SfM 點數分配到各塊；c30＝平均 3M）"; return 2; }; XT+=("$t") ;;
        nprn[0-9]*) [[ $t =~ ^nprn[0-9]+$ ]] || { echo "⛔ 寫法：nprn<k>（窄角度面元的逐顆單目法向先驗，權重 0.0125 x k）"; return 2; }; XT+=("$t") ;;
        shn[0-9]*) [[ $t =~ ^shn[0-9]+(e[0-9]+)?$ ]] || { echo "⛔ 寫法：shn<k>[e<n>]（角度窄的高階 SH 每個畫面內步收縮 k/100；e<n>＝每 n 步做一次，預設 4）"; return 2; }; XT+=("$t") ;;
        regvis) XT+=("$t") ;;
        aih|xc|frg|nzm|pxl|m39|aihh) XT+=("$t") ;;   # ★ 11-21 純數學化簡（紀錄/實驗分析/39）
        mq[0-9]*) [[ $t =~ ^mq[0-9]+$ ]] || { echo "⛔ 寫法：mq<k>（合併額度＝每次事件 N 的 k%；100＝不設額度）"; return 2; }; XT+=("$t") ;;
        npri[0-9]*) [[ $t =~ ^npri[0-9]+d?$ ]] || { echo "⛔ 寫法：npri<k>[d]（單目法向先驗，權重 0.0125 x k；d＝也套在深度法向上）"; return 2; }; XT+=("$t") ;;
        coarse5c[0-9]*) [[ $t =~ ^coarse5c[0-9]+(f[0-9]+)?$ ]] || { echo "⛔ 寫法：coarse5c<k 步>[f<拆分百分比>]（例 coarse5c30、coarse5c30f50）"; return 2; }; XT+=("$t") ;;
        rs[0-9]) XT+=("$t") ;;
        ncs[0-9]*) [[ $t =~ ^ncs[0-9]+$ ]] || { echo "⛔ 寫法：ncs<k>（完全沒有幾何約束的顆粒每個閘門視窗往下沉 k 像素長度）"; return 2; }; XT+=("$t") ;;
        v5s[0-9]*) [[ $t =~ ^v5s[0-9]+$ ]] || { echo "⛔ 寫法：v5s<k>（軟化：x max((1-phi)^k, 0.01)）"; return 2; }; XT+=("$t") ;;
        v5e[0-9]*) [[ $t =~ ^v5e[0-9]+$ ]] || { echo "⛔ 寫法：v5e<k>（每 k 步投一次）"; return 2; }; XT+=("$t") ;;
        r2c[0-9]*|r2s[0-9]*) [[ $t =~ ^r2[cs][0-9]+$ ]] || { echo "⛔ 寫法：r2c<NN>／r2s<NN>（例 r2c50、r2s50）"; return 2; }; XT+=("$t") ;;
        tricap[0-9]*) [[ $t =~ ^tricap[0-9]+(p[0-9]+)?(m[0-9]+(p[0-9]+)?)?g?$ ]] || { echo "⛔ tricap 寫法：tricap<W>[m<N>][g]（例 tricap2、tricap0p5m3、tricap0p5m1p5、tricap2g）"; return 2; }; XT+=("$t") ;;
        ag[0-9]*) [[ $t =~ ^ag[0-9]+(p[0-9]+)?$ ]] || { echo "⛔ 寫法：ag<k>（absgrad 母點抽樣權重；ag0＝關、ag1、ag4；預設 2）"; return 2; }; XT+=("$t") ;;
        cmflat[0-9]) XT+=("$t") ;;
        shd[0-3]) XT+=("$t") ;;
        shb[0-9]*) [[ $t =~ ^shb[0-9]+$ ]] || { echo "⛔ 寫法：shb<k>（SH 真正的低維參數化：DC＋高階 k−1 維基底係數；紀錄/實驗分析/40 §1.6）"; return 2; }; XT+=("$t") ;;
        shp[0-9]*) [[ $t =~ ^shp[0-9]+$ ]] || { echo "⛔ 寫法：shp<k>（SH 投影到相機幾何算出的前 k 維可觀測子空間，k=1..16；紀錄/實驗分析/40）"; return 2; }; XT+=("$t") ;;
        eb[0-9]*) [[ $t =~ ^eb[0-9]+$ ]] || { echo "⛔ 寫法：eb<k>（二元熵雙向段權重＝k/1000；現行 8）"; return 2; }; XT+=("$t") ;;
        tfr[0-9]*) [[ $t =~ ^tfr[0-9]+$ ]] || { echo "⛔ 寫法：tfr<k>（trim 從總步數的 k% 才開始；預設 1000 步）"; return 2; }; XT+=("$t") ;;
        tmp[0-9]*) [[ $t =~ ^tmp[0-9]+$ ]] || { echo "⛔ 寫法：tmp<k>（trim 時當下解析度每視角 < k px 的不剪）"; return 2; }; XT+=("$t") ;;
        og[0-9]*) [[ $t =~ ^og[0-9]+$ ]] || { echo "⛔ 寫法：og<k>（面元核心飽和：不透明度 x k/10，例 og20＝x2）"; return 2; }; XT+=("$t") ;;
        ise[0-9]*) [[ $t =~ ^ise[0-9]+$ ]] || { echo "⛔ 寫法：ise<k>（重要性抽樣混 k% 均勻；預設 30）"; return 2; }; XT+=("$t") ;;
        nodense) XT+=("$t") ;;
        shi[0-9]*) [[ $t =~ ^shi[0-9]+$ ]] || { echo "⛔ 寫法：shi<k>（高階 SH 每 k 步更新一次；預設 16）"; return 2; }; XT+=("$t") ;;
        ptr[0-9]*) [[ $t =~ ^ptr[0-9]+$ ]] || { echo "⛔ 寫法：ptr<k>（每次 trim 剪 k%；預設 10）"; return 2; }; XT+=("$t") ;;
        tlate[0-9]*) [[ $t =~ ^tlate[0-9]+$ ]] || { echo "⛔ 寫法：tlate<k>（增生期結束後 V/C trim 繼續到 90%，每次剪 k 千分之；例 tlate25＝2.5%）"; return 2; }; XT+=("$t") ;;
        thk[0-9]*) [[ $t =~ ^thk[0-9]+$ ]] || { echo "⛔ 寫法：thk<k>（固定厚度＝k/100 x 面內較短的尺度；thk30＝0.3）"; return 2; }; XT+=("$t") ;;
        di[0-9]*) [[ $t =~ ^di[0-9]+$ ]] || { echo "⛔ 寫法：di<步>（MCMC 增生事件間隔；預設 150）"; return 2; }; XT+=("$t") ;;
        *) echo "⛔ 不認得的元件 $t（s<NN>／g<NN>／s<NN>g<NN>／lowres／coarse／np16／lr050／mvu／mvugrow／mvugnd／tri／trihf／trist／trigate／tribh／hfd／vcb／sbp／bpf／tricap<W>／dense／sni／trimask／cmflat／r2／r2c<NN>／r2s<NN>／r2free／r2ent0／r2w／r2wl／nogate／nohf／noip／nonm／nonp／nomg／nol2／nopx／nohp／mge1／log0／geo8／capfc／mgtrim／mgl2／mgtex／mgrel／mgline／mgpx／fp16／cskip／pxdel／pxabs／pxdelf／pxabsf／noev<k>／sink<p>）"; return 2 ;;
      esac
    fi
  done
  FAM="g44tn_s${S}g${G}$(IFS=; echo "${XT[*]:-}")_"
  LBL="${S}k增生${G}"
  for t in "${XT[@]:-}"; do
    case "$t" in tl[0-9]*) LBL+="時間軸每${t#tl}k存檔" ;; hubd[0-9]*) LBL+="Huber固定δ${t#hubd}千分之" ;; denseor) LBL+="稠密起點拿掉凹槽空氣點GT診斷" ;; c[0-9]*) LBL+="平均cap${t#c}0萬" ;; nprn[0-9]*) LBL+="窄角度面元單目法向x${t#nprn}" ;; shd[0-3]) LBL+="SH${t#shd}階" ;; shp[0-9]*) LBL+="SH可觀測${t#shp}維" ;; shb[0-9]*) LBL+="SH低維參數${t#shb}維" ;; thk[0-9]*) LBL+="固定厚度比例${t#thk}%" ;; nodense) LBL+="拿掉稠密起點(SfM起點)" ;; shi[0-9]*) LBL+="高階SH每${t#shi}步更新" ;; ptr[0-9]*) LBL+="每次trim剪${t#ptr}%" ;; tlate[0-9]*) LBL+="增生期後V/C trim到90%每次${t#tlate}千分之" ;; ise[0-9]*) LBL+="抽樣混${t#ise}%均勻" ;; og[0-9]*) LBL+="面元核心飽和x${t#og}/10" ;; tmp[0-9]*) LBL+="trim解析度感知${t#tmp}px" ;; tfr[0-9]*) LBL+="trim從${t#tfr}%開始" ;; eb[0-9]*) LBL+="二元熵雙向段權重${t#eb}e-3" ;; di[0-9]*) LBL+="增生事件每${t#di}步" ;; shn[0-9]*) LBL+="角度窄高階SH收縮${t#shn}" ;; regvis) LBL+="正則只算畫面內" ;; aih) LBL+="反單應交點" ;; xc) LBL+="幾何配對遮罩" ;; frg) LBL+="逐顆正則融合" ;; nzm) LBL+="雜訊同分布化簡" ;; pxl) LBL+="像素下限線性化" ;; aihh) LBL+="反單應齊次少歸約" ;; m39) LBL+="純數學化簡五項" ;; nodo) LBL+="海面起點不去下方離群" ;; ag[0-9]*) LBL+="absgrad權重${t#ag}" ;; cmflat[0-9]) LBL+="上限只罰躺平門檻0.${t#cmflat}" ;; seafl3) LBL+="浮塊收回不受水面SfM保護1格" ;; mgr[0-9]*) LBL+="合併漸強到${t#mgr}%" ;; fres[0-9]*) LBL+="全解析度從${t#fres}%起" ;; bwc2) LBL+="反向截斷0.002" ;; ps) LBL+="固定步數設定也照比例縮" ;; ic[0-9]*) LBL+="起點照平均cap${t#ic}0萬重產" ;; ar[0-9]*) LBL+="增生倍率${t#ar}/100" ;; app[0-9]*) LBL+="增生後外觀lr乘${t#app}/10" ;; mlf[0-9]*) LBL+="位置lr最小值${t#mlf}e-7" ;; lgeo[0-9]*) LBL+="最後25%幾何每${t#lgeo}步" ;; lrx[0-9]*) LBL+="lr乘${t#lrx}/100" ;; mlr[0-9]*) LBL+="位置lr初值${t#mlr}e-6" ;; lr3e[0-9]*) LBL+="低解析度三段等分到${t#lr3e}%" ;; bwc5) LBL+="反向截斷0.005" ;; mgu[0-9]*) LBL+="合併到${t#mgu}%停" ;; mq[0-9]*) LBL+="合併額度${t#mq}%" ;; lowres) LBL+="低解析度" ;; lres2) LBL+="低解析度加長" ;; lres3) LBL+="低解析度三段" ;; geo50) LBL+="幾何步半解析度" ;; coarse) LBL+="coarse起點" ;; coarse5) LBL+="新底5coarse起點" ;; coarse5c*) LBL+="新底5coarse${t#coarse5c}起點" ;; npri*d) _k=${t#npri}; LBL+="單目法向先驗x${_k%d}含深度法向" ;; npri*) LBL+="單目法向先驗x${t#npri}" ;; sbox) LBL+="精確盒跳過" ;; pbw) LBL+="逐warp配對位元" ;; densenf) LBL+="稠密起點不撒空中點" ;; densepl) LBL+="稠密起點平面補點" ;; densepl2) LBL+="稠密起點平面另算名額" ;; densedo) LBL+="稠密起點去下方離群" ;; densedf) LBL+="稠密起點空中補點換陸地" ;; densepl2nd) LBL+="稠密起點平面另算名額不去離群" ;; denserg) LBL+="稠密起點現行程式重產" ;; sea3d) LBL+="海面物件錨定層" ;; sea3dg) LBL+="海面物件長過錨定層" ;; sea3dh) LBL+="海面物件水平SfM海平面錨定層" ;; sea3df) LBL+="海面物件水平加遠海分層錨定層" ;; sea3dx) LBL+="海面物件水平加遠海加外推錨定層" ;; sea3dw) LBL+="水體自動高度補空洞帶外推沿用邊緣錨定層" ;; sea3dv) LBL+="水體v7外推小磚紋理取樣錨定層" ;; sea3du) LBL+="水體v8不外推補交界不看顏色錨定層" ;; sea3dt) LBL+="水體v9後面深度不當反證錨定層" ;; seabackt) LBL+="水體v9寬遮罩上限" ;; seabacku) LBL+="水體v8寬遮罩上限" ;; seabackv) LBL+="水體v7寬遮罩上限" ;; seaflb) LBL+="水面下浮塊也收回" ;; seabackw) LBL+="水體v6寬遮罩上限" ;; seabackx) LBL+="海面水平加遠海外推寬遮罩上限" ;; seabackh) LBL+="海面水平寬遮罩上限" ;; seabackf) LBL+="海面水平加遠海寬遮罩上限" ;; seaback) LBL+="海面寬遮罩上限" ;; seabackg) LBL+="海面長過寬遮罩上限" ;; seafl) LBL+="海面孤立浮塊收回" ;; seafl2) LBL+="海面浮塊收回放寬到2格3格" ;; seaflbl) LBL+="水面下收回含陸地底下" ;; seafront) LBL+="海面窄遮罩罰前面" ;; seanop) LBL+="海面格非母點" ;; pcs) LBL+="海面平面上限" ;; pcsf) LBL+="海面與立面平面上限" ;; np16) LBL+="鄰域平面" ;; lr050) LBL+="lr減半" ;; mvu) LBL+="合併地下" ;;
      mvugrow) LBL+="合併地下只增生期" ;; mvugnd) LBL+="合併地下只貼地" ;;
      tri) LBL+="校正深度" ;; trihf) LBL+="校正深度補洞2%" ;; trist) LBL+="校正深度不能看穿2%" ;; trigate) LBL+="校正深度閘門收緊" ;; tribh) LBL+="只擋後面增生" ;; hfd) LBL+="需求地圖補貨" ;; vcb) LBL+="落後計價剪枝" ;; sbp) LBL+="落後計價抽母點" ;; bpf) LBL+="計價只算躺平" ;;
      tricap*) LBL+="逐貢獻深度上限${t#tricap}" ;;
      dense) LBL+="稠密初始化" ;; sni) LBL+="SfM法向起點" ;; trimask) LBL+="校正深度遮罩" ;; cmflat) LBL+="上限只罰躺平" ;; r2) LBL+="兩輪" ;; r2c*) LBL+="第一輪名額${t#r2c}" ;;
      r2s*) LBL+="S1佔${t#r2s}" ;; r2free) LBL+="不限出身" ;; r2ent0) LBL+="第二輪熵關" ;; r2w) LBL+="只留窗口不開第二輪" ;; r2wl) LBL+="只關第二輪增生留後段弱熵" ;;
      nogate) LBL+="拿掉閘門" ;; nohf) LBL+="拿掉補洞" ;; noip) LBL+="拿掉面內增生" ;; nonm) LBL+="拿掉法向" ;; nonp) LBL+="拿掉鄰域平面" ;;
      nomg) LBL+="拿掉合併" ;; nol2) LBL+="拿掉L2" ;; nopx) LBL+="拿掉點精靈下限" ;; nohp) LBL+="拿掉刪死顆粒" ;; mge1) LBL+="合併只併誤差0.1" ;; log0) LBL+="不記log" ;; geo8) LBL+="dist每8步" ;; capfc) LBL+="只補前面" ;; mgtrim) LBL+="合併配對只刪不併" ;; mgl2) LBL+="合併L2不透明度" ;; mgtex) LBL+="合併只在平滑區" ;; mgrel) LBL+="合併名額交給搬家" ;; mgline) LBL+="線狀合併" ;; mgpx) LBL+="合併像素門檻" ;; fp16) LBL+="完整路徑每16步" ;; cskip) LBL+="C區不跑" ;; notrim) LBL+="拿掉V/C剪枝" ;; vccx) LBL+="V/C成本只算實際評估配對" ;; vcvm) LBL+="V/C價值只算計分像素" ;; cadr) LBL+="依最新成本往便宜處增生" ;; vwa) LBL+="視角依塊內計分比例加權" ;; srres) LBL+="尺度正則隨解析度平方" ;; capres) LBL+="cap隨解析度分段放" ;; lrhold) LBL+="位置lr保持到全解析度" ;; nob) LBL+="B區當不計分(Mega-NeRF/HUG式)" ;; tex) LBL+="面內亮度漸變" ;; rmv) LBL+="trim判準移除影響R除以C" ;; rmvr) LBL+="trim判準只看移除影響R" ;; rkvr) LBL+="trim判準VC與移除影響名次平均" ;; isgc) LBL+="視角不偏重要性抽樣含成本" ;; isg) LBL+="視角不偏重要性抽樣" ;; a999) LBL+="alpha上限0.999" ;; thid) LBL+="剪畫面內沒被算到的" ;; capland0) LBL+="拿掉陸地深度上限只留海面" ;; shw) LBL+="SH視角項秩1白色" ;; a1) LBL+="alpha上限1" ;; cab) LBL+="C區當B要求透明" ;; nodist) LBL+="拿掉深度失真Ldist" ;; noent) LBL+="拿掉二元熵" ;; sh1) LBL+="高階SH每步更新" ;; capmono) LBL+="深度上限改用單目深度" ;; maskmono) LBL+="塊外遮罩改用單目深度判" ;; seacapa) LBL+="解析海面上限" ;; unseen) LBL+="刪掉整個epoch沒被看到的" ;; hub) LBL+="Huber取代L1加L2" ;; csg) LBL+="CSG取代L1加L2" ;; tsat2) LBL+="提前終止放寬到1e-2混完才停" ;; tsat3i) LBL+="提前終止放寬到1e-3混完才停" ;; caa) LBL+="C區當A照常計分" ;; entsg) LBL+="二元熵一開始就雙向(SuGaR式)" ;; mgvc) LBL+="合併優先低V/C" ;; vcva) LBL+="V/C價值只算A區" ;; vpcr*) LBL+="搬走V/C最低${t#vpcr}%" ;; pxdel) LBL+="點精靈刪除" ;; pxabs) LBL+="點精靈吸收" ;; pxdelf) LBL+="點精靈全解析度才刪" ;; pxabsf) LBL+="點精靈全解析度才吸收" ;; noev*) LBL+="不准往上每${t#noev}步投票" ;; sinkh*) LBL+="只沉離下方${t#sinkh}px以上" ;; sink*) LBL+="沒證據往下沉${t#sink}px" ;; v4f) LBL+="v4只投浮塊票" ;; v5) LBL+="v5每步累積浮塊票" ;; v5e*) LBL+="v5每${t#v5e}步累積浮塊票" ;; v5s*) LBL+="v5軟化k${t#v5s}" ;; ncs*) LBL+="無約束往下沉${t#ncs}px" ;; rs[0-9]) LBL+="校正深度斜率級放寬到${t#rs}" ;; dsf) LBL+="閘門SfM備援" ;; esac
  done
}

if [ "$1" = eval ]; then
  B=${2:?塊}; TAG=${3:?標籤}; shift 3
  # TUNE_BASE／TUNE_BASE_LBL＝評估的基準跑次與名稱（預設新基準 30k；11-10 3x3 改建在新基準＋鄰域平面上 => 基準換成 30k 的鄰域平面臂）
  # ★ 11-20 收尾（使用者「都用我們最終設定」）：不再固定帶「新基準30k」「A+dist4」兩個舊參考列（跑次已刪）；TUNE_REFS=1 才帶。
  #   TUNE_BASE 必填（＝對照跑次，例：現行配方）。
  [ -n "${TUNE_BASE:-}" ] || { echo "⛔ eval 要給 TUNE_BASE（對照跑次）與 TUNE_BASE_LBL"; exit 2; }
  BASE=$TUNE_BASE; BLBL=${TUNE_BASE_LBL:-對照}
  R=(); ARGS=("$BLBL=$BASE"); SW=($BASE)
  if [ "${TUNE_REFS:-0}" = 1 ]; then
    [ "$BASE" = "$NB_RUN" ] || { ARGS+=(新基準30k=$NB_RUN); SW+=($NB_RUN); }
    ARGS+=(A+dist4=$A_RUN); SW=($A_RUN "${SW[@]}")
  fi
  # TUNE_EXTRA="名稱=跑次 ..."：另外帶幾個現成跑次一起比（例：合併地下 v1＝g44s30ksfm10nbmvu_best1maskdistrfed10b4）
  for kv in ${TUNE_EXTRA:-}; do
    [ -d "outputs/${TUNE_ROOT:-lab}/${kv#*=}/blocks/block_$B" ] && { ARGS+=("$kv"); SW+=("${kv#*=}"); } || echo "⚠ 缺 $kv"
  done
  for a in "$@"; do
    parse "$a" || exit 2
    r=$FAM$SUF
    if [ -d outputs/${TUNE_ROOT:-lab}/$r/blocks/block_$B ]; then R+=($r); ARGS+=("$LBL=$r"); else echo "⚠ 缺 $a（$r）"; fi
  done
  # ★ 11-12 TUNE_NOSWAP=1：跳過換塊評測（要載約 4 GB 的合併模型；lab 被外部行程佔卡、共用卡時放不下）＝只算 CPU 那幾項
  if [ "${TUNE_NOSWAP:-0}" = 1 ]; then echo "[eval] TUNE_NOSWAP=1：跳過換塊評測（之後卡空時補）"
  else bash scripts/lab/task_full44.sh swap "$B" "${SW[@]}" "${R[@]}"; fi
  EVAL_ROOT=outputs/${TUNE_ROOT:-lab} EVAL_ONLY=${TUNE_EVAL_ONLY:-time,f1,ground,facade,orient,sea,smallobj} bash scripts/lab/eval_arms_lab.sh "$B" tune_${TAG}_b${B} "${ARGS[@]}"
  exit $?
fi

B=$1; ARM=${2:?臂}
# ★ 12-05 shba＝自動選 SH 維數（tools/sh_auto_k.py，累積能量 >= 97.5%）：換成對應的 shb<k> 再解析（MatrixCity => shb8、Mill-19 => shb10）
if [[ "+$ARM+" =~ \+shba\+ ]]; then
  _SB=${CITYGS_SH_BASIS:-}; [ -z "$_SB" ] && [ -z "${CITYGS_DATA:-}" ] && _SB=configs/sh_basis_matrixcity_aerial.npz
  [ -f "$_SB" ] || { echo "⛔ shba 找不到 SH 基底檔（CITYGS_SH_BASIS=$_SB）"; exit 2; }
  _SK=$(python3 tools/sh_auto_k.py "$_SB" 0.975 2>/dev/null || conda run -n gspl --no-capture-output python tools/sh_auto_k.py "$_SB" 0.975 2>/dev/null | tail -1)
  [[ "$_SK" =~ ^[0-9]+$ ]] || { echo "⛔ shba 算不出維數（$_SB）"; exit 2; }
  ARM=$(echo "+$ARM+" | sed "s/+shba+/+shb$_SK+/; s/^+//; s/+\$//")
  echo "[shba] 自動選 SH 維數：$_SB => shb$_SK（累積能量 >= 97.5%）"
fi
parse "$ARM" || exit 2
ST=$((S * 1000))
XA=(--model.density.init_args.densify_until_iter $((ST * G / 100))
    --model.density.init_args.merge_until_iter $((ST * 9 / 10)))
ENVX=()
R2C=70; R2S=60
for t in "${XT[@]:-}"; do
  case "$t" in r2c*) R2C=${t#r2c} ;; r2s*) R2S=${t#r2s} ;; r2free|r2ent0|r2w|r2wl)
    [[ " ${XT[*]} " =~ \ r2\  ]] || { echo "⛔ $t 要和 r2 一起用"; exit 2; } ;; esac
done
if [[ " ${XT[*]} " =~ \ r2[cs][0-9] ]] && ! [[ " ${XT[*]} " =~ \ r2\  ]]; then echo "⛔ r2c／r2s 要和 r2 一起用"; exit 2; fi
for t in "${XT[@]:-}"; do
  case "$t" in
    lowres) XA+=(--model.train_res_schedule "$((ST / 4)):0.5,$((ST / 2)):0.75" --model.metric.init_args.lambda_dist_lowres 0) ;;
    # ★ 11-17 使用者「53 倍再壓低 2 倍」的候選③④：lres2＝0.5 到 40%、0.75 到 70%（平均像素 0.57；lowres 0.70）；
    #   lres3＝0.35 到 25%、0.5 到 50%、0.75 到 75%（平均像素 0.48）；兩者都取代 lowres、低解析度期一樣不算 dist（10-24 DashGaussian a=4 的教訓）。
    #   geo50＝每 8 步的幾何步（法向＋深度上限＋閘門＋dist）用 0.5 倍解析度（model.geo_res_scale；dist 照算、權重不變）
    lres2|lres3) [[ " ${XT[*]} " =~ \ lowres\  ]] && { echo "⛔ $t 取代 lowres，不能一起寫"; exit 2; }
            if [ "$t" = lres2 ]; then XA+=(--model.train_res_schedule "$((ST * 4 / 10)):0.5,$((ST * 7 / 10)):0.75" --model.metric.init_args.lambda_dist_lowres 0)
            else _FR=75; for _u in "${XT[@]}"; do case "$_u" in fres[0-9]*) _FR=${_u#fres} ;; esac; done
                 (( _FR > 50 && _FR <= 100 )) || { echo "⛔ fres$_FR 要在 51～100（0.5 倍那段到 50% 為止）"; exit 2; }
                 XA+=(--model.train_res_schedule "$((ST / 4)):0.35,$((ST / 2)):0.5,$((ST * _FR / 100)):0.75" --model.metric.init_args.lambda_dist_lowres 0); fi ;;
    # ★ 12-06 Gemini「排程對齊」（使用者貼）：17k 的增生在 70% 結束、全解析度 75% 才開始、合併到 90% => fres<P>＝lres3 的全解析度提前到 P%；
    #   mgu<P>＝最後一次合併在 P%（額度照舊，只改結束點；mgr 會連額度一起改）。
    fres[0-9]*) [[ " ${XT[*]} " =~ \ lres3\  ]] || { echo "⛔ fres 要和 lres3 一起寫"; exit 2; }
            [[ " ${XT[*]} " =~ \ lrhold\  ]] && { echo "⛔ fres 跟 lrhold 還沒對齊（lrhold 固定 75%）"; exit 2; } ;;
    # ★ 12-06 使用者「改 CUDA 的反向截斷也作」：lean 步 backward 配對權重 T·α < 0.002／0.005 不回傳梯度（渲染不變；要 12-06 的光柵器，lab 另編 bwc1206）
    bwc2|bwc5) XA+=(--model.renderer.init_args.bwd_wcut ${t#bwc}) ;;
    mgu[0-9]*) [[ " ${XT[*]} " =~ \ mgr[0-9] ]] && { echo "⛔ mgu 跟 mgr 不能一起寫"; exit 2; }
            XA+=(--model.density.init_args.merge_until_iter $((ST * ${t#mgu} / 100))) ;;
    geo50)  XA+=(--model.geo_res_scale 0.5) ;;
    # ★ 11-17 使用者「少顆數：加強合併算法的功能或參數」：新底的合併每次事件只准併 N 的 2%（merge_max_frac 0.02），
    #   但 6000 步起每次符合條件的互為最佳配對有 5～12 萬對、實際只併約 2.2 萬 => 額度是瓶頸。mq<k>＝額度 k%（100＝符合條件的全併）。
    # ★ 11-17 使用者「不設上限、符合條件就做，但強度一開始不要那麼高，給精修一點時間」：mgr<P>＝額度從 2% 線性升到不設限，最後一次合併在全長 P%
    mgr[0-9]*) XA+=(--model.density.init_args.merge_frac_ramp_to 1.0 --model.density.init_args.merge_until_iter $((ST * ${t#mgr} / 100))) ;;
    # ★ 11-18 使用者「讓它可以猜資訊不足的部分（全部內容，可能順便提升塔頂）」：
    #   regvis＝逐顆正則（opacity L1、scale、二元熵）只算畫面內顆粒（少被看到的顆粒正則不再被放大 N/k 倍）
    #   shn<k>＝看到的角度範圍窄的顆粒，高階 SH 每個畫面內步收縮 k/100（集中度門檻 r0 0.9）
    regvis) XA+=(--model.metric.init_args.reg_visible_only true) ;;
    # ★ 11-21 純數學化簡（紀錄/實驗分析/39；全部「逐位元相同／捨入等級／同分布」的改寫，本機驗證過；要 lab 重編光柵器）
    #   aih＝反單應交點（lean 步交點與梯度；renderer.inv_homog）、xc＝幾何配對遮罩（lean forward 的精確 warp 跳過；renderer.exact_strip_cull）
    #   frg＝逐顆熵＋尺度融合、權重 0 的 opacity L1 不算、遮罩合成用 where（metric.fused_reg）
    #   nzm＝MCMC 雜訊閘門比原始參數＋兩個切向量同分布（density.noise_math）、pxl＝px_floor 下限 GEMM 線性化＋解析度改變只平移（density.pxf_linear）
    #   m39＝五項全開
    aih) XA+=(--model.renderer.init_args.inv_homog true) ;;
    xc)  XA+=(--model.renderer.init_args.exact_strip_cull true) ;;
    frg) XA+=(--model.metric.init_args.fused_reg true) ;;
    nzm) XA+=(--model.density.init_args.noise_math true) ;;
    pxl) XA+=(--model.density.init_args.pxf_linear true) ;;
    aihh) XA+=(--model.renderer.init_args.aih_homog true) ;;   # ★ 11-21 晚 #9 齊次性（需要 aih 或 m39）
    m39) XA+=(--model.renderer.init_args.inv_homog true --model.renderer.init_args.exact_strip_cull true --model.metric.init_args.fused_reg true
              --model.density.init_args.noise_math true --model.density.init_args.pxf_linear true) ;;
    # ★ 11-19 nodo（使用者「試試」）：海面起點改用不去下方離群的版本（拆解：--drop_outliers 讓地下層 +0.18～+0.41；平面 v2＝另算名額＋去離群 +0.22～+0.40；
    #   PSNR 全打平）=> 起點目錄 <原名去 _crop>nd_crop（prep_fullscene_sea9.sh initnd 產）；只改起點，其他照舊
    nodo) [[ " ${XT[*]} " =~ \ sea3d[a-z]*\  ]] || { echo "⛔ nodo 要和 sea3d* 一起寫（只換海面起點）"; exit 2; } ;;
    # ★ 11-18 c<k>：平均 cap 改成 k x 10 萬（照 configs/cap_alloc_sfm_g44.json 的 SfM 分配權重；使用者「60k 3M 的當前最佳解」）
    c[0-9]*) CAPAVG=$(( ${t#c} * 100000 )) ;;
    # ★ 11-18 凹槽研究（診斷用）：tl<k>＝每 k x 1000 步存中間檔（時間軸）；denseor＝稠密起點拿掉凹槽空氣裡的點（用 GT 判，只供診斷；sfmfill_tri44orec_crop，tools/probe/recess_1118.py --write_clean_init）
    tl[0-9]*) _st=$(( ${t#tl} * 1000 )); export CITYGS_SAVE_ITERS="[$(seq -s, $_st $_st $(( ST - 1 )))]" ;;
    denseor) [ -f "$CDATA/sfmfill_tri44orec_crop/dup1/block_$B.ply" ] || [ "${CITYGS_DRY:-0}" = 1 ] \
              || { echo "⛔ 缺 sfmfill_tri44orec_crop/dup1/block_$B.ply（tools/probe/recess_1118.py --write_clean_init）"; exit 2; }
            ENVX+=(CITYGS_CROP_INIT=sfmfill_tri44orec_crop); CITYGS_DUP44=1 ;;
    # ★ 11-18 nprn<k>＝少視角處加強幾何先驗：觀看方向集中（窄角度）的面元，逐顆法向拉向投影中心的單目法向（權重 0.0125 x k；只算貼表面的）；自動開 sh_narrow_track
    nprn[0-9]*) _NP=$CDATA/normal_prior_mono
            [ -d "$_NP" ] || [ "${CITYGS_DRY:-0}" = 1 ] || { echo "⛔ 缺 $_NP（tools/make_mono_normals.py --blocks $B）"; exit 2; }
            XA+=(--model.metric.init_args.normal_prior_narrow_reg "$(awk -v k="${t#nprn}" 'BEGIN{printf "%g", 0.0125 * k}')" --model.metric.init_args.normal_prior_dir "$_NP"
                 --model.density.init_args.sh_narrow_track true) ;;
    shn[0-9]*) _k=${t#shn}; _e=4; [[ $_k == *e* ]] && { _e=${_k#*e}; _k=${_k%%e*}; }
            XA+=(--model.density.init_args.sh_narrow_kappa "$(python3 -c "print($_k/100)")" --model.density.init_args.sh_narrow_every "$_e") ;;
    mq[0-9]*) XA+=(--model.density.init_args.merge_max_frac "$(python3 -c "print(${t#mq}/100)")") ;;
    coarse) CK=outputs/lab/coarse_g44r48sh0_crop/blocks/block_$B/checkpoints/coarse_crop.ckpt
            [ -f "$CK" ] || { echo "⛔ 缺 $CK（task_coarse.sh crop）"; exit 2; }
            XA+=(--model.initialize_from "$CK" --model.overwrite_config false); ENVX+=(CITYGS_KEEP_CFG_RENDERER=1) ;;
    # ★ 11-16 A-1（Fable）：逐 warp 精確支撐盒跳過（forward＋backward；渲染逐位元相同、梯度只差加總順序；本機 lean 步 −7.8～−9%、完整路徑步 −4%）
    sbox)   XA+=(--model.renderer.init_args.skip_box true) ;;
    # ★ 11-16 A-3（Fable）：配對位元細到 8 個 warp（backward 逐 warp 跳）＋backward 近平面判準跟 forward 一樣（改到原本不一致的那些梯度）
    pbw)    XA+=(--model.renderer.init_args.bwd_pair_bit true --model.renderer.init_args.bwd_pair_bit_warp true) ;;
    # ★ 11-16 海面起點臂（Fable）：稠密起點拿掉空中隨機補點、名額改用凸包外也反投影的校正深度補（只動起點；tools/make_tri_dense_init.py --drop_fill --outside_hull）
    # ★ 11-17 平面物件（Fable 第三輪；使用者「作」）：
    #   densepl＝稠密起點拿掉空中隨機補點、改用平面外推深度（海面鋪滿、塔頂補在外推的牆面）反投影補滿（sfmfill_tri44pl_crop）
    #   pcs／pcsf＝深度上限補到平面外推深度的像素（海面／海面＋立面）；需要 tricap 開著（上限本身）
    # ★ 11-17 densepl2＝v2：陸地照原本稠密起點的密度，平面點另外用自己的名額與體素邊長（v1 平面佔掉名額、陸地變稀 => 地下 +0.2～0.5 層）
    densepl2) [[ " ${XT[*]} " =~ \ (dense|densenf|densepl)\  ]] && { echo "⛔ densepl2 不能和其他 dense* 起點一起寫"; exit 2; }
            [ -f "$CDATA/sfmfill_tri44pl2_crop/dup1/block_$B.ply" ] || [ "${CITYGS_DRY:-0}" = 1 ] \
              || { echo "⛔ 缺 sfmfill_tri44pl2_crop/dup1/block_$B.ply（tools/make_tri_dense_init.py --blocks $B --drop_fill --plane_dir estimated_depths_plane --plane_sep --out sfmfill_tri44pl2_crop）"; exit 2; }
            ENVX+=(CITYGS_CROP_INIT=sfmfill_tri44pl2_crop); CITYGS_DUP44=1 ;;
    # ★ 11-17 晚 拆解平面 v2 的陸地地下層變多（使用者「兩個都做」）：從新底 6 的稠密起點一次只改一項
    #   densedo＝只去下方離群點（--drop_outliers）；densedf＝只拿掉空中補點、名額給陸地反投影（--drop_fill，不開凸包外）；
    #   densepl2nd＝空中補點換成平面點（--drop_fill --plane_sep，＝v2 少了去離群）。另配 densepl2 不加平面上限 => 分出上限的份
    #   denserg＝新底 6 的起點用現行程式重產（不帶旗標；與原檔差一個亂數種子的程度）＝拆解臂的直接對照
    densedo|densedf|densepl2nd|denserg)
            [[ " ${XT[*]} " =~ \ (dense|densenf|densepl|densepl2|sea3d|densedo|densedf|densepl2nd|denserg)\  ]] && [ "$(printf '%s\n' "${XT[@]}" | grep -c -E '^(dense|densenf|densepl|densepl2|sea3d|densedo|densedf|densepl2nd|denserg)$')" -gt 1 ] \
              && { echo "⛔ $t 只能和一種起點一起寫"; exit 2; }
            case "$t" in densedo) _CD=sfmfill_tri44do_crop; _GA="--drop_outliers" ;; densedf) _CD=sfmfill_tri44df_crop; _GA="--drop_fill" ;;
                         densepl2nd) _CD=sfmfill_tri44pl2nd_crop; _GA="--drop_fill --plane_dir estimated_depths_plane --plane_sep" ;;
                         denserg) _CD=sfmfill_tri44chk_crop; _GA="" ;; esac   # 拆解的對照：現行程式不帶旗標重產（b4 與 11-10 原檔 37% 逐點相同、其餘差 2～5 mm、點數 −0.15%）
            [ -f "$CDATA/$_CD/dup1/block_$B.ply" ] || [ "${CITYGS_DRY:-0}" = 1 ] \
              || { echo "⛔ 缺 $_CD/dup1/block_$B.ply（tools/make_tri_dense_init.py $CDATA --blocks $B $_GA --out $_CD）"; exit 2; }
            ENVX+=(CITYGS_CROP_INIT=$_CD); CITYGS_DUP44=1 ;;
    # ★ 11-17 規格 6（海面物件）：sea3d＝起點用 sfmfill_tri44sea_crop（陸地＝v2、平面點只留立面、海面＝每個海面格一顆鋪磚）＋錨定的海面層，
    #   cap 另外加上鋪磚顆數（海面層有自己的名額）；seaback＝上限改用海面物件的寬遮罩與共識平面；seafront＝窄遮罩上罰比平面淺；seanop＝海面格上離開平面的不當母點
    # ★ 11-17 規格 6 v2：sea3dg／seabackg＝同 sea3d／seaback，但海面物件用 --grow 長過的 sea_object_v2（碼頭之間的水也蓋到）、起點 sfmfill_tri44sea2_crop
    # ★ 11-18 v3：sea3dh／seabackh＝海面改成水平面、高度＝全場景 SfM 水面中位（sea_object_v3、sfmfill_tri44sea3_crop）
    # ★ 11-18 v4：sea3df／seabackf＝v3（水平面）＋遠海分層（make_sea_object --far_levels 6；sea_object_v4、sfmfill_tri44sea4_crop）——全場景 b3 遠海變黑的修法
    # ★ 11-18 v5：sea3dx／seabackx＝v4＋外推海面（make_sea_object --far_fill：訓練鏡頭看不到的海平面鋪固定磚；sea_object_v5、sfmfill_tri44sea5_crop）
    # ★ 11-18 v6：sea3dw／seabackw＝水體自動高度（tools/water_bodies.py）＋補空洞帶（--gap）＋外推範圍由資料決定＋外推外觀沿用觀測邊緣（sea_object_v6、sfmfill_tri44sea6_crop）
    # ★ 11-18 v7：sea3dv／seabackv＝v6＋外推磚一律第 0 層小磚＋顏色抽樣自觀測海面磚（使用者選①紋理取樣；sea_object_v7、sfmfill_tri44sea7_crop；外推磚尺度 0.9 格）
    # ★ 11-18 α（使用者同意不外推）：sea3du／seabacku＝v6 去掉外推＋交界空洞帶不看顏色（--gap2；sea_object_v8、sfmfill_tri44sea8_crop）
    # ★ 11-18 v9：v8＋--gap3（海面上「可靠深度在平面後面」不當反證：港口煙團那幾格被錯深度擋掉；sea_object_v9、sfmfill_tri44sea9_crop）
    sea3d|sea3dg|sea3dh|sea3df|sea3dx|sea3dw|sea3dv|sea3du|sea3dt)  case "$t" in sea3dt) _SOD=sea_object_v9; _SID=sfmfill_tri44sea9_crop ;; sea3du) _SOD=sea_object_v8; _SID=sfmfill_tri44sea8_crop ;; sea3dv) _SOD=sea_object_v7; _SID=sfmfill_tri44sea7_crop; XA+=(--model.density.init_args.sea_fill_scale 0.9) ;; sea3dg) _SOD=sea_object_v2; _SID=sfmfill_tri44sea2_crop ;; sea3dh) _SOD=sea_object_v3; _SID=sfmfill_tri44sea3_crop ;; sea3df) _SOD=sea_object_v4; _SID=sfmfill_tri44sea4_crop ;; sea3dx) _SOD=sea_object_v5; _SID=sfmfill_tri44sea5_crop ;; sea3dw) _SOD=sea_object_v6; _SID=sfmfill_tri44sea6_crop ;; *) _SOD=sea_object; _SID=sfmfill_tri44sea_crop ;; esac
            [[ " ${XT[*]} " =~ \ nodo\  ]] && _SID=${_SID%_crop}nd_crop      # ★ 11-19 不去下方離群的海面起點
            # ★ 12-06 ic15：起點用平均 cap 1.5M 重產（make_tri_dense_init --cap_avg 1500000 --out <原目錄去 _crop>_ia15_crop）；
            #   原本的起點照預設平均 1M 產生 => c15 下只有 cap 的約 60%（11-23 容量量測已記，12-06 使用者「等結果都決定好再跑一次」）
            for _u in "${XT[@]}"; do case "$_u" in ic[0-9]*) _SID=${_SID%_crop}_ia${_u#ic}_crop ;; esac; done   # ★ 12-06 ic<k>（k＝平均 cap／10 萬）
            [[ " ${XT[*]} " =~ \ nodense\  ]] && _SID=sfmfill_nodense9nd_crop   # ★ 12-04 消融：陸地起點換回 SfM 起點（海面鋪磚照舊；tools/make_nodense_init.py）
            _SO=$CDATA/$_SOD; _SI=$CDATA/$_SID/dup1
            [[ " ${XT[*]} " =~ \ (dense|densenf|densepl|densepl2)\  ]] && { echo "⛔ sea3d 是自己的起點，不能和其他 dense* 一起寫"; exit 2; }
            [ "$(printf '%s\n' "${XT[@]}" | grep -c -E '^sea3d[ghfxwvut]?$')" -gt 1 ] && { echo "⛔ sea3d* 只能寫一個"; exit 2; }
            [ -f "$_SI/block_$B.ply" ] && [ -f "$_SI/block_${B}_sea.npy" ] || [ "${CITYGS_DRY:-0}" = 1 ] \
              || { echo "⛔ 缺海面物件或起點（tools/make_sea_object.py --blocks $B --masks；tools/make_tri_dense_init.py --blocks $B --drop_fill --plane_dir estimated_depths_plane --plane_sep --drop_outliers --sea_object sea_object --out sfmfill_tri44sea_crop）"; exit 2; }
            ENVX+=(CITYGS_CROP_INIT=$_SID); CITYGS_DUP44=1
            # ⚠ 11-17 冒煙抓到：lab 的系統 python3 沒有 numpy，原本的 `|| echo 0` 讓海面名額靜默變 0 => 改用 gspl、讀不到就停
            if [ -f "$_SI/block_${B}_sea.npy" ]; then
              SEA_EXTRA=$(conda run -n gspl --no-capture-output python -c "import numpy as np;print(int(np.load('$_SI/block_${B}_sea.npy').sum()))" | tail -1)
              [[ "$SEA_EXTRA" =~ ^[0-9]+$ ]] || { echo "⛔ 讀不到海面鋪磚數（$_SI/block_${B}_sea.npy => '$SEA_EXTRA'）"; exit 2; }
              [ "$SEA_EXTRA" -gt 0 ] || [ ! -f "$_SO/block_$B.npz" ] || { echo "⛔ b$B 有海面物件但起點沒有鋪磚（起點是舊的？重產 $_SI/block_$B.ply）"; exit 2; }
            else SEA_EXTRA=0; fi
            # ★ 11-17 全場景：沒有海的塊（make_sea_object 跳過、沒有 npz）=> 起點照用（陸地＝v2、沒有鋪磚），不開海面層
            if [ -f "$_SO/block_$B.npz" ] && [ "${SEA_EXTRA:-0}" -gt 0 ]; then
              XA+=(--model.density.init_args.sea_layer_file "$_SI/block_${B}_sea.npy" --model.density.init_args.sea_layer_obj "$_SO/block_$B.npz")
            else echo "[sea3d] b$B 沒有海面物件 => 起點照用、不開海面層"; SEA_EXTRA=0; fi ;;
    seaback|seabackg|seabackh|seabackf|seabackx|seabackw|seabackv|seabacku|seabackt) case "$t" in seabackt) _SOD=sea_object_v9 ;; seabacku) _SOD=sea_object_v8 ;; seabackv) _SOD=sea_object_v7 ;; seabackg) _SOD=sea_object_v2 ;; seabackh) _SOD=sea_object_v3 ;; seabackf) _SOD=sea_object_v4 ;; seabackx) _SOD=sea_object_v5 ;; seabackw) _SOD=sea_object_v6 ;; *) _SOD=sea_object ;; esac
            [[ " ${XT[*]} " =~ \ (pcs|pcsf)\  ]] && { echo "⛔ seaback 取代 pcs／pcsf（同一個 depth_cap_plane_dir），不能一起寫"; exit 2; }
            [[ " ${XT[*]} " =~ \ tricap ]] || { echo "⛔ seaback 要和 tricap 一起開"; exit 2; }
            # ★ 12-05 seacapa（解析海面上限）：同一個海面物件 block_<b>.npz 在訓練時直接算上限圖，不讀 cap_b<b>/ 逐張檔（internal/utils/sea_cap_analytic.py）
            if [[ " ${XT[*]} " =~ \ seacapa\  ]]; then
              if [ -f "$CDATA/$_SOD/block_$B.npz" ]; then
                XA+=(--model.metric.init_args.depth_cap_plane_obj $CDATA/$_SOD/block_$B.npz --model.metric.init_args.depth_cap_plane_kinds sea)
              else echo "[seaback] b$B 沒有海面物件 => 不加海面上限"; fi
            elif [ -d "$CDATA/$_SOD/cap_b$B" ]; then
              XA+=(--model.metric.init_args.depth_cap_plane_dir $CDATA/$_SOD/cap_b$B --model.metric.init_args.depth_cap_plane_kinds sea)
            else echo "[seaback] b$B 沒有海面物件的上限目錄 => 不加海面上限"; fi ;;
    # ★ 11-17 規格 6 v2 B：海面格上方 > 10 格距、離可靠 SfM > 10 格距的顆粒，增生事件時搬走、增生後刪（要和 sea3d／sea3dg 一起；沒有海的塊不生效）
    # ★ 11-18 seafl2（要和 seafl 一起寫）：港口浮塊（probe harbor_floaters_1118：v5 b3 海面格上方 706 顆全在 10 格以下、多數離 SfM < 10 格 => seafl 一顆都收不到）=> 放寬到高於 2 格、離 SfM > 3 格
    seafl2) [[ " ${XT[*]} " =~ \ seafl\  ]] || { echo "⛔ seafl2 要和 seafl 一起寫（只改門檻）"; exit 2; } ;;
    seacapa) [[ " ${XT[*]} " =~ \ seaback ]] || { echo "⛔ seacapa 要和 seaback*（例 seabackt）一起寫（只改海面上限圖從哪來）"; exit 2; } ;;
    # ★ 11-19 seafl3（要和 seafl 一起寫；取代 seafl2 的門檻）：保護用的可靠 SfM 拿掉水面上的點（海面格內、離水面 <= 1 格）＋上方 > 1 格＋離 SfM > 1 格
    #   （前提 labrun/seafl_premise_1119.py：60k 新底 8 b1 現行收 0、這版收上方 236.0k／237.8k m²、水面下 99.6k／99.9k m²）
    seafl3) [[ " ${XT[*]} " =~ \ seafl\  ]] || { echo "⛔ seafl3 要和 seafl 一起寫（只改門檻與保護點）"; exit 2; } ;;
    # ★ 11-18 seaflb：水面下 > 0.5 格、離 SfM > 門檻的自由顆粒也收回（v6 viewer 的暗色楔形 75% 在水面下 2～9 m）
    seaflb) [[ " ${XT[*]} " =~ \ seafl\  ]] || { echo "⛔ seaflb 要和 seafl 一起寫"; exit 2; }; XA+=(--model.density.init_args.sea_floater_below 0.5) ;;
    # ★ 11-18 seaflbl：水面下的收回不限海面格（陸地底下也收；v9 平視的白色針狀面元在陸地下 ~17 m）；要 seaflb
    seaflbl) [[ " ${XT[*]} " =~ \ seaflb\  ]] || { echo "⛔ seaflbl 要和 seaflb 一起寫"; exit 2; }; XA+=(--model.density.init_args.sea_floater_below_anywhere true) ;;
    seafl)  [[ " ${XT[*]} " =~ \ (sea3d|sea3dg|sea3dh|sea3df|sea3dx|sea3dw|sea3dv|sea3du|sea3dt)\  ]] || { echo "⛔ seafl 要和 sea3d* 一起寫"; exit 2; }
            _SOD=sea_object; for _v in g:v2 h:v3 f:v4 x:v5 w:v6 v:v7 u:v8 t:v9; do [[ " ${XT[*]} " =~ \ sea3d${_v%%:*}\  ]] && _SOD=sea_object_${_v#*:}; done
            [ -f "$CDATA/$_SOD/block_$B.npz" ] \
              && XA+=(--model.density.init_args.sea_floater_h 10 --model.density.init_args.sea_floater_sfm 10 --model.density.init_args.sea_layer_obj $CDATA/$_SOD/block_$B.npz) \
              && { [[ " ${XT[*]} " =~ \ seafl2\  ]] && XA+=(--model.density.init_args.sea_floater_h 2 --model.density.init_args.sea_floater_sfm 3) || true; } \
              && { [[ " ${XT[*]} " =~ \ seafl3\  ]] && XA+=(--model.density.init_args.sea_floater_h 1 --model.density.init_args.sea_floater_sfm 1 --model.density.init_args.sea_floater_excl_water 1) || true; } \
              || echo "[seafl] b$B 沒有海面物件 => 不收回" ;;
    seafront) XA+=(--model.metric.init_args.sea_front_reg 0.5 --model.metric.init_args.sea_front_margin 0.02 --model.metric.init_args.sea_front_dir $CDATA/sea_object/cap_b$B) ;;
    seanop) XA+=(--model.density.init_args.sea_noparent true --model.density.init_args.sea_layer_obj $CDATA/sea_object/block_$B.npz) ;;
    densepl) [[ " ${XT[*]} " =~ \ dense\  || " ${XT[*]} " =~ \ densenf\  ]] && { echo "⛔ densepl 與 dense／densenf 是不同起點，不能一起寫"; exit 2; }
            [ -f "$CDATA/sfmfill_tri44pl_crop/dup1/block_$B.ply" ] || [ "${CITYGS_DRY:-0}" = 1 ] \
              || { echo "⛔ 缺 sfmfill_tri44pl_crop/dup1/block_$B.ply（tools/make_plane_depth.py --blocks $B；tools/make_tri_dense_init.py --blocks $B --drop_fill --plane_dir estimated_depths_plane --out sfmfill_tri44pl_crop）"; exit 2; }
            ENVX+=(CITYGS_CROP_INIT=sfmfill_tri44pl_crop); CITYGS_DUP44=1 ;;
    pcs|pcsf) _PD=$CDATA/estimated_depths_plane
            [ -d "$_PD" ] || [ "${CITYGS_DRY:-0}" = 1 ] || { echo "⛔ 缺 $_PD（tools/make_plane_depth.py --blocks $B）"; exit 2; }
            [[ " ${XT[*]} " =~ \ tricap ]] || { echo "⛔ $t 要和 tricap（深度上限本身）一起開"; exit 2; }
            XA+=(--model.metric.init_args.depth_cap_plane_dir "$_PD" --model.metric.init_args.depth_cap_plane_kinds "$([ "$t" = pcs ] && echo sea || echo facade,sea)") ;;
    densenf) [[ " ${XT[*]} " =~ \ dense\  ]] && { echo "⛔ densenf 與 dense 是兩種起點，不能一起寫"; exit 2; }
            [ -f "$CDATA/sfmfill_tri44nf_crop/dup1/block_$B.ply" ] || [ "${CITYGS_DRY:-0}" = 1 ] \
              || { echo "⛔ 缺 sfmfill_tri44nf_crop/dup1/block_$B.ply（tools/make_tri_dense_init.py --blocks $B --drop_fill --outside_hull --out sfmfill_tri44nf_crop）"; exit 2; }
            ENVX+=(CITYGS_CROP_INIT=sfmfill_tri44nf_crop); CITYGS_DUP44=1 ;;
    # ★ 11-16 單目法向先驗（Fable H3；使用者「都做」）：完整路徑步加 w(1−|cos(渲染法向, 單目法向)|)，w＝0.0125 x k（同法向一致性的尺度）；
    #   先驗＝tools/make_mono_normals.py（校正深度不可靠、局部平面、深度在本張 SfM 範圍內的立面像素）
    npri*)  _NP=$CDATA/normal_prior_mono
            [ -d "$_NP" ] || [ "${CITYGS_DRY:-0}" = 1 ] || { echo "⛔ 缺 $_NP（tools/make_mono_normals.py --blocks $B）"; exit 2; }
            _k=${t#npri}; _k=${_k%d}
            XA+=(--model.metric.init_args.normal_prior_reg "$(awk -v k="$_k" 'BEGIN{printf "%g", 0.0125 * k}')" --model.metric.init_args.normal_prior_dir "$_NP")
            # ★ 11-17 npri<k>d：先驗也套在渲染深度算出的法向（Fable 第三輪過渡解法：壓掉轉正後的平行第二層）
            [[ $t == *d ]] && XA+=(--model.metric.init_args.normal_prior_depth 1.0) ;;
    # ★ 11-16 coarse 消融（使用者「對 coarse 抽幾個小塊作各階段長度／總長度／參數的消融，時間不超過新底 5」）：
    #   coarse5c<NN>[f<PP>] ＝ coarse NN k 步（CO5_RUN＝coarse5_s<NN>g70r48sh0）、裁塊拆到 PP% cap（預設 85；CO5_CROP_FRAC）
    coarse5c*) [[ $t =~ ^coarse5c([0-9]+)(f([0-9]+))?$ ]]
            CK=outputs/lab/coarse5_s${BASH_REMATCH[1]}g70r48sh0${BASH_REMATCH[3]:+_f${BASH_REMATCH[3]}}_crop/blocks/block_$B/checkpoints/coarse_crop.ckpt
            [ -f "$CK" ] || [ "${CITYGS_DRY:-0}" = 1 ] || { echo "⛔ 缺 $CK（CO5_STEPS／CO5_RUN／CO5_CROP_FRAC 跑 task_coarse.sh coarse5＋crop5）"; exit 2; }
            [[ " ${XT[*]} " =~ \ dense\  ]] && { echo "⛔ coarse 起點與 dense 不能一起寫"; exit 2; }
            XA+=(--model.initialize_from "$CK" --model.overwrite_config false); ENVX+=(CITYGS_KEEP_CFG_RENDERER=1) ;;
    # ★ 11-16 新底 5 版 coarse 起點（task_coarse.sh init5／coarse5／crop5；TUNE_COARSE5＝裁塊跑次名）
    coarse5) CK=outputs/lab/${TUNE_COARSE5:-coarse5_s10g70r48sh0_crop}/blocks/block_$B/checkpoints/coarse_crop.ckpt
            [ -f "$CK" ] || [ "${CITYGS_DRY:-0}" = 1 ] || { echo "⛔ 缺 $CK（task_coarse.sh crop5）"; exit 2; }
            [[ " ${XT[*]} " =~ \ dense\  ]] && { echo "⛔ coarse5 與 dense 是兩種起點，不能一起寫"; exit 2; }
            XA+=(--model.initialize_from "$CK" --model.overwrite_config false); ENVX+=(CITYGS_KEEP_CFG_RENDERER=1) ;;
    np16)   XA+=(--model.metric.init_args.surf_reg 0.01 --model.metric.init_args.surf_orient 1.0 --model.metric.init_args.surf_interval 16
                 --model.metric.init_args.surf_every 400) ;;
    lr050)  XA+=(--model.gaussian.init_args.optimization.means_lr_init 3.2e-05 --model.gaussian.init_args.optimization.means_lr_scheduler.init_args.lr_final 3.2e-07) ;;
    mvu|mvugrow|mvugnd)
            XA+=(--model.density.init_args.merge_vis_under true
                 --model.density.init_args.sfm_vis_behind_max 10 --model.density.init_args.sfm_vis_behind_max_above_nn 16)
            [ "$t" = mvugrow ] && XA+=(--model.density.init_args.merge_vis_under_harvest false)
            [ "$t" = mvugnd ] && XA+=(--model.density.init_args.merge_vis_under_ground true) ;;
    tri|trihf|trist|trigate|tribh|hfd|tricap*)
            _TD=$CDATA/estimated_depths_tri
            [ -d "$_TD" ] && [ -d "${_TD}_rel" ] || { echo "⛔ 缺 $_TD（先跑 tools/make_tri_depths.py）"; exit 2; }
            XA+=(--data.parser.depth_dir estimated_depths_tri --data.parser.depth_scale_name estimated_depth_scales_tri
                 --data.parser.depth_rel_dir estimated_depths_tri_rel)
            [ "$t" = trihf ] && XA+=(--model.density.init_args.hole_fill_margin 0.02 --model.density.init_args.hole_fill_frac 0.005)
            [ "$t" = trist ] && XA+=(--model.metric.init_args.depth_see_through_reg 0.5 --model.metric.init_args.depth_see_through_margin 0.02
                                     --model.metric.init_args.depth_see_through_hole 0 --model.metric.init_args.depth_see_through_interval 8)
            if [[ $t =~ ^tricap([0-9]+)(p([0-9]+))?(m([0-9]+)(p([0-9]+))?)?(g)?$ ]]; then
              _cw=${BASH_REMATCH[1]}; [ -n "${BASH_REMATCH[3]}" ] && _cw="$_cw.${BASH_REMATCH[3]}"
              if [ -n "${BASH_REMATCH[7]}" ]; then                     # m1p5＝1.5%（整數寫法的輸出與 11-11 前相同）
                _cm=$(awk -v a="${BASH_REMATCH[5]}" -v b="${BASH_REMATCH[7]}" 'BEGIN{printf "%g", (a + ("0." b)) / 100}')
              else
                _cm=$(printf '0.%02d' "${BASH_REMATCH[5]:-1}")
              fi
              XA+=(--model.metric.init_args.depth_cap_reg "$_cw" --model.metric.init_args.depth_cap_margin "$_cm" --model.metric.init_args.depth_cap_interval 8)
              [ -n "${BASH_REMATCH[8]}" ] && XA+=(--model.metric.init_args.depth_cap_until_iter $((ST * G / 100)))
            fi
            [ "$t" = hfd ] && XA+=(--model.density.init_args.hole_fill_demand true)
            [ "$t" = tribh ] && XA+=(--model.metric.init_args.depth_support_behind true --model.metric.init_args.depth_support_behind_margin 0.01
                                     --model.metric.init_args.depth_support_behind_max 0.05)
            [ "$t" = trigate ] && XA+=(--model.metric.init_args.depth_support_sfm_radius_nn 0 --model.metric.init_args.depth_support_sfm_radius 0
                                       --model.metric.init_args.depth_support_delta_front 0.03 --model.metric.init_args.depth_support_delta_back 0.015) ;;
    vcb)    XA+=(--model.renderer.init_args.trim_behind_price 1) ;;
    sbp)    XA+=(--model.density.init_args.sample_behind_price 1) ;;
    bpf)    XA+=(--model.renderer.init_args.behind_price_flat 0.8 --model.density.init_args.behind_price_flat 0.8) ;;
    dense)  _DD=${CITYGS_DENSE_DIR:-sfmfill_tri44_crop}   # ★ 11-23 CITYGS_DENSE_DIR＝換一份稠密起點（例：照較小的 cap 產生；task_mill19.sh MILL19_INIT_CAPAVG）
            [ -f "$CDATA/$_DD/dup1/block_$B.ply" ] || { echo "⛔ 缺稠密初始化 $CDATA/$_DD（tools/make_tri_dense_init.py --blocks $B）"; exit 2; }
            ENVX+=(CITYGS_CROP_INIT=$_DD); CITYGS_DUP44=1 ;;
    sni)    XA+=(--model.density.init_args.sfm_normal_init true) ;;
    trimask) [ -f "$CDATA/block_masks44_tri/block_$B/stats.json" ] || { echo "⛔ 缺校正深度遮罩 block_masks44_tri/block_$B"; exit 2; }
            ENVX+=(CITYGS_MASK_DIR=block_masks44_tri) ;;
    r2)     S1=$((ST * R2S / 100)); D1=$((S1 * 6 / 10)); D1=$((D1 / 100 * 100)); U2=$((S1 + (ST - S1) / 2)); U2=$((U2 / 100 * 100))
            XA+=(--model.density.init_args.densify_until_iter $D1 --model.density.init_args.merge_until_iter $S1
                 --model.density.init_args.round2_from $S1 --model.density.init_args.round2_densify_until $U2
                 --model.density.init_args.round2_cap_frac "$(awk -v c="$R2C" 'BEGIN{printf "%g", c / 100}')"
                 --model.metric.init_args.opacity_entropy_reg 0.004 --model.metric.init_args.opacity_entropy_both_from_iter $((S1 / 6))
                 --model.metric.init_args.opacity_entropy_both_reg 0.016
                 --model.metric.init_args.opacity_entropy_round2_from $S1 --model.metric.init_args.opacity_entropy_round2_reg 0.002)
            echo "[r2] 兩輪：S1 $S1（${R2S}%）｜第一輪增生到 $D1、顆數 ${R2C}% cap｜第二輪增生 $S1 → $U2｜合併只到 $S1" ;;
    r2free) XA+=(--model.density.init_args.round2_free true) ;;
    # ★ 11-13 規格 5 §2 配方瘦身：每個元件只關底的一項（旗標蓋在 NB／其他元件之後 => 後者勝）
    nogate) XA+=(--model.metric.init_args.depth_support false --model.density.init_args.geom_gate_sampling false) ;;
    nohf)   XA+=(--model.density.init_args.hole_fill_frac 0) ;;
    noip)   XA+=(--model.density.init_args.inplane_offset 0 --model.density.init_args.inplane_hold 0) ;;
    nonm)   XA+=(--model.metric.init_args.lambda_normal 0) ;;
    nonp)   [[ " ${XT[*]} " =~ \ np16\  ]] && { echo "⛔ nonp＝不帶 np16（兩個不能一起寫）"; exit 2; } ;;
    nomg)   XA+=(--model.density.init_args.merge_interval 0) ;;    # 整個合併關掉（merge_prune false 只是改成交給 relocation 搬，合併照做）
    nol2)   XA+=(--model.metric.init_args.rgb_l2_weight 0) ;;
    hub)    # ★ 12-05 Gemini Annealed Huber：δ 0.08 -> 0.20（增生結束 70% 到 90%）。Huber 取代 L1；有 nol2 => 也取代 L2（b1／b4 測的是這個）；沒有 nol2 => L2 照加（12-05 晚使用者「1e-3 L2 a 都加進」）
            XA+=(--model.metric.init_args.rgb_huber_delta 0.08 --model.metric.init_args.rgb_huber_delta_end 0.20) ;;
    hubd[0-9]*)   # ★ 12-05 晚 使用者／Gemini：Huber 固定 δ＝k/1000（不退火；hubd25＝0.025）。外層係數照舊 (1−λ)＝0.8（同 L1），smooth_l1 本身不再乘
            _hd=$(python3 -c "print(${t#hubd}/1000)"); XA+=(--model.metric.init_args.rgb_huber_delta $_hd --model.metric.init_args.rgb_huber_delta_end $_hd) ;;
    csg)    # ★ 12-06 Gemini CSG-Loss：L1＋L2 整組換成 u + 0.04(√(u+0.0004) − 0.02) + 2u²/(1+(u/0.16)²)（外層 0.8 照舊）；L2 自動關
            XA+=(--model.metric.init_args.rgb_csg true --model.metric.init_args.rgb_l2_weight 0) ;;
    tsat2)  XA+=(--model.renderer.init_args.t_sat_1e2 true --model.renderer.init_args.t_sat_incl_last true) ;;   # ★ 12-05 提前終止 1e-4 -> 1e-2，飽和那顆混完才停（要 12-05 之後的光柵器）
    tsat3i) XA+=(--model.renderer.init_args.t_sat_1e3 true --model.renderer.init_args.t_sat_incl_last true) ;;   # ★ 12-05 提前終止 1e-4 -> 1e-3，混完才停
    nopx)   XA+=(--model.density.init_args.px_floor 0) ;;
    nohp)   XA+=(--model.density.init_args.harvest_prune_dead false) ;;
    mge1)   XA+=(--model.density.init_args.merge_render_eps 0.1 --model.density.init_args.merge_opacity mass --model.density.init_args.merge_max_frac 1.0) ;;
    r2ent0) XA+=(--model.metric.init_args.opacity_entropy_round2_reg 0) ;;
    # ★ 11-13 規格 5 §3：log0＝train/* 只在第 0 步與最後一步記（k＝全長−1；0 % k、(全長−1) % k 都是 0）=> 每步不交指標給 Lightning、
    #   進度列的 loss 最多每秒讀一次；eval 的純訓練時間（train/loss 首尾）照樣量得到、與底同一個起訖點
    log0)   XA+=(--model.train_log_interval -50) ;;   # ★ 11-13 改：k＝全長−1 時 Lightning 每 50 步才寫，只剩最後一筆、量不到時間 => 只記第 50 步與最後一步（底的 tfevents 首尾＝49／29999）
    capfc)  [[ " ${XT[*]} " =~ \ tricap[0-9] ]] || { echo "⛔ capfc 要和 tricap<W> 一起用（沒有上限就沒有 B）"; exit 2; }
            XA+=(--model.metric.init_args.depth_cap_grad_mode 3) ;;
    geo8)   XA+=(--model.metric.init_args.lambda_dist_interval 8) ;;
    # ★ 11-14 時間候選（38 §1「量到但規格沒列的候選」；使用者「lab 等太久，抓資料在本機跑」）：
    #   fp16  每 8 步一次的完整路徑步（法向＋深度上限＋閘門＋看穿；佔 21～24%）改每 16 步；四項都是「每 k 步、權重乘 k」=> 平均權重不變，預估約 −10%
    #   cskip lean 訓練 forward 直接略過 C 區（塊外不計分）像素（光柵器工作量 −7%；C 區顆粒少了監督以外的梯度，要看品質）
    fp16)   XA+=(--model.metric.init_args.lambda_normal_interval 16 --model.metric.init_args.depth_support_interval 16
                 --model.metric.init_args.depth_cap_interval 16 --model.metric.init_args.depth_see_through_interval 16) ;;
    cskip)  XA+=(--model.renderer.init_args.skip_unscored_pixels true) ;;
    # ★ 11-27 V/C 剪枝消融（使用者「作一下消融」）：剪枝整個關掉，連訓練中累加 V/C 也不做（不付累加的時間）；
    #   其餘全同（MCMC 收割期刪死顆粒、合併照舊）。對照 fs1122_base10_f32。
    notrim) XA+=(--model.renderer.init_args.diable_trimming true --model.renderer.init_args.trim_running_vc false) ;;
    # ★ 11-27 V/C 融進後來採用的機制（使用者「vpc 也能融一些我們的採用算法，例如考慮 warp、遮罩」＋「都做看看」）。
    #   vccx／vcvm 要新編的光柵器（scripts/lab/build_rast_alt.sh vc1127，跑時 PYTHONPATH=/root/rast_alt/vc1127）。
    #   vccx  成本 C 只算實際評估的配對（精確盒／幾何配對遮罩整個 warp 跳過的不算）
    #   vcvm  價值 V 只算計分像素（塊外遮罩的 C 區不算；C 照算）
    #   vpcr<k> 舊「搬走低 v/c」改讀最新累加 V/C：每次增生事件把 V/C 最低的 k% 搬走（MCMC 搬家）
    #   cadr  舊「依成本往便宜處增生」改讀最新累加 C（w 2.278 照 09-07 校準）
    vccx)   XA+=(--model.renderer.init_args.vc_cost_exact true) ;;
    vcvm)   XA+=(--model.renderer.init_args.vc_value_mask true) ;;
    vpcr*)  XA+=(--model.density.init_args.vpc_prune_frac "$(awk -v k="${t#vpcr}" 'BEGIN{print k/100}')" --model.density.init_args.vpc_running true) ;;
    cadr)   XA+=(--model.density.init_args.cost_add_densify 2.278 --model.density.init_args.cost_add_running true) ;;
    # ★ 11-27 成本公式再套兩處（使用者「都排」）：
    #   vwa   訓練視角依「塊內計分像素比例」加權抽（每步渲染整張的成本一樣，價值＝A 區比例；夾 0.25～4 倍）
    #   mgvc  合併額度不夠時優先併 V/C 低的配對
    vwa)    [ -d "$CDATA/block_masks44_tri/block_$B" ] || { echo "⛔ 缺校正深度遮罩 block_masks44_tri/block_$B"; exit 2; }
            XA+=(--data.view_weight_mask_dir "$CDATA/block_masks44_tri/block_$B") ;;
    mgvc)   XA+=(--model.density.init_args.merge_prio_vc true) ;;
    # ★ 11-28 vcva：V/C 價值只算 A 區（B 區的 T·α 也不算；需要另編的光柵器 vc1127）
    vcva)   XA+=(--model.renderer.init_args.vc_value_mask true --model.renderer.init_args.vc_value_a_only true) ;;
    # ★ 11-28 階段式訓練（使用者「低解析度時把壓小面元的機制調低、cap 額度先不給、跟著解析度分段放」；只改 Python）
    #   srres   尺度正則 x（訓練解析度倍率）^2：lres3 => 0.35 倍 x0.12、0.5 倍 x0.25、0.75 倍 x0.56（點精靈下限本來就是「當前解析度 1 px」）
    #   capres  多出的額度（cap − 起點顆數）放 min(1,(倍率/0.75)^2)：0.35 倍 22%、0.5 倍 44%、0.75 倍起 100%（DashGaussian Eq. 4–5 的改造）
    srres)  XA+=(--model.metric.init_args.scale_reg_res_pow 2) ;;
    capres) XA+=(--model.density.init_args.cap_res_stage 0.75) ;;
    # ★ 11-28 lrhold：位置學習率在升到全解析度之前不衰減（DashGaussian §7.2；scheduler hold_steps，10-24 在 a=4 排程上保持比不保持好）
    #   保持到全解析度開始那一步（lres3＝75%、lres2＝70%、lowres＝50%），之後到最後一步衰減到原本的 lr_final
    # ★ 11-28 同類方法對照（使用者「排」）：nob＝塊外遮罩的 B 區（要求透明）當成不計分＝Mega-NeRF／HUG 式只遮掉塊外；
    #   entsg＝二元熵一開始就雙向、權重固定 0.002（SuGaR §5.1 式；現行＝前 1/3 只往 0 推、之後雙向 x4）
    nob)    XA+=(--model.metric.init_args.block_mask_b_as_c true) ;;
    # ★ 11-30 使用者「可以排ABC的量測」：C 區改當 B（要求透明）／A（照常計分）
    cab)    XA+=(--model.metric.init_args.block_mask_c_as b) ;;
    # ★ 11-30 使用者「當前流程還有什麼機制效果需要測試 都排上去」：現行底上沒有（或只有舊底）消融的項目
    nodist) XA+=(--model.metric.init_args.lambda_dist 0) ;;
    noent)  XA+=(--model.metric.init_args.opacity_entropy_reg 0 --model.metric.init_args.opacity_entropy_both_reg 0) ;;
    sh1)    XA+=(--model.gaussian.init_args.optimization.optimizer.init_args.sh_rest_interval 1) ;;
    shi[0-9]*) XA+=(--model.gaussian.init_args.optimization.optimizer.init_args.sh_rest_interval "${t#shi}") ;;   # ★ 12-04
    capmono) [[ " ${XT[*]} " =~ \ tricap ]] || { echo "⛔ capmono 要和 tricap 一起（只把上限用的深度換成單目）"; exit 2; }
            XA+=(--data.parser.depth_dir estimated_depths --data.parser.depth_scale_name estimated_depth_scales --data.parser.depth_rel_dir "") ;;
    maskmono) [ -f "$CDATA/block_masks44/block_$B/stats.json" ] || { echo "⛔ 缺單目深度遮罩 block_masks44/block_$B"; exit 2; }
            ENVX+=(CITYGS_MASK_DIR=block_masks44) ;;
    caa)    XA+=(--model.metric.init_args.block_mask_c_as a) ;;
    # ★ 11-28 tex：面內亮度漸變（每顆 2 個參數 g，像素顏色 x max(0, 1 + g·s)；需要 11-28 之後重編的光柵器，lab 用 build_rast_alt.sh 的另編版）
    tex)    XA+=(--model.gaussian.init_args.surf_tex true) ;;
    # ★ 11-29 第二輪自主研究方向 1：trim 的價值改成「拿掉它畫面會變多少」R＝Σ|α·dC/dα|²（rmv＝R/C、rmvr＝R）；ptr<k>＝每次剪 k%
    rmv)    XA+=(--model.renderer.init_args.trim_running_score rc) ;;
    # ★ 11-29 第二輪自主研究方向 2：訓練視角不偏重要性抽樣（p ∝ |g|/sqrt(c)＝isgc、p ∝ |g|＝isg；loss 乘 1/(N p)）；ise<k>＝混 k% 均勻
    isgc)   XA+=(--data.view_importance gc) ;;
    # ★ 11-29 方向 1：解析度感知 trim（當下解析度每視角 < k px 的這輪不排名）
    tmp[0-9]*) XA+=(--model.renderer.init_args.trim_min_px ${t#tmp}) ;;
    # ★ 11-29 幾何方向（使用者「增生中期起二元熵調高＋放開上限讓透明度＝1＋加強清除」；離線：opacity 全 1＋alpha 0.999 時拿掉後面顆粒 −0.38／−0.83 → −0.09／−0.15）
    eb[0-9]*) XA+=(--model.metric.init_args.opacity_entropy_both_reg "$(awk -v k="${t#eb}" 'BEGIN{printf "%g", k/1000}')") ;;
    a999) XA+=(--model.renderer.init_args.alpha_max_999 true) ;;
    # ★ 11-29 使用者「要 1 不是 0.999」：alpha 上限 1（1−1e-6）＋飽和的那一顆混合完才停（需 11-29 之後的光柵器）
    a1) XA+=(--model.renderer.init_args.alpha_max_one true) ;;
    # ★ 11-29 使用者「面元飽和直接排兩塊」：交給光柵器的不透明度 x k/10（核心頂到上限；需 11-29 之後的光柵器）
    og[0-9]*) XA+=(--model.renderer.init_args.opacity_gain "$(awk -v k="${t#og}" 'BEGIN{printf "%g", k/10}')") ;;
    # ★ 11-29 SH 方向：視角項＝共用方向函數 x 白色（每步投影到色版平均；只驗畫質）
    shw) XA+=(--model.renderer.init_args.sh_white_rank1 true) ;;
    unseen) XA+=(--model.renderer.init_args.trim_unseen true) ;;   # ★ 12-05 刪掉整個 epoch 都沒被看到的顆粒（renderer trim_unseen）
    thid) XA+=(--model.renderer.init_args.trim_hidden true) ;;
    capland0) [[ " ${XT[*]} " =~ \ tricap ]] || { echo "⛔ capland0 要和 tricap 一起（海面平面上限借同一套機制）"; exit 2; }; XA+=(--model.metric.init_args.depth_cap_land_off true) ;;
    # ★ 11-29 方向 1：trim 從總步數 k% 才開始（tfr25＝跳過 0.35 倍那段：那段量的 V/C 與全解析度最低 10% 只重疊 55%）
    tfr[0-9]*) XA+=(--model.renderer.init_args.contribution_prune_from_iter $((ST * ${t#tfr} / 100))) ;;
    isg)    XA+=(--data.view_importance g) ;;
    ise[0-9]*) XA+=(--data.view_importance_eps "$(awk -v k="${t#ise}" 'BEGIN{printf "%g", k/100}')") ;;
    rmvr)   XA+=(--model.renderer.init_args.trim_running_score r) ;;
    rkvr)   XA+=(--model.renderer.init_args.trim_running_score rkvr) ;;   # ★ 11-29 V/C 名次與移除影響 R 名次的平均（需要 removal_acc 的光柵器）
    ptr[0-9]*) XA+=(--model.renderer.init_args.prune_ratio "$(awk -v k="${t#ptr}" 'BEGIN{printf "%g", k/100}')") ;;
    # ★ 12-03 後段 trim（使用者「把 trim 比例增加，讓它在後半段消除的量跟合併一樣」）：增生期結束後（MCMC 不再補到 cap）V/C trim 繼續到 90%（＝合併的終點），
    #   每 500 步剪 k 千分之；tlate25 x 7 次（12k～15k）≈ 剪掉 16%＝拿掉合併後多出的量（fs1130_nomg 19.04M vs 16.04M）。通常配 nomg。
    tlate[0-9]*) XA+=(--model.renderer.init_args.trim_late_until $((ST * 90 / 100)) --model.renderer.init_args.trim_late_ratio "$(awk -v k="${t#tlate}" 'BEGIN{printf "%g", k/1000}')") ;;
    # ★ 11-29 固定厚度（使用者「低角度露縫直接做」）：s_w = k/100 x min(s_u, s_v)（相對尺度），訓練與評估都開
    thk[0-9]*) XA+=(--model.renderer.init_args.surf_thick_ratio "$(awk -v k="${t#thk}" 'BEGIN{printf "%g", k/100}')") ;;
    entsg)  XA+=(--model.metric.init_args.opacity_entropy_side both) ;;
    lrhold) if   [[ " ${XT[*]} " =~ \ lres3\  ]]; then _HS=$((ST * 3 / 4))
            elif [[ " ${XT[*]} " =~ \ lres2\  ]]; then _HS=$((ST * 7 / 10))
            elif [[ " ${XT[*]} " =~ \ lowres\  ]]; then _HS=$((ST / 2))
            else echo "⛔ lrhold 要和 lowres／lres2／lres3 一起寫"; exit 2; fi
            XA+=(--model.gaussian.init_args.optimization.means_lr_scheduler.init_args.hold_steps "$_HS") ;;
    # ★ 11-14 點精靈刪除／吸收（使用者「撐大嗎，為啥不刪掉或用合併機制併起來」）：取代 px_floor 的「撐大」；每 500 步處理一次
    pxdel)  XA+=(--model.density.init_args.px_floor_mode delete) ;;
    pxabs)  XA+=(--model.density.init_args.px_floor_mode absorb) ;;
    # ★ 11-14 公平版：低解析度期照常撐大，全解析度（新底 3 是第 10,000 步起）才刪／吸收
    pxdelf) XA+=(--model.density.init_args.px_floor_mode delete --model.density.init_args.px_sprite_full_res_only true) ;;
    pxabsf) XA+=(--model.density.init_args.px_floor_mode absorb --model.density.init_args.px_sprite_full_res_only true) ;;
    mgtrim) XA+=(--model.density.init_args.merge_as_trim true) ;;
    mgl2)   XA+=(--model.density.init_args.merge_opacity l2) ;;
    mgtex)  XA+=(--model.density.init_args.merge_tex_tol "${MG_TEX:-0.03}") ;;
    mgrel)  XA+=(--model.density.init_args.merge_prune false) ;;
    mgline) XA+=(--model.density.init_args.merge_line true) ;;
    mgpx)   XA+=(--model.density.init_args.merge_px_k "${MG_PX:-1}") ;;
    noev*)  XA+=(--model.density.init_args.sfm_vis true --model.density.init_args.sfm_vis_cams 0 --model.density.init_args.sfm_vis_cell 8
                 --model.density.init_args.sfm_vis_px 4 --model.density.init_args.sfm_vis_free_frac 0.5 --model.density.init_args.sfm_vis_rep 0.1
                 --model.density.init_args.sfm_vis_eps 1.0 --model.density.init_args.sfm_birth_from_iter 0
                 --model.density.init_args.sfm_vis_noup true --model.density.init_args.sfm_noev_every "${t#noev}") ;;
    # ★ 11-15 v4 只投浮塊票（地下票永不成立：behind_frac 1.01 > 1）／v5 每步用當前訓練相機投浮塊票、逐顆累積（sfm_vis_stream）；都不開不准往上
    v4f|v5|v5e*|v5s*) XA+=(--model.density.init_args.sfm_vis true --model.density.init_args.sfm_vis_cams 0 --model.density.init_args.sfm_vis_cell 8
                 --model.density.init_args.sfm_vis_px 4 --model.density.init_args.sfm_vis_free_frac 0.5 --model.density.init_args.sfm_vis_rep 0.1
                 --model.density.init_args.sfm_vis_behind_frac 1.01 --model.density.init_args.sfm_vis_noup false)
                 case "$t" in v5) XA+=(--model.density.init_args.sfm_vis_stream 1) ;; v5e*) XA+=(--model.density.init_args.sfm_vis_stream "${t#v5e}") ;;
                   v5s*) XA+=(--model.density.init_args.sfm_vis_stream 1 --model.density.init_args.sfm_vis_stream_soft "${t#v5s}") ;; esac ;;
    # ★ 11-15 深夜 校正深度的可靠斜率級上限（預設 1；4＝連 SfM 凸包外的外插也算可靠）。b1 海岸外那團的像素全是斜率級 4（凸包外）
    rs[0-9]) [[ " ${XT[*]} " =~ \ tri ]] || [[ " ${XT[*]} " =~ \ tricap ]] || { echo "⛔ rs<k> 要和校正深度（tri／tricap）一起用"; exit 2; }
            XA+=(--data.parser.depth_rel_slope_max ${t#rs}) ;;
    # ★ 11-15 深夜 完全沒有幾何約束（閘門視窗內看得到、從沒碰到可靠先驗也沒碰到 SfM）的顆粒，每個視窗高度上限往下降 k 像素長度
    ncs*)   XA+=(--model.metric.init_args.depth_support_nocon true --model.density.init_args.sfm_vis_gate true
                 --model.density.init_args.sfm_vis_cell 8 --model.density.init_args.sfm_vis_px 4 --model.density.init_args.sfm_nocon_sink_px "${t#ncs}") ;;
    # ★ 11-15（丙）深度支撐閘門在先驗不可靠的地方改用 SfM 觀測格投票（一個閘門、兩種參考；不開 v4／v5 的抽樣壓制）
    dsf)    XA+=(--model.metric.init_args.depth_support_sfm_free true --model.density.init_args.sfm_vis_gate true
                 --model.density.init_args.sfm_vis_cell 8 --model.density.init_args.sfm_vis_px 4) ;;
    # ★ 11-14 細物保護：只有離下方 SfM 表面 > H 個像素長度的沒證據顆粒會往下沉（海面浮塊中位 504、路燈帶 81、車輛帶 11）
    sinkh*) [[ " ${XT[*]} " =~ \ sink[0-9] ]] || { echo "⛔ sinkh 要和 sink<p> 一起用"; exit 2; }
            XA+=(--model.density.init_args.sfm_noup_sink_min_h_px ${t#sinkh}) ;;
    sink*)  [[ " ${XT[*]} " =~ \ noev[0-9] ]] || { echo "⛔ sink 要和 noev<k> 一起用"; exit 2; }
            XA+=(--model.density.init_args.sfm_noup_sink_px "${t#sink}") ;;   # 權重乘 k 是 metric 自己做的（gs2d_metrics）；(step+1) % 8 與法向、深度上限同一步
    # ★ 11-19 敏感度分析（使用者「可以排」）：ag<k>＝absgrad 權重（0＝關）；cmflat<d>＝躺平門檻 0.<d>（遮罩 cap_masks_flat_t0<d>，make_cap_masks.py --thr 0.<d> --out）
    ag[0-9]*) _v=${t#ag}; XA+=(--model.density.init_args.absgrad_densify ${_v/p/.}) ;;
    # ★ 11-20 參數測試（使用者「看有沒有其他參數要測試 也排」）：shd<k>＝SH 階數（預設 3；2＝每顆參數 −36%）；di<k>＝MCMC 增生事件間隔（預設 150 步）
    shd[0-3]) XA+=(--model.gaussian.init_args.sh_degree ${t#shd}) ;;
    shp[0-9]*) XA+=(--model.renderer.init_args.sh_proj_k ${t#shp}) ;;
    shb[0-9]*) XA+=(--model.renderer.init_args.sh_basis_k ${t#shb})   # ★ 11-21 晚 40 §1.6：SH 低維參數化
               # ★ 11-22 §1.7：MatrixCity（沒設 CITYGS_DATA）用全場景共用基底 => ckpt 直接存低維；其他資料集用各塊自己的基底（存檔還原 15 維）
               # ★ 11-23 CITYGS_SH_BASIS＝其他資料集自己的全場景基底（task_mill19.sh 會產生並設定）；有設就用它
               if [ -n "${CITYGS_SH_BASIS:-}" ]; then
                 [ -f "$CITYGS_SH_BASIS" ] || [ "${CITYGS_DRY:-0}" = 1 ] || { echo "⛔ 缺 CITYGS_SH_BASIS=$CITYGS_SH_BASIS"; exit 2; }
                 XA+=(--model.renderer.init_args.sh_basis_file "$CITYGS_SH_BASIS")
               elif [ -z "${CITYGS_DATA:-}" ] && [ -f configs/sh_basis_matrixcity_aerial.npz ]; then
                 XA+=(--model.renderer.init_args.sh_basis_file configs/sh_basis_matrixcity_aerial.npz)
               fi ;;   # ★ 11-21 40：SH 限制在可觀測子空間
    di[0-9]*) XA+=(--model.density.init_args.densification_interval ${t#di}) ;;
    cmflat[0-9]) [[ " ${XT[*]} " =~ \ tricap[0-9] ]] || { echo "⛔ $t 要和 tricap<W> 一起用"; exit 2; }
            _CM=$CDATA/cap_masks_flat_t0${t#cmflat}
            [ -f "$_CM/stats_block_$B.json" ] || [ "${CITYGS_DRY:-0}" = 1 ] || { echo "⛔ 缺 $_CM/stats_block_$B.json（tools/make_cap_masks.py --kind flat --thr 0.${t#cmflat} --out $_CM --blocks $B）"; exit 2; }
            XA+=(--model.metric.init_args.depth_cap_mask_dir "$_CM") ;;
    cmflat) [[ " ${XT[*]} " =~ \ tricap[0-9] ]] || { echo "⛔ cmflat 要和 tricap<W> 一起用（沒有上限就沒有遮罩可套）"; exit 2; }
            _CM=$CDATA/cap_masks_flat
            [ -f "$_CM/stats_block_$B.json" ] || { echo "⛔ 缺上限遮罩 $_CM/stats_block_$B.json（tools/make_cap_masks.py --kind flat --blocks $B）"; exit 2; }
            XA+=(--model.metric.init_args.depth_cap_mask_dir "$_CM") ;;
  esac
done
if [[ " ${XT[*]} " =~ \ r2w\  ]]; then   # 放在所有元件之後 => 不管 r2w 寫在 r2 前後，關第二輪的旗標都最後蓋上
  [[ " ${XT[*]} " =~ \ r2c[0-9] ]] && { echo "⛔ r2w 是名額 100% 的單輪對照，不能和 r2c 一起用"; exit 2; }
  XA+=(--model.density.init_args.round2_from 0 --model.metric.init_args.opacity_entropy_round2_from 0)
  echo "[r2w] 只留兩輪流程的窗口與熵、不開第二輪：增生到 $D1、合併到 $S1、熵 x2 雙向從 $((S1 / 6)) 起、cap 100%"
fi
if [[ " ${XT[*]} " =~ \ r2wl\  ]]; then   # 放在所有元件之後
  [[ " ${XT[*]} " =~ \ r2c[0-9] ]] || [[ " ${XT[*]} " =~ \ r2w\  ]] && { echo "⛔ r2wl 不能和 r2c／r2w 一起用（名額 100% 的單輪對照）"; exit 2; }
  XA+=(--model.density.init_args.round2_from 0)
  echo "[r2wl] 只關第二輪的增生：增生到 $D1、合併到 $S1、熵 x2 雙向從 $((S1 / 6)) 起、S1（$S1）之後熵只往 0（0.002）、cap 100%"
fi
CAP=$(python3 -c "import json;print(int(round(${CAPAVG:-1000000} * json.load(open('${CITYGS_CAP_ALLOC:-configs/cap_alloc_sfm_g44.json}'))['weights']['$B'])))")   # ★ 11-19 CITYGS_CAP_ALLOC：其他資料集的 SfM 分配檔
[ -n "${SEA_EXTRA:-}" ] && [ "${SEA_EXTRA:-0}" -gt 0 ] && { echo "[sea3d] cap 另加海面鋪磚 $SEA_EXTRA 顆（海面層自己的名額）：$CAP => $((CAP + SEA_EXTRA))"; CAP=$((CAP + SEA_EXTRA)); }
# ★ 12-06 使用者問「8k 有調整參數嗎」：ps＝原本寫死步數、不跟總步數縮的設定（各種「從第幾步開始」、事件間隔、漸強結束點）
#   全部照 ST/17000 縮（17k 的值見 12-06 印出的完整設定）。放在最後 => 蓋過前面的同名旗標。每 8／16 步一次的正則節奏不縮（那是成本節奏）。
if [[ " ${XT[*]} " =~ \ ps\  ]]; then
  _ps() { python3 -c "print(max(1, round($1 * $ST / 17000)))"; }
  for _kv in gaussian.init_args.optimization.sh_degree_up_interval:1000 renderer.init_args.contribution_prune_from_iter:1000 \
             renderer.init_args.contribution_prune_interval:500 metric.init_args.dist_regularization_from_iter:3000 \
             metric.init_args.opacity_entropy_from_iter:1000 metric.init_args.exposure_from_iter:1000 metric.init_args.plane_from_iter:1000 \
             metric.init_args.vis_gate_from_iter:1000 metric.init_args.depth_support_from_iter:1000 metric.init_args.depth_see_through_from_iter:1000 \
             metric.init_args.depth_cap_from_iter:1000 metric.init_args.surf_from_iter:1000 metric.init_args.surf_ramp_until:10000 \
             metric.init_args.vrs_from_iter:3000 density.init_args.densify_from_iter:1000 density.init_args.densification_interval:150 \
             density.init_args.min_opacity_anneal_end_iter:15000 density.init_args.vpc_interval:1500 density.init_args.merge_interval:1500 \
             density.init_args.merge_from_iter:3000 density.init_args.hole_fill_from_iter:1000 density.init_args.inplane_hold:1000 \
             density.init_args.inplane_ramp_from:1000 density.init_args.inplane_ramp_until:10000 density.init_args.px_sprite_interval:500 \
             density.init_args.px_floor_interval:1000 density.init_args.harvest_prune_dead_interval:500; do
    XA+=(--model.${_kv%%:*} "$(_ps ${_kv##*:})")
  done
  echo "[ps] 固定步數的設定照 $ST/17000 縮（例：增生從 $(_ps 1000) 步起、每 $(_ps 150) 步一次；表面正則漸強到 $(_ps 10000)；合併從 $(_ps 3000) 起每 $(_ps 1500)）"
fi
# ★ 12-06 使用者貼 Gemini「cfg_6kx／cfg_8k_opt」：下面這些放在 ps 之後 => 蓋過 ps（di 也重新套一次，讓明寫的增生間隔贏過 ps 縮出來的值）
for t in "${XT[@]:-}"; do
  case "$t" in
    di[0-9]*) XA+=(--model.density.init_args.densification_interval ${t#di}) ;;
    ar[0-9]*) XA+=(--model.density.init_args.add_ratio "$(python3 -c "print(${t#ar}/100)")") ;;
    # ★ 12-06 使用者貼 Gemini「救短排程 F1」：增生後外觀 lr 降（app）、位置 lr 最小值（mlf）、最後 25% 幾何正則加密（lgeo）
    app[0-9]*) XA+=(--model.post_growth_app_lr "$(python3 -c "print(${t#app}/10)")") ;;
    mlf[0-9]*) XA+=(--model.gaussian.init_args.optimization.means_lr_scheduler.init_args.lr_final "$(python3 -c "print(${t#mlf}*1e-7)")") ;;
    lgeo[0-9]*) XA+=(--model.late_geo_interval ${t#lgeo} --model.late_geo_from 0.75) ;;
    lrx[0-9]*) [[ " ${XT[*]} " =~ \ lr050\  ]] && { echo "⛔ lrx 跟 lr050 不能一起寫"; exit 2; }
               _k=${t#lrx}; _O=--model.gaussian.init_args.optimization
               XA+=($_O.means_lr_init "$(python3 -c "print(6.4e-5*$_k/100)")" $_O.shs_dc_lr "$(python3 -c "print(0.0025*$_k/100)")"
                    $_O.opacities_lr "$(python3 -c "print(0.05*$_k/100)")" $_O.scales_lr "$(python3 -c "print(0.004*$_k/100)")"
                    $_O.rotations_lr "$(python3 -c "print(0.001*$_k/100)")") ;;
    lr3e[0-9]*) [[ " ${XT[*]} " =~ \ lres3\  ]] || { echo "⛔ lr3e 要和 lres3 一起寫"; exit 2; }
                [[ " ${XT[*]} " =~ \ fres[0-9] ]] && { echo "⛔ lr3e 跟 fres 不能一起寫"; exit 2; }
                _P=${t#lr3e}; XA+=(--model.train_res_schedule "$((ST * _P / 300)):0.35,$((ST * _P * 2 / 300)):0.5,$((ST * _P / 100)):0.75") ;;
  esac
done
for t in "${XT[@]:-}"; do   # mlr 放最後：跟 lrx 一起寫時位置 lr 以 mlr 為準
  case "$t" in mlr[0-9]*) XA+=(--model.gaussian.init_args.optimization.means_lr_init "$(python3 -c "print(${t#mlr}*1e-6)")") ;; esac
done
# ★ 11-13 規格 5 §1 逐段計時模式（task_mech_time.sh 的 MT_TUNE_ARMS 用）：TUNE_PROFILE_STEPS＝訓練到這一步就停（排程仍照全長）、
#   CITYGS_STEP_PROFILE（穩態從 TUNE_PROFILE_WARMUP 步起）、不跑圖表資料包、跑次名＝TUNE_PROFILE_NAME（不進任何家族）
if [ -n "${TUNE_PROFILE_STEPS:-}" ]; then
  ENVX+=(CITYGS_STEP_PROFILE=1 CITYGS_STEP_PROFILE_WARMUP="${TUNE_PROFILE_WARMUP:-1550}" CITYGS_POSTDATA=0
         CITYGS_RUN_NAME="${TUNE_PROFILE_NAME:?TUNE_PROFILE_NAME}")
  XA+=(--trainer.max_steps "$TUNE_PROFILE_STEPS")
  echo "[profile] 逐段計時：訓練到 $TUNE_PROFILE_STEPS 步、穩態從 ${TUNE_PROFILE_WARMUP:-1550} 步起、跑次 $TUNE_PROFILE_NAME"
fi
if [ -n "${TUNE_RESUME_STEPS:-}" ]; then   # ★ 11-13 接續模式
  # ★ 11-14 TUNE_RESUME_SRC_ROOT（來源根，預設 lab）、TUNE_ROOT（輸出根，預設 lab）：本機可以接 lab 抓下來的 ckpt、輸出放 outputs/local
  _src=outputs/${TUNE_RESUME_SRC_ROOT:-lab}/${TUNE_RESUME_SRC:?TUNE_RESUME_SRC}/blocks/block_$B/checkpoints
  _ck=$(ls -t "$_src"/*.ckpt 2>/dev/null | grep -v xyz_rgb | head -1); [ -n "$_ck" ] || { echo "⛔ 缺 $_src 的 ckpt"; exit 2; }
  _st0=$(echo "$_ck" | grep -oE 'step=[0-9]+' | cut -d= -f2)
  _dst=outputs/${TUNE_ROOT:-lab}/${TUNE_RESUME_NAME:?TUNE_RESUME_NAME}/blocks/block_$B/checkpoints; mkdir -p "$_dst"
  [ "${CITYGS_DRY:-0}" = 1 ] || ln -f "$_ck" "$_dst/" 2>/dev/null || cp "$_ck" "$_dst/"
  ENVX+=(CITYGS_RESUME=1 CITYGS_POSTDATA=0 CITYGS_RUN_NAME=${TUNE_ROOT:-lab}/$TUNE_RESUME_NAME)
  XA+=(--trainer.max_steps $((_st0 + TUNE_RESUME_STEPS)))
  echo "[resume] 從 $_ck（step $_st0）接續 $TUNE_RESUME_STEPS 步 => lab/$TUNE_RESUME_NAME"
fi
echo "臂 $ARM => $LBL：全長 $ST、增生到 $((ST * G / 100))、合併到 $((ST * 9 / 10))、cap $CAP、家族 $FAM"
env "${ENVX[@]}" CITYGS_GRID=44 CITYGS_LEAN=1 STEPS=$ST CITYGS_CAP=$CAP CITYGS_DUP44=${CITYGS_DUP44:-2} CITYGS_FAMILY=$FAM \
  bash scripts/lab/task_cmp.sh "$B" $SUF "${NB[@]}" "${XA[@]}"
