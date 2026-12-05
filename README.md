# DH116 双灵巧手柔性线缆穿线

两只 DH116 灵巧手从桌面取起柔性线缆，将线缆绕过定位柱、送入孔套，再于出口换手拉穿。
系统在 **Isaac Sim 4.5** 中运行，使用 **RopeSim 81 节点柔性杆、480 Hz 物理与 60 Hz 闭环控制**。
当前验证覆盖一柱一孔长板 `one_peg_one_bore` 和紧致短板 `one_peg_one_bore_compact`。

R31 的 **Physics-Guided Diffusion 严格通过 8/10**，送线接管期间专家回退为 **0**。
几何状态控制提供已认证基线。原生 RGB 闭环默认使用 V8.1，按夹具扫描、桌面抓线和空中穿孔分阶段验收。
训练使用示教和在线重标数据，运行时使用冻结检查点。

## 目录

- [系统架构](#系统架构)
- [三项核心创新与结果](#三项核心创新与结果)
- [物理验收](#物理验收)
- [操作视频](#操作视频)
- [安装与复现](#安装与复现)
- [回执与复核](#回执与复核)

## 系统架构

标称线缆长 **1.0 m**、直径 **10 mm**、弯曲刚度 **EI = 0.009 N·m²**，相邻节点间距 **12.5 mm**。
标称孔套净孔 **16 mm**、轴向厚度 **4 mm**，线缆与孔壁的理论单侧径向间隙为 **3 mm**。

桌面起抓 → 双手交接抬线 → 空中重夹 → 绕柱坐钉 → 送线穿孔 → 绕孔卸载 → 出口接夹 → 拉穿保持。
原生阶段调度负责技能交接，`RoutingAnchorLedger` 记录左右手抓点的材料站位、计划卸载与重夹。

| 层 | 输入 | 输出与职责 | 主要模块 |
|---|---|---|---|
| 1. 物理与六轴腕部伺服 | 场景、线材参数、双腕六轴位姿及手指目标 | 双手关节、线缆节点、接触载荷、执行净空 | [场景](src/dh116/env/routing.py)、[腕手机构](src/dh116/hand/articulation.py)、[求解器](src/dh116/physics/solver.py) |
| 2. 无标记双目 V8.1 | 校正后的双目 RGB、相机标定 | 3D 中心线、线尖、柱端点和孔心观测，有效性与置信度 | [网络](src/dh116/physics/stereo_dlo_net.py)、[三维重建](src/dh116/physics/routing_perception.py) |
| 3. Cosserat-FGN v2 世界模型 | 线缆材料坐标与状态、手和治具图、候选动作 | 未来线形、线尖运动、接触与失败风险、不确定度 | [世界模型](src/dh116/rl/cosserat_fgn.py)、[MPC](src/dh116/rl/routing_mpc.py) |
| 4. Physics-Guided Diffusion | 孔局部坐标、当前观测、送线子目标、物理代价 | 6D 腕部增量与进给动作块 | [分技能与扩散控制](src/dh116/rl/routing_skills.py) |
| 5. FP64 保守安全护盾 | 候选动作、线缆及治具几何、关节限位 | 认证动作、几何避让或停止，以及阻断原因 | [保守扫掠](src/dh116/physics/bore.py)、[原生调度](src/dh116/rl/routing.py) |

扩散策略在 `thread_send` 的接管窗口内连续执行短动作块并滚动重规划。
正常候选受阻时，护盾尝试五路零专家逃逸，分别为纯径向对中、对中后退、左右侧让后退和轴向直退。
满足孔内条件时还可对中微进，紧致短板有额外的单腕救援候选。
几何候选仍须通过真实 FP64 扫掠认证，静止保持也需具备安全证据。

## 三项核心创新与结果

### 1. Cosserat-FGN v2 与 60 Hz MPC

世界模型在静止材料坐标上构建线缆、双手与治具接触图，融合多尺度信息并随动作递推。
它从匀速外推预测残差，输出几何预测和风险，供批量 MPC 选择动作。
受控反事实轨迹用于检查动作响应与校准风险。

| 同一批留出窗口的线尖 MAE | H1 | H5 | H10 |
|---|---:|---:|---:|
| Cosserat-FGN v1 | 2.241 mm | 2.537 mm | 4.180 mm |
| **Cosserat-FGN v2** | **0.319 mm** | **1.188 mm** | **3.113 mm** |

历史配对软线试验在 **EI = 0.005 N·m²** 下取得 **MPC 2/2、专家 0/2** 严格通过。MPC 使用加噪观测，决策 P95 为 **7.11 ms**。
完整模型与纯数据图的比较同时改变了多个因素。去夹具边、去反事实训练的独立单因素回执尚缺。

### 2. 60 Hz Physics-Guided Diffusion

四步 DDIM 生成动作块，去噪期间由 Cosserat-FGN 的可微物理代价引导孔轴对准、进给、净空和风险。
候选经物理重排与原生护盾认证后执行。五个配对工况各有两路，共 **50 个试次**，25 个原生进程均自然退出 `0`。

| 策略 | 长板干净 | 长板带噪 | 紧致短板 | 未见软线 | 未见硬线 | 物理严格通过 | 扣除零执行窗工况的通过 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BC | 0/2 | 0/2 | 2/2† | 0/2 | 0/2 | 2/10 | **0/10** |
| 无引导 DDIM | 0/2 | 0/2 | 2/2† | 0/2 | 0/2 | 2/10 | **0/10** |
| DDIM + FGN 后重排 | 0/2 | 1/2 | 2/2† | 0/2 | 1/2 | 4/10 | **2/10‡** |
| **Physics-Guided Diffusion** | **2/2** | **2/2** | **2/2** | **0/2** | **2/2** | **8/10** | **8/10，接管零专家回退** |
| 专家参考 | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | **8/10** | — |

† 三种基线在短板工况的学习动作执行窗均为 0，由原生专家路径完成。

‡ 重排的两次通过来自有学习动作执行的工况。现存回执按工况汇总基线执行窗，基线仍使用专家名义动作参与安全投影或回退。

完整版的零回退范围是学习策略拥有的送线控制窗，起抓、交接和拉穿由原生阶段调度管理。
这组控制试验的观测来自仿真几何读数，感知精度使用下方的独立试验评价。
R27 独占卡重规划 P95 为 **13.99–15.81 ms**，低于 60 Hz 的 **16.67 ms** 预算。
R31 双卡并发评测的决策 P95 为 **21.41–23.16 ms**。R31 与 R27 的总体通过数均为 8/10，软硬线分布各见回执。

### 3. 无标记低对比双目 3D 感知

V8.1 采用原生 **1280×720、16 cm** 平行校正与粗到精极线融合。下表保留 V8.2 候选的离线对照。
多实例 2D NMS 可按类别保留多个双目峰值。在线开局扫描采集 12 对双目帧并稳健锁定夹具中心，孔轴沿用安装方向先验。
见[相机配置](configs/cameras/routing_wide_stereo.json)。

| 原生留出域 | 中心线 MAE（mm） | 中心线 ≤10 mm | 线尖 MAE（mm） | 柱心 / 孔心 MAE（mm） | 四目标联合检出 | RGB→3D P95（ms） |
|---|---:|---:|---:|---:|---:|---:|
| 橙线 | 6.29 | 212/215 | 11.59 | 43.19 / 1.35 | 100/215 | 18.93 |
| 黑线深灰桌 | 9.66 | 145/215 | 24.19 | 13.06 / 0.64 | 174/215 | 20.18 |
| 未见杂乱背景 | 12.85 | 56/202 | 11.95 | — / 1.92 | 0/202 | 20.24 |
| 无标记紧致短板 | 12.99 | 110/227 | 56.08 | 25.86 / 9.28 | 28/227 | 18.27 |

沿用 R34 的 2041 对训练帧、560 对验证帧与 859 对独立留出帧。V8.2 联合检出 **302/859**，V8.1 同次复测为 **525/859**。
R41 台账列出五种方法。V8.2 的检出率与时延仍未达标，离线时延在共用 GPU 0 上测得。
原始采集记录保留相机关闭返回码 `-11`。R41 复用归档数据。

**物理视觉因果回放。** 冻结的 Cosserat-FGN v2 按真实 60 Hz 动作递推 81 节点，采用当前双目更新可见段并门控异常线尖。
线缆真值与深度遮挡标签只用于离线评分。留出集 421 帧具备执行遥测，使用左掌、右拇指和右食指三个实测触觉通道。

| 留出域 | 完整后验 / 有遥测帧 | 可见 / 不可见 / 全线 MAE（mm） | 同帧视觉 → 融合线尖 MAE（mm） | 补全线长（m） | 末步预测与更新 P95（ms） |
|---|---:|---:|---:|---:|---:|
| 橙线 | 107/107 | 187.71 / 195.05 / 188.60 | 10.51 → 195.13 | 1.03 | 13.05 |
| 黑线深灰桌 | 107/107 | 212.71 / 235.82 / 215.89 | 18.85 → 248.35 | 1.04 | 14.22 |
| 未见杂乱背景 | 93/93 | 96.25 / 131.76 / 101.24 | 12.07 → 120.18 | 1.02 | 13.18 |
| 无标记紧致短板 | 114/114 | 109.22 / 136.77 / 113.08 | 53.82 → 138.68 | 1.02 | 13.53 |

回放显示，稀疏图像间隔与不完整触觉下，物理先验仍会偏离实际材料站位。融合线尖误差高于纯视觉，完整视觉与滤波串行运行也超过 60 Hz 预算。

**R42 原生 RGB 硬验收。** 开局完整锁定 4/10 路。桌面抓线起抬交接（橙线 / 黑线 / 短板）为 **0/20 / 1/20 / 0/20**，空中实用自主（橙线 / 黑线）为 **0/8 / 0/8**。
每 3 个 60 Hz 仿真控制窗取一次原生 RGB，记录各窗来源。可通过 `--stereo-qualification fixture_scan` 或 `pickup` 只运行对应资格阶段。
几何基线的紧致短板软线为 1/4，低于 3/4 门槛。端到端桌面试验仍关闭。空中两域扩散接管为 0 窗，送线阶段的线尖 MAE 分别为 65.79 与 216.45 mm。

### 未见线材、随机板型与多夹具

`--routing-gate-mode practical` 按逐柱保留、逐孔净拉穿至少 26 mm 并持续 0.5 s 验收，线缆保守扫掠上限为 1.25 mm。原严格指标仍逐项记录。
右手重抓站位由柱孔几何与下垂余量确定，斜孔入口支持经 FP64 检查的线尖对准。左手沿实测材料方向送线，并在右手从出口抽线时提供导向。
两柱两孔规划顺序为 `peg_0 → bore_0 → peg_1 → bore_1`，接力后逐件复核前序治具。

| 原生工况 | R37 实用 / 严格 | R38 实用 / 严格 |
|---|---:|---:|
| 长板干净 | 2/2 / 2/2 | 2/2 / 1/2 |
| 长板带噪 | 2/2 / 2/2 | 2/2 / 2/2 |
| 紧致短板干净 | 2/2 / 2/2 | 2/2 / 2/2 |
| 紧致短板带噪 | 2/2 / 2/2 | 2/2 / 2/2 |
| 未见软线带噪 | 1/2 / 1/2 | 1/2 / 1/2 |
| 未见宽板 | 2/2 / 1/2 | 4/4 / 1/4 |
| 未见高板 | 0/2 / 0/2 | 0/4 / 0/4 |
| 未见随机紧致板 | 1/2 / 1/2 | 2/4 / 2/4 |
| 未见板面及软线 | 0/2 / 0/2 | 0/4 / 0/4 |
| 紧致短板及软线 | 1/2 / 0/2 | 3/4 / 0/4 |
| 两柱两孔 | 0/2 / 0/2 | 0/4 / 0/4 |

R40 将桌面侧方对位、短悬臂与逐段 SDF 脱困接入原生控制。核心组、未见组、两柱两孔的实用通过分别为 **8/10**、**8/20**、**0/4**。低位接取仍有右手失夹，高板坐柱后仍有送线交接超时。逐试次严格诊断、GPU 共用情况与原始回执见 R40 台账。R38 对照为核心 9/10、未见 9/20。
两柱两孔 **0/4**，四次均停在左掌接取，完成 0 柱、0 孔。121 节点补充试验也停在起抬阶段。
独占 GPU 2 重规划 P95 为长板干净 **14.82 ms**、未见软线 **13.45 ms**，实时预算为 16.7 ms。回执记录送线接管、专家回退、交接门控与逐件治具证据。

## 物理验收

默认 `strict` 继续使用下表。两个模式都输出严格诊断字段。

| 检查项 | 严格验收条件 |
|---|---|
| 出口拉穿 | 净拉穿 ≥ **26 mm**，连续保持 ≥ **0.500 s** |
| 锚点稳定 | 左锚点材料滑移 ≤ **8.0 mm**，换手及夹点登记合规 |
| 孔口接触 | 480 Hz 线段保守扫掠穿透上界 ≤ **0.150 mm** |
| 绕孔卸载 | 右手全手残余载荷 < **0.015 N** 后进入绕孔 |
| 绕柱保持 | 有真实柱载荷记录，拉穿后仍满足最终绕柱合规 |
| 拉穿桌面支撑 | 左锚点到线尖的工作段须离桌且无桌面支撑。左侧未操作自由尾端允许轻触桌面 |
| 运行资格 | 完整原生回执、几何与模型 SHA-256 可验，物理进程自然退出 `0` |

## 操作视频

视频按真实原生轨迹的仿真时间以 **1×** 重建，均为 **1280×720、30 FPS、H.264**。
两片完整解码，每片三组快速运动抽检均检出 **0 个旧姿态残影像素**。

| 场景 | MP4 文件 | 时长 | 拉穿 | 左滑移 | 保守扫掠 |
|---|---|---:|---:|---:|---:|
| 长板 | `final_long_board_physics_guided_realistic.mp4` | 30.13 s | 35.717 mm | 6.089 mm | 0.1499983 mm |
| 紧致短板 | `final_compact_board_physics_guided_realistic.mp4` | 30.63 s | 39.247 mm | 6.688 mm | 0.1499923 mm |

服务器成片目录为 `runs/routing-p5-learning/agy-r31/videos/`。
两条试次都维持 0.500 s 拉穿保持，物理进程退出 `0`，送线接管期间均零专家回退。
短板相机清理异常发生在成片封装后，外层退出为 `0`。校验记录包含编码检查、时戳、轨迹与成片哈希。

## 安装与复现

### 环境

验证环境为 Linux、NVIDIA CUDA 12.8 工具链、Python 3.10、Isaac Sim 4.5、Isaac Lab 0.54.4、PyTorch 2.7.0+cu128、Warp 1.12.1。
先准备匹配的 Isaac/CUDA 环境，再在仓库根目录安装项目包。项目服务器路径使用 `source activate.sh`，其他安装路径可指定 `DH116_PYTHON`。

```bash
source activate.sh
python -m pip install -e . --no-deps --no-build-isolation
bash scripts/python.sh -B -m pytest -q tests
```

原生复现还需要本地 SDK 运行环境、段接触 manifest 与匹配的 RopeSim 构建、场景输入和冻结权重。
在 [验收登记](configs/runtime/readiness.json) 中按回执核对哈希。权重、构建、录像及数据集位于忽略的 `build/` 和 `runs/`。

### 布线入口

| 入口 | 用途 |
|---|---|
| [`scripts/python.sh`](scripts/python.sh) | 配置 Python、Isaac/USD 库与线程 |
| [`scripts/build_native.py`](scripts/build_native.py) | 构建 RopeSim 与 FP64 几何核，运行接触对照 |
| [`scripts/run_routing.py`](scripts/run_routing.py) | 原生桌面布线、专家示教和学习策略运行 |
| [`scripts/collect_routing_demos.py`](scripts/collect_routing_demos.py) | 封存原生控制窗、分组切分与 SHA-256 |
| [`scripts/train_cosserat_fgn.py`](scripts/train_cosserat_fgn.py) | 世界模型训练和预测评测 |
| [`scripts/train_routing_skills.py`](scripts/train_routing_skills.py) | 训练局部动作与扩散策略 |
| [`scripts/evaluate_routing.py`](scripts/evaluate_routing.py) | 按计划运行配对评测并汇总回执 |
| [`scripts/train_stereo_dlo.py`](scripts/train_stereo_dlo.py) | 导入原生双目帧、训练或评估 V8.2，并支持 V8.1 历史因果回放 |

### 复跑原生长板和短板

在项目服务器准备好登记的原始产物后，运行下列命令。每个板型各执行两路，写入新的输出目录。

```bash
set -e
gpu=0
segment=build/bore-segment-contact-r19
policy=runs/routing-p5-learning/agy-r23/fit-main-stage-small-a/diffusion.pt
fgn=runs/routing-p5-learning/agy-r19/fgn-v2-material-fit/full.pt
out="runs/routing-repro-$(date +%Y%m%d-%H%M%S)"

guide() {
  bash scripts/python.sh -B scripts/run_routing.py \
    --board "$1" --start-mode tabletop --nodes 81 --num-envs 2 --trials 1 \
    --seed 202622321 --jitter-mm "$2" --wire-ei 0.009 --max-windows 2400 \
    --gpu "$gpu" --gpu-min-free-mib 8192 --outer-timeout-s 1800 \
    --segment-contact-manifest "$segment/$3" --routing-policy physics_guided_diffusion \
    --routing-checkpoint "$policy" --skill-fgn-checkpoint "$fgn" \
    --skill-takeover thread_send --skill-perturbation clean --output "$out/$1"
}

guide one_peg_one_bore 2.0 routing_manifest.json
guide one_peg_one_bore_compact 0.0 routing_manifest-r22-compact.json
```

原生结果见各目录的 `routing_receipt.json`。R31 配对矩阵保存了五个工况的种子、材料、扰动、检查点和逐单元回执。
原生 RGB 复现沿用上方权重与板型参数，追加 `--perception-mode stereo_closed_loop --stereo-dlo-checkpoint runs/routing-p5-learning/agy-r41/offline/training/stereo.pt --stereo-dlo-size 1280x720 --stereo-baseline-m 0.16 --stereo-control-stride 3 --skill-takeover all --routing-gate-mode practical` 和 `--stereo-appearance orange`、`black_on_dark` 或 `compact_markerless`。

### 复核 V8.2 双目

将原生测试集和权重保留在归档目录，使用新的评测输出。该命令在同一原生留出集复核五种纯视觉方法。

```bash
archive=runs/routing-p4-perception/agy-r34
weights=runs/routing-p5-learning/agy-r41/offline/training
vision_out="runs/stereo-repro-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$vision_out"
ln -s "$(realpath "$archive/dataset")" "$vision_out/dataset"
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" \
  bash scripts/python.sh -B scripts/train_stereo_dlo.py evaluate \
  --output "$vision_out" --checkpoint-dir "$weights" --model-version 9 --v82 \
  --state-overlap-audit "$archive/dataset_integrity.json"
```

## 回执与复核

GitHub 上的 [readiness.json](configs/runtime/readiness.json) 登记本地封存回执与 SHA-256。
| 证据 | 回执路径 |
|---|---|
| 三项创新与 SHA-256 总台账 | `runs/routing-p5-learning/agy-r31/core_innovations_ablation.json` |
| 世界模型、软线 MPC 与反事实校准 | `runs/routing-p5-learning/agy-r31/innovation-1-evidence.json` |
| R41 双目基准、原生闭环与几何对照 | `runs/routing-p5-learning/agy-r41/result.json` |
| R42 阶段硬验收与 RGB 封存索引 | `runs/routing-p5-learning/agy-r42/result.json` |
| R40 低位双手接取与 SDF 脱困原生对照 | `runs/routing-p5-learning/agy-r40/result.json` |
| R38 送线几何、两柱两孔与统计 | `runs/routing-p5-learning/agy-r38/result.json` |
| R37 实用 / 严格与两柱两孔 | `runs/routing-p5-learning/agy-r37/result.json` |
| R35 五组与随机板配对 | `runs/routing-p5-learning/agy-r35/physical-result.json` |
| R33 五组复验和新增 OOD 配对 | `runs/routing-p5-learning/agy-r33/result.json` |
| R33 总台账 | `runs/routing-p5-learning/agy-r33/core_innovations_ablation.json` |
| 25 格原生配对矩阵 | `runs/routing-p5-learning/agy-r31/result.json` |
| R27 独占控制对照 | `runs/routing-p5-learning/agy-r31/r27-control-reference-evidence.json` |
| V8.1 双目、独占时延及因果滤波 | `runs/routing-p4-perception/agy-r36/result.json` |
| V8 1280×720 宽基线三法对照 | `runs/routing-p4-perception/agy-r34/result.json` |
| V7 三法、四域感知对照 | `runs/routing-p4-perception/agy-r30/result.json` |
| 操作视频与画质核查 | `runs/routing-p5-learning/agy-r31/videos/result.json` |

全量 CPU 与 CUDA 回归记录为 **581 passed，0 failed，0 skipped**。历史版本记录见 [CHANGELOG](CHANGELOG.md)。
