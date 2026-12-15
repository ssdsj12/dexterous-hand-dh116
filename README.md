# DH116 双灵巧手柔性线缆穿线

两只 DH116 灵巧手从桌面取起柔性线缆，将线缆绕过定位柱、送入孔套，再于出口换手拉穿。
系统在 **Isaac Sim 4.5** 中运行，使用 **RopeSim 81 节点柔性杆、480 Hz 物理与 60 Hz 闭环控制**。
当前验证覆盖一柱一孔长板 `one_peg_one_bore` 和紧致短板 `one_peg_one_bore_compact`。

R31 的 **Physics-Guided Diffusion 严格通过 8/10**，送线接管期间专家回退为 **0**。
几何状态控制提供已认证基线。原生 RGB 闭环默认使用 V8.1，另可启用 R44 全分辨率深度、触觉约束的带状融合与悬空刚度识别。
训练使用示教和在线重标数据，运行时使用冻结检查点。

## 2026-12-15 · 三维 EI 联合辨识

桌面双目穿线默认使用 `--ei-refinement joint`。在三次独立观测通过原有受力、滑移和一致性检查后，三个窗口各自重建三维线形，并共享一个弯曲刚度。力矩评分使用固定的归一化尺度。只有视觉和力矩两项汇总误差都不增加、联合评分下降且原有物理检查通过时，才采用细化值。否则保留已认证的网格中位数。`--ei-refinement grid` 可用于复现实验对照。

R212 至 R217 已锁定记录的配对回放中，黑线 8 条的平均绝对相对误差从 11.95% 降至 10.39%，橙线 22 条从 4.62% 降至 4.38%。这些数据仅衡量已有锁定样本的辨识误差。当前版本尚未重新完成原生穿孔、交接与持续保持验收。以下早期实验结果对应各自的历史版本。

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
| 4. Route 1 视触控制 | 双目线形、当前抓持载荷、FK 和孔轴 | 腕部增量、交接与送线命令 | [原生调度](src/dh116/rl/routing.py)、[交接](src/dh116/rl/routing_handoff.py) |
| 5. FP64 保守安全护盾 | 候选动作、线缆及治具几何、关节限位 | 认证动作、几何避让或停止，以及阻断原因 | [保守扫掠](src/dh116/physics/bore.py)、[原生调度](src/dh116/rl/routing.py) |

Route 1 使用因果视觉、触觉与 FK 控制送线，并以 Cosserat-FGN 预测约束动作。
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

### R44 全分辨率深度与触觉融合

固定夹具从全幅视差点云拟合。在线深度只在可见线缆附近计算，81 节点带状求解结合 Huber 视觉残差、触觉与正运动学锚点、弧长与弯曲先验。EI 通过悬空段光学挠度与腕部测力估计，达到资格后才驱动 Cosserat-FGN。

| R34 原生留出域 | 中心线 MAE V8.1 → R44（mm） | 线尖 MAE V8.1 → R44（mm） | R44 柱心 / 孔心 MAE（mm） | R44 联合检出 | R44 RGB→3D P95（ms） |
|---|---:|---:|---:|---:|---:|
| 黑线深灰桌 | 10.16 → 49.79 | 20.38 → 95.98 | 23.14 / 15.59 | 173/215 | 24.82 |
| 紧致短板 | 11.97 → 59.74 | 58.88 → 132.44 | — / 48.28 | 0/227 | 24.87 |
| 橙线 | 7.77 → 36.06 | 12.11 → 118.90 | 27.69 / 10.50 | 175/215 | 21.09 |
| 未见杂乱背景 | 13.68 → 36.65 | 15.22 → 103.52 | 36.91 / 8.11 | 162/202 | 20.30 |

离线测量在共享 GPU 0 上完成，包含稀疏深度与带状解算，开局稠密扫描另计。归档帧缺少同步的完整触觉输入。

**R44 原生 RGB 资格。** 开局输出候选 10/10 路，达到柱心 ≤6 mm、孔心 ≤3 mm 的试次为 0/10。独立悬空探针锁定 EI 0/8 次。
桌面抓线交接（橙线 / 黑线 / 短板）为 **0/10 / 0/10 / 0/10**，空中自主实用通过（橙线 / 黑线）为 **0/6 / 0/6**，端到端桌面自主实用通过为 **0/4 / 0/4**。GPU 占用、相机退出码及逐路原因见 R44 回执。
紧致短板按已知夹具长度范围排除与板面无关的长结构。最终两路短板补测在柱心不可用时停止，保留 V8.1 作为默认路径。

**R50 实测。** 夹具精度 8/10，EI 锁定 8/8，离线联合检出 827/859。桌面交接（橙线 / 黑线 / 短板）为 **0/10 / 0/10 / 0/10**，空中实用通过（橙线 / 黑线）为 **0/6 / 0/6**，10/12 路实际穿出，最长露线 13.05 mm，线尖 MAE 为 37.03 / 24.05 mm。桌面全流程 **阶段 B 门控未达到，未运行**。该轮仅测单柱单孔，使用 `--routing-policy visuotactile`。送线预算依据实测 FK 与入口净空更新，计划行程上限为 125 mm。孔后交接使用双目校准的有效悬臂，FGN 提供风险前瞻，480 Hz FP64 联锁独立监测实际扫掠。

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
| [`scripts/evaluate_routing.py`](scripts/evaluate_routing.py) | 按计划运行配对评测并汇总回执 |
| [`scripts/train_stereo_dlo.py`](scripts/train_stereo_dlo.py) | 导入、训练和评估双目模型，使用 `depth-fit` 校准 R44 原生视差 |

### 复跑原生长板和短板

在项目服务器准备好登记的原始产物后，运行下列命令。每个板型各执行两路，写入新的输出目录。

```bash
set -e
gpu=0
segment=build/bore-segment-contact-r19
stereo=runs/routing-p5-learning/agy-r60/training/stereo.pt
depth=runs/routing-p5-learning/agy-r44/depth-model/routing_depth.pt
fgn=runs/routing-p5-learning/agy-r19/fgn-v2-material-fit/full.pt
out="runs/routing-repro-$(date +%Y%m%d-%H%M%S)"

route1() {
  bash scripts/python.sh -B scripts/run_routing.py \
    --board "$1" --start-mode tabletop --nodes 81 --num-envs 2 --trials 1 \
    --seed 202622321 --jitter-mm "$2" --wire-ei 0.009 --max-windows 2400 \
    --gpu "$gpu" --gpu-min-free-mib 8192 --outer-timeout-s 1800 \
    --segment-contact-manifest "$segment/$3" --routing-policy visuotactile --routing-gate-mode practical \
    --perception-mode stereo_closed_loop --stereo-dlo-size 1280x720 --stereo-baseline-m 0.16 \
    --stereo-dlo-checkpoint "$stereo" --routing-depth-checkpoint "$depth" --skill-fgn-checkpoint "$fgn" \
    --routing-studio --stereo-appearance "$4" --output "$out/$1"
}

route1 one_peg_one_bore 2.0 routing_manifest.json orange
route1 one_peg_one_bore_compact 0.0 routing_manifest-r22-compact.json compact_markerless
```

原生结果见各目录的 `routing_receipt.json`。R31 配对矩阵保存了五个工况的种子、材料、扰动、检查点和逐单元回执。
空中试次使用 `--start-mode airborne --jitter-mm 0`。旧学习策略的实验回执按对应历史提交或归档复核。

### 复核双目与训练原生深度校准

使用独立输出目录运行归档的纯视觉对照。R44 深度头在同一冻结帧划分上训练。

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

### 训练 R44 原生视差校准

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/python.sh -B scripts/train_stereo_dlo.py depth-fit --native-root runs/routing-p4-perception/agy-r34/native --output runs/reproduce-r44/depth-model --device cuda:0 --epochs 16
```

## 回执与复核

GitHub 上的 [readiness.json](configs/runtime/readiness.json) 登记本地封存回执与 SHA-256。
| 证据 | 回执路径 |
|---|---|
| 三项创新与 SHA-256 总台账 | `runs/routing-p5-learning/agy-r31/core_innovations_ablation.json` |
| 世界模型、软线 MPC 与反事实校准 | `runs/routing-p5-learning/agy-r31/innovation-1-evidence.json` |
| R41 双目基准、原生闭环与几何对照 | `runs/routing-p5-learning/agy-r41/result.json` |
| R45 双速率双目、双手 EI 与低力夹持验收 | `runs/routing-p5-learning/agy-r45/result.json` |
| R46 触觉制动、尖端材料对齐与双手 EI 验收 | `runs/routing-p5-learning/agy-r46/result.json` |
| R47 触觉接力与 FK 远端约束验收 | `runs/routing-p5-learning/agy-r47/result.json` |
| R48 世界坐标视触融合与分阶段原生验证 | `runs/routing-p5-learning/agy-r48/result.json` |
| R49 单柱单孔视触阻抗、接力与孔后延续 | `runs/routing-p5-learning/agy-r49/result.json` |
| R50 入口几何限位、掌兜对位与悬臂校准 | `runs/routing-p5-learning/agy-r50/result.json` |
| R44 深度、融合、EI 与原生分阶段实测 | `runs/routing-p5-learning/agy-r44/result.json` |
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

全量 CPU 与 CUDA 回归记录为 **633 passed，0 failed，0 skipped**。历史版本记录见 [CHANGELOG](CHANGELOG.md)。
