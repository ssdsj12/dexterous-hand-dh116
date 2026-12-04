# DH116 双灵巧手柔性线缆穿线

两只 DH116 灵巧手从桌面取起柔性线缆，将线缆绕过定位柱、送入孔套，再于出口换手拉穿。
系统在 **Isaac Sim 4.5** 中运行，使用 **RopeSim 81 节点柔性杆、480 Hz 物理与 60 Hz 闭环控制**。
当前验证覆盖一柱一孔长板 `one_peg_one_bore` 和紧致短板 `one_peg_one_bore_compact`。

R31 的 **Physics-Guided Diffusion 严格通过 8/10**，送线接管期间专家回退为 **0**。
控制评测使用仿真几何观测，V7 双目感知在独立的原生 RGB 留出集上评测。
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
| 2. 无标记双目 V7 | 校正后的双目 RGB、相机标定 | 3D 中心线、线尖、柱端点和孔心观测，有效性与置信度 | [网络](src/dh116/physics/stereo_dlo_net.py)、[三维重建](src/dh116/physics/routing_perception.py) |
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

### 3. 无标记低对比双目 3D 感知 V7

V7 用双目极线特征提取线缆脊线与治具关键点，融合标定几何和网络视差后做三角化。
线尖跟踪和治具锁存仅使用当前及历史帧。孔轴在此配方中继续使用朝向先验。

在 **876 对原生留出帧**上，V7 中心线检出 **876/876**，其中黑线配深灰桌 **237/237**，颜色基线为 **0/237**。
中心线、线尖、柱心与孔心联合检出 **742/876（84.7%）**。四域依次为橙线、黑线深灰桌、杂乱背景、紧致短板。

| 方法 | 四域中心线 MAE（mm） | 中心线检出 | 联合检出 |
|---|---|---:|---:|
| 颜色阈值与色标 | 8.98 / — / — / — | 216/876 | 0/876 |
| 独立单目头 | 12.64 / 18.79 / 16.93 / 20.54 | 876/876 | 721/876 |
| **V7 双目融合** | **10.22 / 17.29 / 14.56 / 19.90** | **876/876** | **742/876** |

| V7 留出场景 | 线尖 MAE | 柱心 MAE | 孔心 MAE | RGB→3D P95 |
|---|---:|---:|---:|---:|
| 橙线 | 33.12 mm | 9.05 mm | 19.94 mm | 15.86 ms |
| 黑线配深灰桌 | 34.86 mm | 8.49 mm | 22.77 mm | 11.74 ms |
| 未见杂乱背景 | 33.06 mm | 12.11 mm | 12.35 mm | 11.16 ms |
| 无标记紧致短板 | 66.75 mm | **4.01 mm** | 40.32 mm | 11.38 ms |

独占 RTX 4090 上，四域完整 RGB→3D 管线的 P95 均低于感知的 60 Hz 预算，计时包含重建和时序更新。
视觉闭环下一步是接入置信度门控，用双目观测替换仿真几何读数，再计量相机采集、感知和控制的总时延与严格通过率。

### 未见线材与板型

护盾使用右手夹点到线尖或过孔截面的实测垂度，并在孔局部坐标内尝试抬升定心、俯仰补偿和分档进给。候选仍须通过原生 FP64 扫掠与手部净空认证。
R33 原五组复验严格通过 **6/10**，其中 **6/10** 满足自主资格，送线接管窗均零专家回退。
各组物理通过数为 long-clean 1/2 / long-noisy 1/2 / compact 2/2 / soft-noisy 1/2 / stiff-noisy 1/2。R31 并发配对对照为 8/10。

| 新增配对工况 | 板面宽 × 高（m） | EI（N·m²） | 引导扩散 | 专家 |
|---|---:|---:|---:|---:|
| 宽板与治具偏移 | 1.144 × 0.475 | 0.010 | 0/2 | 0/2 |
| 随机紧致短板 | 0.944 × 0.447 | 0.010 | 0/2 | 0/2 |
| 紧致短板与软线 | 1.080 × 0.460 | 0.005 | 0/2 | 0/2 |
| 随机板面与软线 | 0.901 × 0.426 | 0.005 | 0/2 | 0/2 |

GPU 0 独占运行 `soft-noisy` 的重规划 P95 为 **24.89 ms**，超过 **16.7 ms**。
独占长板干净组重规划 P95 为 **16.09 ms**，低于 **16.7 ms**。
26 个试次的严格条件、留出板几何、逐路拉穿、滑移、扫掠、桌面载荷和失败原因均登记在 R33 回执。

## 物理验收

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
| [`scripts/train_stereo_dlo.py`](scripts/train_stereo_dlo.py) | 导入原生双目帧、训练及评估 V7 |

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
两组长板用种子 `202622321` 与 2 mm 初态抖动，短板同种子、零初态抖动。
软、硬线分别用 `18301`、`18302`，EI 为 `0.005`、`0.015`，开启观测噪声。五组外加动作扰动均为 0 mm。

### 复核 V7 双目留出集

将原生测试集和权重保留在归档目录，使用新的评测输出。该命令在独占卡上复核三种感知方法。

```bash
archive=runs/routing-p4-perception/agy-r30
vision_out="runs/stereo-repro-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$vision_out"
ln -s "$(realpath "$archive/dataset")" "$vision_out/dataset"
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" \
  bash scripts/python.sh -B scripts/train_stereo_dlo.py evaluate \
  --output "$vision_out" --checkpoint-dir "$archive" --model-version 7 \
  --state-overlap-audit "$archive/dataset_integrity.json"
```

## 回执与复核

以下路径相对于项目根目录，指向已封存的本地证据。GitHub 上的 [readiness.json](configs/runtime/readiness.json) 登记文件及 SHA-256。

| 证据 | 回执路径 |
|---|---|
| 三项创新与 SHA-256 总台账 | `runs/routing-p5-learning/agy-r31/core_innovations_ablation.json` |
| 世界模型、软线 MPC 与反事实校准 | `runs/routing-p5-learning/agy-r31/innovation-1-evidence.json` |
| R33 五组复验和新增 OOD 配对 | `runs/routing-p5-learning/agy-r33/result.json` |
| R33 总台账 | `runs/routing-p5-learning/agy-r33/core_innovations_ablation.json` |
| 25 格原生配对矩阵 | `runs/routing-p5-learning/agy-r31/result.json` |
| R27 独占控制对照 | `runs/routing-p5-learning/agy-r31/r27-control-reference-evidence.json` |
| V7 三法、四域感知对照 | `runs/routing-p4-perception/agy-r30/result.json` |
| 操作视频与画质核查 | `runs/routing-p5-learning/agy-r31/videos/result.json` |

R31 总台账 SHA-256 为 `a1df353713328862be6954a13703000c9de02a7a904c691af656893016e034fb`。
全量 CPU 与 CUDA 回归记录为 **518 passed，0 failed，0 skipped**。历史版本记录见 [CHANGELOG](CHANGELOG.md)。
