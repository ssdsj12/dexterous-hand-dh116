# DH116

唯一开发、构建和运行目录：/mnt/mydisk/xk/dh116。开发分支：11-17。

当前包为 src/dh116/，按 env、physics、rl、hand 分层。底层物理、接触、控制、几何守卫与生命周期由Teacher和Student共用。模型使用eager执行，关闭torch.compile。

## 环境与入口

~~~bash
cd /mnt/mydisk/xk/dh116
source activate.sh
python -m pip install -e . --no-deps --no-build-isolation
bash scripts/python.sh -B -m pytest -q tests
~~~

当前已安装环境：Python3.10、Isaac Sim4.5、IsaacLab0.54.4、PyTorch2.7.0+cu128、Warp1.12.1；原有环境未升级。CUDA12.8工具链与编译产物位于本地忽略的build/。

| 入口 | 用途 |
|---|---|
| scripts/python.sh | 当前Python/SDK库路径与线程设置 |
| scripts/build_native.py | ropesim、FP64几何核构建与真实flat接触对照 |
| scripts/prepare_scene.py | 实测场景/SDF/Reset数组及资产SHA验证 |
| scripts/train_teacher.py | 无相机 Teacher PPO、控制窗验证、冻结 Actor 的原生双目回放 |
| scripts/train_student.py | 封存数据的状态监督/BC，保留独立初态持出与准入 |
| scripts/run_student.py | Actor-only双RGB部署推理 |
| scripts/run_routing.py | 柔性线缆布线原生闭环专家运行与批量评测入口 |

构建使用vendor/ropesim和当前源码；build/scene_bundle保存真实SDF、完整凸包与独立的计划初态/实测Reset，不上传原始数据。新克隆需配置经过SHA核验的本地输入，不会自动伪造几何或监督。

Pinch、Tripod 和 Power 各自绑定原生指垫、桌面和双端支架。严格几何审计继续提供 FP64 凸包和 SDF 对照。完整抓取训练的接触与终止规则见下节。

## 单模板建场（SCENE-INIT-SPEEDUP R1）

共享运行时默认使用 Cloner 的 USD 继承克隆：env0 完成原资产、mount/mimic、材质与34碰撞体校验，再复制其余环境；原配置的支架存在时一并复制。精确复用 SDK 原作者的坐标量化顺序，保留 float64 origins；碰撞隔离使用 inverted groups，并保留全局物体碰撞。

128路建场准备实测由205.716s降至6.658s（30.9倍），不含诊断属性导出；包含SDK启动、全量对照写盘和关闭的整进程为40.976s。2/128路固定同组24D动作的两窗原生对照自然exit0：USD属性/世界变换、Reset、关节/线缆/奖励/守卫精确一致；接触行按真实身份排序后相同，float64力规约差异最大9.99e-16（原路径重复也存在求和顺序差异），未放宽任何门槛。

可显式选择 --scene-build-mode reference 进行旧路径对照。replicated 仅保留诊断入口：本次2路测试在app.close返回后以-6退出（GIL finalization），禁止进入PPO训练，默认不使用。完整CPU/CUDA回归182项通过（169 CPU、13 CUDA），证据及SHA见configs/runtime/readiness.json；本轮仅本地commit，不push。

## 三抓法 Teacher PPO

同一个训练入口使用 `--full-grasp` 启用双腕线缆局部参考、一次性参考姿态到位、实测双侧对向力、完全离架高度和连续保持。Pinch 与 Tripod 的非参与指保持原目标。左手在 −Y、右手在 +Y，两侧拇指相向。三个任务均从同钟 DeformX 接触对读取桌面和两个端支架载荷。恢复旧模型前应核对配方和来源 SHA。

完整抓握奖励使用同钟 DeformX 接触对生成有界的逐指轻载进度。双手已对向承载时，由手对线缆的向上受力、桌面与两端支架的竖向卸载以及线缆中位点和低点共同引导预抬升。离架前后使用同一势函数。成功须满足实测对向承载、完全离架、净抬升 30 mm、连续保持 5 s 与滑移不超过 0.5 mm。非目标载荷超过 0.05 N 或原始手部反力达到 40 N 时重新累计 Hold，探索阶段仍按连续成本计分。

三抓法的完整抓握配方额外读取每个 DeformX 子步的必需指垫法向力。Pinch 鼓励拇指与食指各承担 50%，Tripod 鼓励拇指承担 50%、食指与中指各承担 25%，Power 保留掌面与五指的对向包握。三种抓法都鼓励左右手总法向力均衡。当前三抓法配方关闭每手总力带，策略自行探索夹紧力度。缺垫、无力和错侧得零分，单子步尖峰只占该 SDK 步的 1/12。奖励按每局新高计分，日志记录均分分数、每手法向力和有双手载荷时的相对差。

完整抓握训练在每局内只对首次改善的接近、手势、左右轻载、预抬升、离架高度和保持时间追加有界奖励。新一局用实测 Reset 值初始化峰值。离架奖励要求无外部支撑和真实双侧承载。手腕目标按实际局部驱动行程核对，修正后重新读回到同一世界坐标系，保留 2.1 mm 桌面投影。

三抓法各支持 4096 环境。生产运行使用各自同源、同规模且自然退出的两窗收据。1024 次 PPO 更新共 32,768 个控制窗。训练关闭相机，恢复点和原生日志只写本地。

完整抓取 PPO 对每个候选更新计算实际 rollout 的步后精确 KL，超限时一并回滚模型、Adam 和 RNG 再退避。`latest.pt` 保存已完成更新的恢复点，`best.pt` 保存产生评分轨迹的策略。双目回放从经过来源核验的训练检查点提取 Actor，在两路环境执行。

腕部指令限速为平移 0.05 m/s、旋转 1.0 rad/s，主动指关节为 1.2 rad/s，被动关节限速为 3.0 rad/s。动作仍为 24D，教师与学生部署按同一动作 SHA 校验。

`--dof-mode grasp_lift` 在支架两端的近线预抓位 Reset。双手从首窗起可以沿世界 Z 上下移动，腕部 XY、旋转与非参与手指保持锁定。Pinch、Tripod 和 Power 分别学习 8、10、14 个动作坐标。`--dof-mode finger_only`（别名 `--finger-only`）使用同一预抓位，只学习 6、8、12 个手指坐标。显式加入 `--gated-lift` 时，夹紧前双腕独立探索 Z。完整双侧对向承载连续 96 个 SDK 步后，锁存实测参与指角度并在 ±0.04 rad 内微调，双腕按两个旋转驱动盒的共同余量共享上提增量。失载后下一 SDK 步停升并释放指角窄带，重新夹稳时刷新参考。到达目标高度后维持腕位以验证持续保持。PPO 采样、概率、熵和 KL 使用各窗保存的同一动作掩码。

Pinch 的近线 Reset 和闭合参考采用单独拟合的右腕与拇指、食指姿态。两路原生控制器实测均能在原有柔性线缆上双侧承载并净抬升 30 mm。终局 Hold 仍受 0.5 mm 滑移条件限制。

低自由度 PPO 启动需要同配方的实测 Reset 对位，两个腕部的最大误差须在 10 mm 和 0.15 rad 内。用 `--warm-start` 和 `--warm-start-sha256` 可将验证过的 finger_only 模型权重载入 grasp_lift，重新建立 Adam、采样状态和计数。

完整抓取模式使用 FP32 指垫 SDF 和原生接触对。指垫顺应超过 0.8 mm、非目标手部网格载荷超过 0.05 N、跟踪滞后超过 10 mm、mimic 误差超过 0.08 rad、接近关节限位及原生反力超过 15 N 时产生有界连续扣分。提交给 PhysX 的每网格反力限幅为 40 N，奖励使用原始测量。线缆掉出桌面、关节超过硬限位 0.25 rad、指垫间隙低于 -3 mm、达标后复触支撑及成功分别统计。共享求解器错误、接触索引或数量错误，以及活跃环境的 SDK 或线缆状态异常，拒收本窗。独立接触行的无效力数据从规约和反力提交中剔除，受影响环境在窗末单独 Reset。已终止环境保留最后一次有限的测量。

物理 480 Hz，控制 60 Hz。每窗 8 步，PPO 每 32 窗更新，完整回合默认 600 窗（10 秒）。硬终止在窗末只重置受影响的环境。超时截断保留价值自举。默认使用 `official_cache` 单次读回与 minibatch KL 早停。每 25 轮、最佳更新及最后一轮原子保存 checkpoint。实例按物理 GPU UUID 加锁。

在 gated_lift 模式，参与手指采用参考姿态和上一物理步的逐垫法向载荷引导。动作是有界的策略残差，两端仍保留全幅控制。Pinch 按两指均载，Tripod 按拇/食/中指 2:1:1，Power 根据掌面接触调整包覆行程。抓稳后在实测姿态附近继续调力并协同抬腕。任一侧掉载后，双腕可以分别上下找线，再次连续夹稳 96 个物理步（0.20 s）才恢复协同抬升。完整课程中，双侧实际对向承载且桌面反力合格、非目标接触和力饱和检查通过时，每秒获得 3 分，每回合最多 2 分。两环境下用 `--closure-check-windows 120` 可对照同一闭环在原始腕高和微降腕高下的实际读数，独立于策略训练。

Power 的原生包握沿用 MuJoCo 参考的腕姿和指节围合。线进入掌内后卷曲四指，再收拢拇指。拇指近节和中节通过 DeformX 接入真实碰撞及反力回传。一只手可以先保持，双手均稳定包握 0.20 s 后才同步抬腕。 双侧稳定包握一旦解锁，腕部 Z 动作可直接进入同步抬腕控制，闭合前的腕姿对齐条件继续用于预抓取。`scripts/prepare_scene.py --power-wrap-output` 从原有 Power 场景生成带拇指碰撞网格的场景包。

### Teacher 抓取课程

三种抓法在 `--full-grasp --dof-mode grasp_lift --gated-lift` 训练时使用同一课程序列。每路环境在每个回合内按顺序达标。每路环境连续 3 个完整回合维持当前课的条件至自然局末，或获得正式成功，才从下一局升一级。硬失败或局末失守清零连续数。PPO 更新和探针截断不计入。第 5 级执行最终验收。同源检查点保存各环境的等级和连续数，恢复时从新的物理回合开始。

| 课 | 当路连续实测条件 | 一次奖励 |
|---|---|---:|
| 1 | 双手在各自正确一侧至少有一个必需垫带载，连续 8 个 SDK 步 | +1 |
| 2 | 双手全部必需接触体形成对向承载，连续 0.20 s | +2 |
| 3 | 双手维持抓握，完全离架，线缆净升至少 5 mm，连续 0.10 s | +4 |
| 4 | 同样条件下净升至少 15 mm，连续 0.50 s | +8 |

每课均检查非目标接触和反力代价。两级离架课还要求滑移上界可证且不超过 0.5 mm。达标条件中断时，当前课重新计时。日志 `curriculum_metrics` 记录各级达标环境在控制窗中的平均占比、课程深度及奖励。最终成功可在任意轮达成，仅按真实离架 30 mm、连续保持 5 s 和滑移不超过 0.5 mm 计数。

### Native stereo replay

用当前配方的已核验 2 或 512 环境 checkpoint 在两路环境中回放冻结 Actor。命令中的路径和 SHA 取自同一次经过验证的训练。

~~~bash
bash scripts/python.sh -B scripts/train_teacher.py \
  --preview-checkpoint /path/to/latest.pt --preview-checkpoint-sha256 SHA256 \
  --grasp power --gpu 3 --output runs/stereo-preview \
  --preview-windows 90 --preview-every 15
~~~

三视图采用同次原生渲染。`configs/cameras/student_stereo.json` 固定 80 mm 双目基线和 86° 水平视场，两台相机从操作者 +X 侧上方朝操作区俯视。原始 RGB 时钟与测得的 SDK Reset 后时钟逐帧校验，容差为 1 µs。橙色管状显示跟随实测线缆节点。左手位于线缆 −Y 侧，右手位于 +Y 侧，双手拇指朝内。每个采样窗口保存第三人称和左右 RGB、帧时钟及 `student_rgb.pt`。原始 RGB 包供 `run_student.py` 使用，`train_student.py` 读取通过资格校验并封存的数据集。

## 验证与资格

当前验证摘要见configs/runtime/readiness.json。有界控制窗通过不授予抓取或完整回合成功资格；正式Student训练仍需合格Teacher与双目来源，R2和未验证Force Proxy保持关闭。

测试覆盖PPO/Adam/RNG恢复、原网络数值基线、4096样本KL、局部Reset隔离、真实flat接触规约、1µm守卫和SDF边界回退、Student信息隔离及固定双RGB时序合同。

## 柔性线缆布线

### 首版交付与物理规格

Isaac 原生闭环专家能够在已知治具位姿下，从无端支架的桌面起手，完成固定板一柱一孔 `one_peg_one_bore` 的取线、坐钉、穿孔、出口换手及拉穿保持。单孔另复现水平、上倾 15°、上倾 30°和外偏 15°。成功以实际出口接夹后净拉穿至少 **26 mm**、连续保持至少 **0.500 s**、前序过钉合规与 480 Hz 峰值段扫穿透不超过 **0.15 mm** 判定。

| 项目 | 首版验证配方 |
|---|---|
| 线缆 | 长 **1.0 m**、直径 **10 mm**、弯曲刚度 **EI = 0.009 N·m²**。采用 **81 节点**，标称相邻间距 **12.5 mm** |
| 孔套 | **16 mm** 净孔、**4 mm** 轴向薄壁，线与孔理论单侧间隙 **3 mm**。带入口倒角的水密网格用于烘焙 DeformX SDF，PhysX 使用保留孔腔的凸扇区碰撞 |
| 时钟与运行 | **480 Hz** 物理、**60 Hz** 控制，**0 次 PPO 更新**。表中原生进程均正常关闭并自然退出 **0** |

同一根 1 m 线在 41 节点下的标称间距为 25 mm。41 与 81 节点均通过空中水平孔对照，同轮桌面水平孔对照分别为 0/2 和 2/2。首版因此采用 81 节点，并在相邻节点之间做连续线段扫掠。

### 模块与闭环状态机

| 模块 | 职责 |
|---|---|
| `src/dh116/physics/bore.py` | 构建水密带孔网格与凸扇区，烘焙并复测孔口 SDF。提供相邻节点线段的扫掠检测，由运行时每个 480 Hz 物理步采样 |
| `src/dh116/env/routing.py`、`configs/tasks/routing.json` | 构建无端支架桌面、固定板及孔套和绕线柱。在 USD 和求解器中核对未使用治具槽的隔离。提供六种单孔和一柱一孔配方 |
| `src/dh116/rl/routing.py`、`scripts/run_routing.py` | 读取实测手部、线缆和接触状态，执行分阶段闭环专家。提供场景规划、原生运行、试验参数和逐组回执 |

一柱一孔的桌面主路径包含 11 个阶段。

~~~text
pickup_descend → pickup_raise_for_power → airborne_power_wrap
  → dual_handoff_lift → terminal_regrasp → whole_wire_lift
  → route_peg → thread_send → thread_bypass → thread_receive → thread_pull
~~~

右手先下探并捏住线，左手在局部离桌后接稳并包握。双臂共抬后，右手在空中重抓线尾。整线离桌后坐钉并送线，右手卸载绕到孔口另一侧，重新夹持并拉穿保持。单孔走相应子路径。 `RoutingAnchorLedger` 记录左右手的材料站位、计划松开及新锚点，出口接夹驻留合格后登记换手。

### 关键工程改动

1. **桌面起抓和交接。** 将右手 `finger11`、`finger12` 和 `finger21` 的实测阻尼从 **0.20** 提高到 **0.70 N·m·s/rad**。包络切入时维持单调保压，左掌承载确认后双臂共抬。
2. **空中重抓。** 实测右手碰撞网格相对桌面的净空，满足条件后切入 `R_SEND_Y_QUAT_WXYZ`，再根据线尾位置和切向重抓。
3. **出口绕孔。** 上倾 30° 和一柱一孔使用实测接触法向的反向撤离方向。每段平移检查桌面、孔套及在用治具的净空，全手载荷低于 **0.015 N** 后才进入绕行。
4. **坐钉和送线。** 使绕线路径靠近孔的纵向平面，左手坐钉位内收后移，并限制前送，给 `+X` 钉端留出防滑脱余量。一柱一孔最大送线行程为 **125 mm**，保留右手夹点与孔心之间的 10 mm 轴向进给余量。
5. **抖动对齐。** 右指绑定实测节点 51，左掌以节点 35 注册查询框，随弯曲线缆连续投影，接管时锁存实测材料站位。半径 2 mm 的桌面平移下，R10 的 **19** 个前段失败样本全部越过起抬与包络交接。沿用同批种子的完整回合成绩从 **9/30** 提升到 **26/30**。

### P1–P3 原生验收

| 阶段与用例 | 结果 | 480 Hz 峰值段扫穿透 |
|---|---|---:|
| P1 Gate 1A，水平孔空中，41 节点 | **2/2** | 0.0132 mm |
| P1 Gate 1A，水平孔空中，81 节点 | **2/2** | 0.1033 mm |
| P1 Gate 1B，水平孔桌面，41 / 81 节点对照 | **0/2** / **2/2** | 81 节点 0.1101 mm |
| P2 桌面水平孔 `horizontal_single_bore` | **2/2** | 0.1000 mm |
| P2 桌面上倾 15° `up15_single_bore` | **2/2**，历史复现回执 | 0.1365 mm |
| P2 桌面上倾 30° `up30_single_bore` | **2/2** | 0.0235 mm |
| P2 桌面外偏 15° `outward15_single_bore` | **2/2**，历史复现回执 | 0.1162 mm |
| P2 桌面上倾 45° `up45_single_bore` | **0/2**，边界归档 | 0.0324 mm |
| P2 桌面下倾 15° `down15_single_bore` | **0/2**，边界归档 | 0.1014 mm |
| P3 一柱一孔桌面，标称 | **2/2** | 0.0962 mm |
| P3 一柱一孔桌面，+Y 定向扰动 | **2/2** | 0.0770 mm |
| P3 一柱一孔桌面，30 次正式抖动 | **26/30（86.7%）** | **0.0967 mm** |

正式评测达到按成功次数定义的 **23/30** 门槛，Wilson 95% 置信区间为 **70.3%–94.7%**。成功回合平均净拉穿 **37.553 mm**、最小 **34.026 mm**，均连续保持 **0.500 s**。四次失败均在 `thread_bypass`。15 组各运行两路，由 GPU 0 和 2 执行。沿用 R10 种子 `2026120203` 至 `2026120217`，两手和线在半径 **2 mm** 的桌面圆盘内共同偏移，治具固定。

历史三抓法的 **49 个顶层字段**与当期布线 `routing_native_r11` 分区登记。P1、P2 和 P3 的每份回执、源码及求解器身份可按 SHA-256 核验。[布线及历史资格登记](configs/runtime/readiness.json)

~~~text
routing_source_sha256: d2ccd86fec34a521b8d8c0cf5f89a60bd5e749e3430cc3947f3e968c1590d6ff
ropesim_binary_sha256: 79756dc1ad7346e560d3bb25c00c661fb0c6255aa0abe8859f17cd718960b2f5
~~~

### 快速复现与回归

下例在本项目目录和经核验的 Isaac/CUDA 环境下执行。原生复现需要本地 SHA 绑定的段接触候选 manifest、求解器及配套资格回执。发布分支提供入口和回执索引，复现所需构建和运行产物由本地环境提供。每次原生调用执行一组两路，选择当前空闲 GPU，并使用新的输出目录。

~~~bash
cd /mnt/mydisk/xk/dh116
routing_manifest=build/bore-segment-contact-r19/routing_manifest.json

bash scripts/python.sh scripts/run_routing.py \
  --board horizontal_single_bore --start-mode tabletop --nodes 81 \
  --num-envs 2 --trials 1 --max-windows 2040 --gpu 0 --outer-timeout-s 720 \
  --segment-contact-manifest "$routing_manifest" \
  --output runs/routing-repro-horizontal

bash scripts/python.sh scripts/run_routing.py \
  --board one_peg_one_bore --start-mode tabletop --nodes 81 \
  --num-envs 2 --trials 1 --max-windows 2400 --gpu 2 --outer-timeout-s 720 \
  --segment-contact-manifest "$routing_manifest" \
  --output runs/routing-repro-one-peg-one-bore

bash scripts/python.sh -B -m pytest -q tests
git diff --check
~~~

复现正式抖动设置时，对一柱一孔命令逐组增加 `--jitter-mm 2.0 --seed <seed>` 并分配独立输出目录。原生摘要为各输出目录内的 `routing_receipt.json`。本次全量 CPU/CUDA 回归为 **319 passed**。

### 边界与后续路线

- **边界姿态**：上倾 45° 的归档样本卡在重新夹持恢复，下倾 15° 的样本卡在孔出口接夹。正式一柱一孔的四次失败均因绕孔前全手残余载荷仍高于卸载门槛。
- **P4 感知与规格扩展**：对照真值与双目估计的孔心、孔轴和线缆中心线，逐项验证线长、直径与 EI 的变化，以及更复杂固定板的复现范围。
- **P5 学习评测**：在线比较闭环专家和 Fixture-Aware PIGNN 修正，用已核验轨迹对照 Student 的 BC 与 BC＋DAgger，并分别在留出的治具和线材上评测。

## 源码树

~~~text
src/dh116/__init__.py
src/dh116/cuda_measurements/__init__.py
src/dh116/cuda_measurements/hull_support.cu
src/dh116/cuda_measurements/hull_support.py
src/dh116/cuda_measurements/pad_support.cu
src/dh116/cuda_measurements/pad_support.py
src/dh116/env/__init__.py
src/dh116/env/cameras.py
src/dh116/env/contracts.py
src/dh116/env/lifecycle.py
src/dh116/env/routing.py
src/dh116/env/scene.py
src/dh116/hand/__init__.py
src/dh116/hand/articulation.py
src/dh116/hand/kinematics.py
src/dh116/hand/safety.py
src/dh116/physics/__init__.py
src/dh116/physics/bore.py
src/dh116/physics/diagnostics.py
src/dh116/physics/geometry.py
src/dh116/physics/runtime.py
src/dh116/physics/solver.py
src/dh116/physics/stereo_match.py
src/dh116/physics/vision.py
src/dh116/physics/wire.py
src/dh116/rl/__init__.py
src/dh116/rl/device.py
src/dh116/rl/ppo.py
src/dh116/rl/qualification.py
src/dh116/rl/reward.py
src/dh116/rl/routing.py
src/dh116/rl/student_data.py
src/dh116/rl/student_model.py
src/dh116/rl/teacher.py
src/dh116/rl/training.py
~~~

布线配方位于 `configs/tasks/routing.json`，由布线场景构建和原生入口共同读取。

## 数据和发布

assets/、resources/、deploy/、vendor/保留。旧实验和恢复证据位于/mnt/mydisk/xk/archive/dh116-root-cleanup-20261124，项目内不保留历史runs/数据；runs/用于新的显式运行输出。

生成目录、缓存、原始数据、模型与日志不提交。Ubuntu提交后，由Windows导入同一commit并推送，核对GitHub SHA。PR #2保持Draft，不自动合并。
