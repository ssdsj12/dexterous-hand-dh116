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
| scripts/run_routing.py | 柔性线缆布线原生运行、专家示教与策略执行 |
| scripts/collect_routing_demos.py | 按完整条件分组封存原生控制窗与数据集 SHA-256 |
| scripts/train_cosserat_fgn.py | 训练残差图模型并复核几何、风险与拓扑消融 |
| scripts/train_routing_skills.py | 训练分技能 BC、DAgger、动作块、DDIM 和双目 Student |
| scripts/evaluate_routing.py | 配对种子的技能原生评测与回执汇总 |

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

## P4 扩展与 P0/P1 原生安全验证

### 双目、线材规格与标定

双目链路在校准后的两个固定视角重建线缆中心线、可见线尖和治具局部坐标。孔盘候选通过平面与 50 mm 格位约束筛选。视场内中心线重建与能否可靠控制穿孔分别计量。

| P4-A 运行 | 线中心线误差中位数 | 线尖误差中位数 | 孔心误差中位数 | 有效线尖帧 |
| --- | ---: | ---: | ---: | ---: |
| 水平单孔双目审计 | 2.77 mm | 12.68 mm | 5.03 mm | 52.1% |
| 一柱一孔双目审计 | 2.29 mm | 13.58 mm | 4.32 mm | 44.8% |

表中数据来自 R13 工作视场原生采集。两份审计在写出结果后均以 `SIGSEGV` 退出，登记为中间测量。双目闭环曾使用真值回退，其结果属于感知调试。独立的真值对照均自然退出且物理完成 2/2。

P4-B 的 14 个原生控制组完成自然退场，夹持和穿孔成功率随规格变化。两路均为无支撑桌面起手。

| 规格 | 水平单孔完成 | 一柱一孔完成 |
| --- | ---: | ---: |
| 标称 10 mm，1.00 m，EI=0.009 | 2/2 | 2/2 |
| 直径 9 mm | 0/2 | 0/2 |
| 直径 11 mm | 0/2 | 0/2 |
| EI=0.005 N·m² | 2/2 | 0/2 |
| EI=0.015 N·m² | 0/2 | 0/2 |
| 长度 0.90 m | 1/2 | 0/2 |
| 长度 1.15 m | 0/2 | 0/2 |

受控标定治具在 14/14 路取得线径和重力特征长度 \(L_g\) 的估计。首个有效 \(L_g\) 候选最长等待 2.1 s，3 s 观测内最终估计最大误差 0.551%，线径误差最大 0.022%。完整布线试验的被动观测缺乏满足门槛的估计。受控标定成绩单独登记。

### 多治具与原生安全

| 工况 | 物理完成 | 加入 8 mm 左锚点审计后的严格通过 | 主要边界 |
| --- | ---: | ---: | --- |
| R14 一柱一孔同种子 ±2 mm | 28/30 | 0/30 | 滑移最大 26.589 mm，平均 10.448 mm |
| R15 水平单孔默认夹持 | 2/2 | 2/2 | 滑移峰值 2.284 mm |
| P4-C 三柱两孔桌面 | 0/2 | 0/2 | 代表性回执停在 `terminal_regrasp`，五件治具均为 0/2 |

分层绕孔控制依次进行逐指卸载、掌面退离、净空撤离与出口重抓。R14 一柱一孔 28/30 物理完成的 Wilson 95% 区间为 78.68%–98.15%。480 Hz 时空扫掠的保守穿透上界为 0.149999980 mm。固定材料坐标支持区分左手内线缆滑移与接触力重心漂移，物理动作计数和严格资格分别登记。

## P5 图预测与分技能学习

### Cosserat-FGN 残差预测

图模型以线缆静止材料坐标建立链边，连接左右手的接触观测和治具的距离场。共享的三层异构消息传递骨干输出四个集成头，预测线形、切向、滑移、露线、接触模式、拓扑事件和失败分布。位置预测用匀速外推叠加零初始化的三维残差。训练用线形、三维曲率、段长、弯曲和重力能量及净空约束监督残差。扭转标签缺失时屏蔽对应损失。

模型接受当前单步命令和连续动作块。动作块第 \(h\) 步的预测只依赖已覆盖的命令前缀。真实留出帧上的 K8/H8 检查确认八条共享前四步命令的预测在 H4 前一致，此后线尖和失败概率随候选变化。双刚度留出检查点的前向 P50/P95 为 4.40/4.69 ms，计时从已上传输入开始。

同一留出集的预测误差按 H1/H5/H10 依次列出。B/C 是 R15 的数据和材料特征消融，D 的冷启动和热启动为 R16 的两次训练。

| 预测组 | 线尖 MAE，mm | 全线 MAE，mm |
| --- | ---: | ---: |
| A 匀速 | 0.065 / 0.730 / 2.115 | 0.037 / 0.448 / 1.339 |
| B 数据 3D GNN | 0.125 / 1.175 / 2.754 | 0.087 / 0.683 / 1.648 |
| C 去静止材料坐标 | 0.506 / 1.348 / 2.939 | 0.359 / 0.768 / 1.665 |
| D R15 完整模型 | 0.447 / 1.387 / 2.852 | 0.323 / 0.801 / 1.733 |
| D R16 残差，冷启动 | 0.628 / 1.152 / 2.555 | 0.557 / 0.984 / 1.856 |
| D R16 残差，热启动 | 0.065 / 0.730 / 2.115 | 0.037 / 0.448 / 1.339 |

| 完整模型 H10 | 指部残余力 AUROC / Brier | 锚点滑移 AUROC / Brier | 穿孔事件 F1 |
| --- | ---: | ---: | ---: |
| R15 | 0.992 / 0.0301 | 0.988 / 0.0153 | 0.346 |
| R16 冷启动 | 0.727 / 0.2338 | 0.991 / 0.0105 | 0.031 |
| R16 热启动 | 0.992 / 0.0301 | 0.988 / 0.0153 | 0.346 |

冷启动的 H5/H10 线尖误差下降，H1、全线误差和部分风险指标退化。热启动保留了原风险头性能，验证集在所有单命令预测步长上选择零位置增益。单命令集成位置方差同时归零。闭环 DDIM 使用具备非零位置不确定度、训练排除 EI=0.005 和 0.015 的冷启动权重。

### 局部技能与视觉 Student

高层专家调度 `thread_send`、`thread_bypass`、`thread_receive` 和 `thread_pull`。活跃治具的中心和孔轴定义局部原点及 +Y，重力确定竖直参考。控制接口保持 24D。腕部平移按局部坐标旋回世界系，关节及腕座内部坐标保持原有含义。原生评测只允许学习策略提交安全门控后的右腕径向修正，由专家保持其他控制分量。

| 组别 | 学习与执行方式 |
| --- | --- |
| BC | 用局部状态监督单窗动作 |
| BC+DAgger | 在 BC 的实际在线访问状态上重算专家标签，再与示教合并 |
| Recovery-Aware Action-Chunked DAgger | 学习 H8 动作块，在线滚动执行，遇到风险触发重新规划或专家恢复 |
| DDIM + Cosserat-FGN | 四步去噪并行采样 8 条 H8 局部动作，按预测形态、净空、失败风险和方差打分，首步再经原生几何守卫 |
| Stereo Student | 输入同拍双目 RGB、标定、本体状态、子目标和从图像得到的线缆特征。仿真接触只用于训练标签与独立的原生监督 |

随机微场景以独立种子采样一孔或一柱一孔的位置及 0°–25° 的孔轴倾角。训练板种子 17011、17012，留出板 17701、17702。按完整工况拆分训练与测试。材料留出使用 EI=0.005 和 0.015 N·m²。恢复组在送线阶段满足接触条件后注入有界腕部扰动，实际执行扰动的控制窗数随回执记录。


### R16 配对试验与失败边界

81 节点，双手已夹持的空中起始，六个工况各两路，物理 GPU 0、2。每格依次报告物理完成和严格通过。严格资格要求实际穿拉、连续保持、原生时空扫掠、左锚点滑移及自然退出全部通过。双目退出异常列在诊断计数。

| 条件 | BC | BC+DAgger | H8 Recovery DAgger | DDIM + FGN | 双目 Student |
| --- | ---: | ---: | ---: | ---: | ---: |
| 分布内水平孔 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 诊断 · — |
| 未见单孔 18.48° | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 诊断 · — |
| 未见一柱一孔 16.41° | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 诊断 · — |
| 未见 EI=0.005 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 诊断 · — |
| 未见 EI=0.015 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 诊断 · — |
| 2 mm 扰动 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 诊断 · — |

四组无相机策略合计 48 路自然退出，全部未完成。分布内和扰动组的物理与严格 Wilson 95% 区间均为 0–65.76%，随机板和刚度分组均为 0–48.99%。41 路因重抓恢复超时失败，7 路耗尽送线、绕孔或接收的窗口预算。名义专家在同空中起始和种子下也是 0/2，均停在重抓恢复。两块随机板的视觉诊断和四个无相机策略均没有进入模型实际决策。

| 策略 | 训练预测窗口／图像对 | GPU 拟合用时 | 实际修正／决策 | 风险重规划 | 决策 P50 / P95，ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| BC | 8,718 | 5.25 s | 459/1922 | 0 | 1.61–1.79 / 2.38–3.22 |
| BC+DAgger | 9,069 | 4.59 s | 501/1808 | 0 | 1.57–1.73 / 2.39–3.19 |
| H8 Recovery DAgger | 9,495 | 4.77 s | 471/1911 | 7 | 1.62–2.34 / 2.30–4.84 |
| DDIM + FGN | 8,718 | 4.28 s | 47/1871 | 55 | 9.50–13.97 / 10.63–16.11 |
| 双目 Student | 127 | 5.26 s | 143/483 | 0 | 8.18–8.73¹ / 10.50–11.21¹ |

¹ 双目三组有 105–252 次决策。未见 EI=0.015 的唯一一次模型决策为 708.31 ms，超时回退。相机采集和几何估计另计，P95 为 128.70–148.57 ms。六个双目进程均在正常应用关闭返回后退出 −11。原生封存显示真实图像驱动了部分修正，这些回合单列为 12 个诊断样本，无原生资格。训练用了 127 对同拍原生 RGB 和一个训练条件组，无独立双目验证组。原生阶段由专家监督。

单步 DAgger 加入 351 个在线预测起点，留出首动作 MAE 从 0.04117 降至 0.03745。H8 的 777 个在线起点来自两种实际在线策略，合计有 223 次非名义执行。H8 留出块 MAE 为 0.03755，风险头检出 0/232 个留出恢复标签。这里把风险头触发的当窗回退重规划与专家实际恢复单独计数。扰动组各策略存在 8 个实际注入窗。DDIM 的 1,871 个候选决策均读到了实测手线接触法向，实际应用 47 次修正，62 次在超时后回退。

本次全量 CPU/CUDA 回归 **391 passed**。当前 11 个入口文件和 20 个核心测试文件。水平桌面原生专家复跑 2/2 严格通过并自然退出。新增证据位于 `routing_p4_p5_r16`，与历史三抓法及 P1–P3 独立登记。[回执和 SHA-256](configs/runtime/readiness.json)

### P5 复现命令

示例依赖本地已封存的 `dataset_v1` 和段接触构建。每次训练、采集和评测使用新的 `runs/` 输出路径。

~~~bash
run=runs/routing-p5-learning
manifest=runs/routing-p5-data/dataset_v1/manifest.json
segment=build/bore-segment-contact-r19/routing_manifest.json
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)"

bash scripts/python.sh -B scripts/train_cosserat_fgn.py \
  --manifest "$manifest" --output "$run/repro-fgn" \
  --variant full --position-model cv_residual --action-chunk \
  --device cuda:0 --epochs 16 --patience 5
bash scripts/python.sh -B scripts/train_cosserat_fgn.py \
  --manifest "$manifest" --output "$run/repro-fgn-holdout" \
  --variant full --position-model cv_residual --action-chunk --exclude-train-ei 0.005 \
  --device cuda:0 --epochs 16 --patience 5

bash scripts/python.sh -B scripts/run_routing.py \
  --board horizontal_single_bore --start-mode airborne --nodes 81 --num-envs 2 \
  --gpu 2 --seed 17111 --micro-seed 17011 --micro-fixtures 1 --max-windows 1000 \
  --segment-contact-manifest "$segment" --collect-routing-data --output "$run/repro-micro-one"

bash scripts/python.sh -B scripts/train_routing_skills.py \
  --manifest "$manifest" --output "$run/repro-skilled" --variant offline --device cuda:0 \
  --holdout-board-seed 17701 --holdout-board-seed 17702 \
  --native-demo "$run/repro-micro-one/routing_receipt.json"
~~~

生成一柱一孔训练组时，将上述采集设置为 `--board one_peg_one_bore --seed 17112 --micro-seed 17012 --micro-fixtures 2`。在线重标从同一原生入口加载 BC 或 H8 检查点并保留 `--collect-routing-data`。重标完成后以 `--dagger-demo` 指定回执，以 `--warm-start` 或 `--dagger-source-checkpoint` 绑定实际访问状态的策略。采集双目样本使用 `--collect-stereo-skills`。训练 Student 使用 `--variant stereo --stereo-demo` 绑定已核验回执。单独的 `--stereo-unqualified-demo` 接收带原生时钟和 SHA 的关停异常数据，训练登记保留退出失败。

详见本地登记的 `evaluation_plan.json`。计划定义 `cases` 和 `policies`，前者逐项记录 split、board、start_mode、seed、EI、微场景及扰动，后者映射五个检查点。段接触 build manifest 和 FGN 权重由 `segment_contact_manifest`、`fgn_checkpoint` 绑定。发布登记保留计划和评估汇总的 SHA-256。

~~~bash
bash scripts/python.sh -B scripts/evaluate_routing.py \
  --plan runs/routing-p5-learning/evaluation_plan.json \
  --output runs/routing-p5-learning/repro-matrix --gpus 0 2
bash scripts/python.sh -B -m pytest -q tests
~~~


## R17 布线严格资格与双目闭环

R17 在整线离桌和绕钉时根据双手实测材料站位限制命令路径，保留 12 mm 的松弛预算。实际左锚点滑移仍由静止材料坐标审计。标称一柱一孔回归两路均自然退出并严格通过。净拉穿为 37.941 / 39.184 mm，均保持 0.500 s，左锚点滑移为 5.649 / 6.215 mm。既有物理门槛为净拉穿至少 26 mm、保持至少 0.50 s、480 Hz 保守扫掠穿透不超过 0.15 mm、全手卸载小于 0.015 N 和左锚点滑移不超过 8 mm。孔柱组合还要求真实钉载荷和最终绕柱合规。

| R17 一柱一孔，15 个双路种子 | 结果 |
| --- | --- |
| 自然退出并收齐回执 | 30/30 |
| 物理完成与严格通过 | 13/30（43.33%，Wilson 95% CI 27.38%–60.80%） |
| 通过组净拉穿最小 / 均值 | 37.766 / 37.997 mm |
| 通过组保持 | 0.500 s |
| 全组滑移合规、最终绕柱合规 | 17/30、28/30 |
| 全组峰值滑移、恢复前峰值 | 74.978 mm、6.435 mm |
| 保守扫掠合规、全组峰值 | 29/30、3.234518 mm |
| 未通过原因 | 重抓恢复超时 13、绕孔回缩 2、已穿孔但送线失败 2 |

抖动在桌面平面内从半径 2 mm 的圆盘采样，对线缆和两只手施加相同 XY 平移，治具保持固定。统计包含所有试次和恢复期间的滑移，超过门槛的回合保留在分母中。[正式回执与 SHA-256](configs/runtime/readiness.json)

双目以已测量的 50 mm 安装格位缩小标记搜索区域，从真实双目像素拟合连续的孔位姿。每路第 9 个控制窗融合前 10 个有效帧，遮挡后复用固定治具锁存。连续矛盾视为暂不可用，同一试次复核一致后恢复原锁存。通过弧长和视场筛掉失真的遮挡端点，短时外推仅在既有可信轨迹上生效。物理接触、扫掠与严格验收继续保有独立真值审计。

| R17 原生双目 R04 | 原始 → 融合孔位漏检率 | 融合孔心中位 | 线尖原始 → 融合中位 / P95 | 视觉控制窗占比 | 物理完成 / 自然退出 |
| --- | ---: | ---: | ---: | ---: | --- |
| 水平单孔 | 28.58% → 0% | 2.118 mm | 12.277 / 67.205 → 11.516 / 37.437 mm | 40.39% | 0/2，-11 |
| 一柱一孔 | 20.21% → 0% | 2.823 mm | 13.126 / 45.329 → 12.257 / 40.455 mm | 61.34% | 0/2，-11 |

两场未使用稠密中心线控制。水平单孔的可疑端点全部回退，一柱一孔使用了 263 个尖端控制窗。退出码 -11 出现在应用关闭返回后，这两份回执是诊断证据。水平接收时右食指推偏线缆，独立扫掠超限，同时视觉孔模型误判回缩。柱孔两路真实坐钉与过孔，绕孔时中指仍有 0.634 / 0.607 N 残余力，未能释放。

三柱两孔将桌面起抓区外移 155 mm。最新版 R17 回执两路均完成空中重抓并到达首柱，撤离净空 1.491 / 1.621 mm，双手可达域检查通过。DP 与枚举得到相同治具顺序。首柱两路均留在几何要求的下侧，实测受力窗 82 / 106，但未提交阶段通过。其他四件治具均无阶段通过，整体 0/2 并自然退出 0。

| slalom_three_guided 治具 | 最终几何状态 | 阶段正式通过 |
| --- | --- | ---: |
| peg_0 | 2/2 在要求的下侧 | 0/2 |
| bore_0 | 0/2 穿孔 | 0/2 |
| peg_1 | 0/2 在要求的一侧 | 0/2 |
| peg_2 | 0/2 在要求的一侧 | 0/2 |
| bore_1 | 0/2 穿孔 | 0/2 |

## R18 一柱一孔同种子正式复验

R18 沿用 R17 的 15 个种子、每种子两路，81 节点无支撑桌面起手。治具固定，线缆与双手使用半径 2 mm 的 XY 圆盘平移。30/30 收到经 SHA 核验的自然退出回执。物理完成和严格通过均为 **26/30（86.67%，Wilson 95% CI 70.32%–94.69%）**，R17 同口径为 13/30。

| R18 复验项目 | 原生读回 |
| --- | --- |
| 通过组净拉穿最小 / 均值 / 最大 | 37.617 / 37.896 / 38.435 mm |
| 通过组连续保持 | 0.500 s |
| 左锚点滑移 ≤8 mm | 29/30 |
| 独立 480 Hz 保守扫掠 ≤0.15 mm、全批峰值 | 30/30，0.1499999846 mm |
| 真实全手卸载、最终绕钉合规 | 27/30、30/30 |
| 四次失败 | 送线未收口 2、绕孔无净空腕部路径 1、重抓恢复超时 1 |

失败和恢复也计入滑移上界。全批峰值 74.963 mm，恢复前峰值 13.299 mm。R18 回执同时记录了 16 路孔缘重试和每份进程的独立退出码。[正式回执与 SHA-256](configs/runtime/readiness.json)

### R18 桌面采集、风险模型与局部技能入口

R18 按桌面起手采集一孔或一柱一孔。随机板使用微场景种子生成独立的孔位姿，tabletop_v2 的俯仰范围为 0°–25°，偏航范围为 -25°–25°。组别包含标称、留出板及留出刚度。采集计划与实际数据集独立登记，整块留出板的全部回合由板身份约束，同一工况无法靠改动扰动参数进入留出集。

Cosserat-FGN 的 risk_v2 路径对图模型输入施加可复现观测扰动，并加入 focal 风险监督和训练集困难行加权采样。同一数据划分支持纯数据模型和完整模型对照。风险温度与阈值通过验证数据选择，评测工况可以选择干净或受扰的输入，实际场景和验收读回不受输入扰动影响。

七维局部技能布局 fixture_wrist_rotvec_feed_v2 分别描述右腕的局部径向/相对轴向位移、旋转向量和双手共同轴向进给。解码输出维持 24D，指部命令及未委派分量由专家持有。可以只在送线或绕孔阶段接管，未通过安全投影或超时的候选回退专家。四组原生对照采用相同的桌面起手与工况种子，比较 BC、BC+DAgger、H8 Recovery DAgger 和 DDIM+FGN。双目 Student 使用独立的 RGB 训练与验证回执，感知数据、训练标签与原生资格分别核验。

~~~bash
cd /mnt/mydisk/xk/dh116
r18=runs/routing-p5-learning/agy-r18
segment=build/bore-segment-contact-r19/routing_manifest.json

# 采集一个 81 节点的桌面随机单孔组
bash scripts/python.sh -B scripts/collect_routing_demos.py collect \
  --output "$r18/repro-micro-18001-data" -- \
  --board horizontal_single_bore --micro-fixtures 1 --micro-seed 18001 \
  --micro-angle-profile tabletop_v2 --start-mode tabletop --num-envs 2 --nodes 81 \
  --seed 202618001 --jitter-mm 2 --wire-ei 0.006 --max-windows 1800 --gpu 2 \
  --outer-timeout-s 1800 --segment-contact-manifest "$segment"

# 对已采好的组封存独立 manifest。示例中的两个留出组都须真实存在
bash scripts/python.sh -B scripts/collect_routing_demos.py assemble \
  --input runs/routing-p3-eval/agy-r18-strict-30trial --input "$r18/tabletop_captures" --output "$r18/repro-dataset" \
  --holdout-board horizontal_single_bore@micro-1-18101 \
  --holdout-board one_peg_one_bore@micro-2-18102 --holdout-ei 0.005 --holdout-ei 0.015
bash scripts/python.sh -B scripts/collect_routing_demos.py verify "$r18/repro-dataset/manifest.json"

# 原生操作用物理卡号，离线 CUDA 进程内则用卡索引 0
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)"
bash scripts/python.sh -B scripts/train_cosserat_fgn.py \
  --manifest "$r18/repro-dataset/manifest.json" --output "$r18/repro-risk-v2" \
  --variant risk_comparison --risk-v2 --position-model cv_residual --action-chunk \
  --device cuda:0
bash scripts/python.sh -B scripts/train_routing_skills.py \
  --manifest "$r18/repro-dataset/manifest.json" --output "$r18/repro-skills-v2" \
  --variant offline --action-layout fixture_wrist_rotvec_feed_v2 \
  --holdout-board-seed 18101 --holdout-board-seed 18102 --device cuda:0
~~~

原生 DAgger 必须从当前 learner 在线运行产出重标数据，并以 --dagger-source-checkpoint 或 --warm-start 校验实际 roll-in 权重。双目 Student 用 --variant stereo，原生合格训练回执用 --stereo-demo，独立验证用 --stereo-val。对于退出异常且已封存完整同步证据的 RGB 数据，可按分区显式传入 --stereo-unqualified-demo 和 --stereo-unqualified-val，仅作为离线训练与验证输入。原生评测计划指定四种技能权重、FGN 权重及配对工况。--skill-takeover 可选 all、thread_send、thread_bypass。--skill-perturbation 与 --fgn-observation-noise 各有 clean、noisy。配对评测使用 scripts/evaluate_routing.py --plan PLAN --output NEW_OUTPUT --gpus 0 2，--runs-only 和 --summarize-only 可分开进行执行与汇总。

#### 桌面采集回执

数据集共 54 条实际轨迹、96,211 控制窗，24 条来自随机微场景。
12 个随机板组均自然退出。随机板中一孔和一柱一孔各出现一次严格成功，余下 22 条作为失败轨迹保留。
共 28 条严格成功、26 条失败，14 条包含原生恢复记录。正式训练仅使用 EI 0.006、0.009、0.012 N·m²。
两块未见板和 EI 0.005、0.015 N·m² 共 8 条，均按整组留出。

| 划分 | 轨迹 | 控制窗 | 严格成功 | 含恢复 |
| --- | ---: | ---: | ---: | ---: |
| test | 12 | 19,781 | 4 | 6 |
| train | 38 | 68,175 | 21 | 7 |
| val | 4 | 8,255 | 3 | 1 |

#### Cosserat-FGN 留出风险对照

| 观测、模型 | 送线卡滞 PR-AUC | F1 | Recall | AUROC | H10 线尖 / 全线 MAE |
| --- | ---: | ---: | ---: | ---: | --- |
| 干净、Data-only GNN | 0.0581 | 0.0000 | 0.0000 | 0.9261 | 3.510 / 2.451 mm |
| 干净、Cosserat-FGN | 0.2946 | 0.3902 | 0.2667 | 0.9730 | 4.180 / 2.326 mm |
| 带噪、Data-only GNN | 0.0573 | 0.0000 | 0.0000 | 0.9261 | 5.046 / 2.900 mm |
| 带噪、Cosserat-FGN | 0.2888 | 0.3902 | 0.2667 | 0.9714 | 4.997 / 2.579 mm |

送线风险的 30 个 H10 正窗来自 3 个独立测试事件。验证仅有一条独立送线卡滞轨迹，表中 F1 与 Recall 采用探索性阈值。
绕钉测试集没有卡滞正例，绕钉与送线均无该阶段的左锚点超限初发正例。两个新阶段风险头的校准证据仍不足，闭环沿用保护性风险启用条件。

#### Cosserat-FGN 原生刚度配对

| EI（N·m²） | 观测 | 严格通过 | 模型窗 | 残差执行 | 决策 P50 / P95（ms） |
| ---: | --- | ---: | ---: | ---: | --- |
| 0.005 | clean | 0/2 | 368 | 0 | 10.76 / 11.98 |
| 0.005 | noisy | 0/2 | 365 | 0 | 11.92 / 13.21 |
| 0.015 | clean | 0/2 | 866 | 0 | 8.21 / 10.04 |
| 0.015 | noisy | 2/2 | 692 | 0 | 9.83 / 14.48 |
| 0.009 | noisy | 2/2 | 922 | 0 | 7.99 / 14.03 |

五组均自然退出。四组留出刚度严格通过 2/8，最后的 EI 0.009 N·m² 是同材料诊断。完成回合均来自专家回退。
EI 0.015 N·m² 的配对在起抓阶段已产生轨迹差异，早于 MPC 评分。五组均未执行 MPC 残差。

#### 在线聚合与 DDIM 原生延迟探针

三轮 BC→DAgger 重新标记了 468 个策略动作窗，另一次 H8 自身策略接管采集 574 个动作窗。四轮共 1,844 个在线训练样本，八条失败轨迹均留存。
留出集上，BC 的干净/带噪首步归一化动作 MAE 为 0.03993/0.04093，三轮后的 DAgger 为 0.04103/0.04197。最终 H8 恢复头在原生阈值 0.65 下的决策窗召回为 0%。

| 同种子 DDIM+FGN 原生探针 | 初版 P95 | 共享扫掠 P95 | 逐成员批扫 P95 | 批扫严格通过 | 批扫实际动作窗 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 干净 | 28.81 ms | 20.31 ms | 17.18 ms | 1/2 | 74 |
| 带噪 | — | 20.38 ms | 17.46 ms | 1/2 | 60 |

四个预测成员分别保留保守证明与细化上限。256 个回放窗的默认 480 Hz 审计输出逐位一致。计时包含超时回退，16.7 ms 门槛尚未通过。合并 FP32 上传通过 CPU 位级测试。

<!-- routing-r18-matrix-status -->
最终四策略配对共 44 组原生工况，当前等待允许的 GPU 0/2 释放资源。正式矩阵和 CUDA 回归为待测。
<!-- /routing-r18-matrix-status -->

#### 去特权双目 Student

水平单孔的 398 个同步 RGB 控制窗用于训练，独立柱孔板的 1,823 个真实 RGB 窗用于验证。H8 归一化动作 MAE 为原始 0.21762、背景/光照/噪声增强 0.21736。
接触力仅作辅助监督。训练 RGB 缺少送线窗，独立验证的送线 H8 MAE 为 0.24494/0.24454。两次采集保留 Isaac 关闭退出 -11，数据通过时钟与哈希核对，仅用于离线验证。

[数据集、原生回执、模型指标与相机退出的 SHA-256 索引](configs/runtime/readiness.json)

### R18 工业实验室预览

--render-profile realistic 以原生 RGB 拍摄 42 mm 全画幅等效画面，使用 ACES、矩形柔光与环境补光，绘制哑光防静电台面、50 mm 格位导轨、孔套与同半径的 48 边线缆。OpenUSD 对照核验碰撞体路径、尺寸、位姿和物理材质关系等属性一致。默认 profile 沿用原入口。预览采用独立光学配置。

~~~bash
cd /mnt/mydisk/xk/dh116
out=runs/routing-p5-learning/agy-r18/realistic-native
bash scripts/python.sh -B scripts/run_routing.py \
  --board one_peg_one_bore --start-mode tabletop --nodes 81 --num-envs 2 \
  --max-windows 1 --gpu 0 --render-profile realistic --output "$out"
~~~

原生采集生成 1600 × 1000 RGB，取 lane 0 的首帧（SDK step 2，审计相对物理时间 0）。图像写入运行输出的 native/realistic_preview.png，交付副本为 runs/routing-p5-learning/agy-r18/realistic_preview.png，两份 SHA-256 均为 bc843de2446e46cb434a1075e5c0fcd651a713eb6ff60ff8fb8672b254f0582f。原生读取、帧时钟和相机参数均登记在 acquisition.render_preview。应用关闭调用返回后，该进程退出码为 -11。预览图片可查，原生严格资格未授予。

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
src/dh116/physics/routing_perception.py
src/dh116/physics/runtime.py
src/dh116/physics/solver.py
src/dh116/physics/stereo_match.py
src/dh116/physics/vision.py
src/dh116/physics/wire.py
src/dh116/rl/__init__.py
src/dh116/rl/cosserat_fgn.py
src/dh116/rl/device.py
src/dh116/rl/ppo.py
src/dh116/rl/qualification.py
src/dh116/rl/reward.py
src/dh116/rl/routing.py
src/dh116/rl/routing_bypass.py
src/dh116/rl/routing_data.py
src/dh116/rl/routing_mpc.py
src/dh116/rl/routing_skills.py
src/dh116/rl/routing_state.py
src/dh116/rl/student_data.py
src/dh116/rl/student_model.py
src/dh116/rl/teacher.py
src/dh116/rl/training.py
~~~

布线配方位于 `configs/tasks/routing.json`，由布线场景构建和原生入口共同读取。

## 数据和发布

assets/、resources/、deploy/、vendor/保留。旧实验和恢复证据位于/mnt/mydisk/xk/archive/dh116-root-cleanup-20261124，项目内不保留历史runs/数据；runs/用于新的显式运行输出。

生成目录、缓存、原始数据、模型与日志不提交。Ubuntu提交后，由Windows导入同一commit并推送，核对GitHub SHA。PR #2保持Draft，不自动合并。

## R19 多尺度接触世界模型与短治具

### 短治具与自主定位

新增 one_peg_one_bore_compact。标称柱长 90 mm、孔支架伸出 80 mm、孔厚 6 mm。compact_v3 可随机生成柱长 60–140 mm、柱半径 12–18 mm、支架伸出 45–130 mm、孔厚 4–12 mm、三维位置与孔轴俯仰和偏航。原有一柱一孔 R18 试验保留独立身份，严格通过 26/30，左锚点滑移合格 29/30，保守扫掠合格 30/30。

双目在两个图像视角匹配柱端点和孔入口／出口标记，柱和孔分别锁存。下表为独立的 16 窗、两路原生姿态探针。闭环的布线阶段需另行验证，失去足够视觉证据时按回执记录回退。显示和双目的 Kit 退出码均为 -11。

| 短治具配置 | 柱、孔有效帧 | 柱心／柱长／柱轴中位误差 | 孔心／孔厚／孔轴中位误差 |
|---|---:|---:|---:|
| 标称 | 各 32/32 | 2.97 mm / 0.87 mm / 0.63° | 1.08 mm / 0.25 mm / 0.28° |
| 留出随机板 19102 | 各 32/32 | 2.29 mm / 6.41 mm / 6.49° | 0.86 mm / 0.51 mm / 0.93° |

标称短板开启左锚点保压后，两路都通过连续 12 窗的真实坐钉门限，后续分别在恢复重抓和穿孔后的送线失败，严格通过仍为 0/2。左锚点滑移为 71.29 mm 和 7.10 mm。增加松弛余量的另一项对照无有效坐钉，已撤回这项改动。

留出短板 19102 的双目闭环诊断共有 2,606 个路窗。孔、柱分别有效 2,606 和 2,395 窗，双路于第 9 窗锁存。孔心／孔厚／孔轴中位误差为 0.82 mm / 0.51 mm / 0.91°，柱心／柱长／柱轴为 2.40 mm / 5.99 mm / 6.06°。其中 1,240 窗使用部分视觉输入，1,366 窗完全回退真值。线缆中心线始终沿用仿真输入，线尖测量有效率为 17.7%，中位误差为 10.29 mm。两路都停在坐钉，滑移分别为 18.35 和 23.18 mm，严格通过为 0/2。 lane 0 在坐钉阶段最后 236 窗均未恢复双指 0.15 N 保夹，拇指力中位数为 0 N，食指仍有 2.01 N。Kit 从相机流程返回后退出码为 −11，这批仅用于定位和失败分析。

在同一初态下复测坐钉退让。标称短板两路都进入送线，严格通过仍为 0/2。留出短板两路退满 20 mm，真实柱接触均为零，仍在坐钉失败。其 lane 0 双指承载由 2.57 s 延长至 2.78 s 后再次失载。已撤回退让控制，保留两份独立回执。

### Cosserat-FGN v2、反事实与决策时延

模型沿材料坐标加入多尺度邻边，把腕部与指垫动作输入接触图。四个独立动力学分支展开 10 步，基于去噪后的位置和恒速外推预测增量。训练混入 35% 干净观测，物理正则通过干净几何计算。候选打分采用孔轴、柱有效跨度、滑移与碰撞目标。GPU 批处理共享状态编码与已捕获的 CUDA 启动序列，原生守卫负责最终动作验收。

62 条分组轨迹共 109,573 窗。Train/Val/Test 为 44/4/14 条。验证集和测试集均有 route_peg 与 thread_send 卡滞正样本。R19 的八条新增轨迹实测执行 962 个有界扰动窗，绕柱 445 窗，送线 517 窗。标准板首组执行 478 窗，两路严格通过。短板前置试验为 0/2。标称短板切到经隔离核验的段接触后端后仍为 0/2，一路停在绕柱，一路拉穿 33.847 mm 后失去柱侧保持。后一条的左锚点滑移达 34.28 mm，扫掠超过 0.15 mm。

| 旧数据同一留出集上的预训练结果 | 干净 H1 / H10 线尖 MAE | 噪声 H1 全线不确定度 Spearman |
|---|---:|---:|
| R18 Full | 2.241 / 4.180 mm | -0.465 |
| R19 v2 数据基线 | 0.284 / 3.108 mm | 0.150 |
| R19 v2 完整模型 | 0.319 / 3.113 mm | 0.337 |

沿材料坐标传播接触动作后，在真实扰动窗重放上，两种输入动作预测的 H10 线尖中位差在绕柱和送线分别为 0.396 mm 和 0.419 mm。初始原生 EI=0.005 带噪对照为 0/2 且决策 P95 为 19.69 ms。CUDA replay 后的 EI=0.015 原生带噪对照为 1/2 严格通过，决策 P95 为 9.10 ms，模型执行窗为 0。后续模型和闭环补测以独立回执为准。使用合成状态的 GPU 热启动基准下，32 候选 MPC 和 6 候选 DDIM 决策 P95 分别为 3.13 ms 和 6.80 ms。

使用 R18 语料预训练权重和 R19 材料接触传播的 EI=0.015 带噪原生对照，模型实际执行 623/1,125 窗（55.4%），绕柱 208 窗、送线 415 窗。活跃决策 P50/P95 为 6.06/10.40 ms，两路严格通过 1 路，另一路在绕孔卸载阶段失败。成功一路拉穿 31.634 mm、保持 0.500 s、左滑移 6.81 mm，保守扫掠小于 0.15 mm。

同种子 EI=0.015 的纯专家对照也严格通过 1/2，失败发生在坐钉。该两路对照测得决策方式和失败阶段变化，严格通过数持平。

同种子 EI=0.005 带噪原生对照使用 R19 数据集训练后的权重，实际执行 480/1,026 窗（46.8%），活跃决策 P95 为 11.53 ms。两路严格通过 0 路，分别在坐钉和拉穿时桌面仍承重失败。 同种子的纯专家也为 0/2，分别在桌面到左手包络的交接和坐钉阶段失败。

R19 数据集重训权重在 EI=0.015 带噪条件下实际接管 319/956 窗（33.4%），活跃决策 P50/P95 为 6.38/11.04 ms。仍严格通过 1/2，成功路拉穿 34.776 mm、保持 0.500 s、左滑移 6.33 mm；失败路停在坐钉。完成同源码、种子、初态和求解器的最终配对后，EI=0.005 的纯专家和重训 MPC 均为 0/2。MPC 接管 540/1,019 窗，P95 为 11.71 ms，走得最远的一路拉穿 33.005 mm，但保守扫掠超限至 0.324 mm。EI=0.015 的最终纯专家和重训 MPC 均为 1/2。

### R19 数据集重训

重训权重使用逐步原生动作序列测试时，验证集绕柱和送线的 H10 预测线尖中位差分别为 0.504 和 0.504 mm，变化与扰动平移方向一致的比例为 95.8% 和 94.2%。独立留出集有 55 个实测绕柱扰动窗，H10 中位差为 0.498 mm，方向一致率为 92.7%。独立留出短板未推进到送线，因此该阶段验证集指标保留单独口径。备择专家动作只有模型预测；未来真值来自实际执行的动作。

两组模型各训练 25 轮，合计 819 秒。数据基线与完整模型的干净 H1/H10 线尖 MAE 分别为 0.293/2.996 mm、0.347/3.138 mm。噪声下分别为 1.274/3.563 mm、1.332/3.696 mm，完整模型的几何误差仍高于数据基线。

同一留出集的干净匀速外推在 H1/H5/H10 分别为 0.107/1.086/2.980 mm，是本轮三个预测方法中干净线尖误差最低的基线。

验证集选择的固定 0.75 残差比例将干净 H1 降至 0.276 mm，带噪 H1 升至 1.393 mm。该比例是离线对照，原生 MPC 使用未缩放权重。

完整模型的干净 H1 全线不确定度 Spearman 为 0.488，噪声下为 0.255。送线 H10 卡滞的干净 PR-AUC 为 0.626、召回 33.3%，带噪 PR-AUC 为 0.524、召回 43.3%。绕柱 H10 已有独立正样本，干净留出为 2 个阳性窗，PR-AUC 仅 0.0037，召回为 0。

额外的离线校准用验证集拟合 Ensemble 分歧与观测几何粗糙度、速度等可观测量。独立留出 H1 Spearman 干净为 0.649、带噪为 0.461。这项校准尚未进入原生风险判断，上述原生回执沿用模型原始 Ensemble 分歧。

### 分技能训练与回放

BC、BC+DAgger、H8 和 DDIM 可用同一局部目标与本体合同。H8 使用未来 1–8 窗事件、训练阶段难例权重和验证集 PR-F1 阈值。首组扩展数据上，H8 干净留出召回为 83.3%，F1 为 0.080，误报仍多。DDIM 离线数据的 oracle 误差、真实在线决策和 Student 的增强图像评估分别登记。Student 接收同步双目、本体和任务输入，接触力是监督标签。

完整 R19 数据集重训后的 H8 留出召回为干净 66.7%、带噪 57.4%，F1 分别为 0.106 和 0.092。DAgger 与 H8 复用了四轮 SHA 绑定的 R18 原生纠偏轨迹。下表是有技能窗时的第一步归一化动作 MAE，数值顺序为干净 / 加噪。DDIM 行使用真实标签选出的八候选 oracle 最优值。随机短板 19102 两条测试轨迹均停在坐钉，未获得可计算的送线动作误差。

| 策略 | 同分布 | 留出板型 | 留出刚度 |
|---|---:|---:|---:|
| BC | 0.034 / 0.035 | 0.038 / 0.039 | 0.086 / 0.088 |
| BC+DAgger | 0.037 / 0.039 | 0.041 / 0.041 | 0.125 / 0.126 |
| H8 Recovery DAgger | 0.043 / 0.044 | 0.049 / 0.049 | 0.159 / 0.159 |
| DDIM oracle | 0.078 / 0.079 | 0.075 / 0.074 | 0.092 / 0.094 |

原生双目 Student 的另一板形留出回执中，原图和增强图像的动作 MAE 分别为 0.11895 和 0.11897。两份相机训练／验证回执的 Kit 退出码都是 -11。

标称长板的 DDIM 首轮原生送线接管执行 518 窗，活跃决策 P95 为 16.97 ms。加入专家同目标对照和原生守卫短名单后，复验执行 198 窗，P95 降至 10.50 ms，两路仍因恢复重抓超时未通过。

标称长板四策略原生对照使用同一随机种子和初态偏移，四组均自然退出 0。四组的严格通过率均为 0/2，Wilson 95% 区间均为 0%–65.76%。其中 H8 有一路已到拉穿阶段，480 Hz 保守扫掠上界达到 0.186 mm。下表的接管窗为实际通过守卫并执行学习动作的窗数。

| 策略 | 进入绕孔 | 严格通过 | 接管窗 | 活跃决策 P95 |
|---|---:|---:|---:|---:|
| BC | 0/2 | 0/2 | 632 | 5.51 ms |
| BC+DAgger | 1/2 | 0/2 | 158 | 9.04 ms |
| H8 Recovery DAgger | 1/2 | 0/2 | 428 | 5.59 ms |
| DDIM + Cosserat-FGN v2 | 1/2 | 0/2 | 206 | 11.16 ms |

同种子带噪标称板上，BC 和 H8 各为 0/2，BC+DAgger 为 1/2，DDIM 为 2/2。DDIM 实际接管 270 窗，P95 为 11.34 ms。两路拉穿 39.027 和 38.329 mm，均保持 0.500 s，左滑移 4.84 和 5.82 mm，保守扫掠均低于 0.15 mm。该组的 Wilson 95% 区间为 34.24%–100%。留出随机短板的干净四组均在专家坐钉阶段终止，学习策略接管窗均为零。

另用干净图像与运行时图像域扰动进行 Student 原生配对诊断。实际接管分别为 521 和 549 窗，活跃决策 P95 分别为 14.61 和 14.17 ms。两组原生状态均报告 0/2，两次 Kit 关闭后都退出 −11。

八种配对条件各运行四种策略，每组两路。共 32 份自然退出 0 的原生回执，绑定同一份源码。表中的通过数依次为干净／带噪。DDIM P95 按启动模型推理的窗统计。无接管决策的组显示为“—”。

| 条件 | BC | BC+DAgger | H8 | DDIM | DDIM P95 干净／带噪 |
|---|---:|---:|---:|---:|---:|
| 同分布标称板 | 0/2 · 0/2 | 0/2 · 1/2 | 0/2 · 0/2 | 0/2 · 2/2 | 11.16 ms / 11.34 ms |
| 留出随机短板 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | — / — |
| 留出 EI=0.005 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 12.69 ms / — |
| 留出 EI=0.015 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 1/2 · 1/2 | 9.78 ms / 11.57 ms |

全矩阵回执和失败原因见 readiness 中的 paired_native_matrix。全量 CPU+CUDA 测试 432 项通过。

运行入口与审计文件如下。

    bash scripts/python.sh -B scripts/run_routing.py --board one_peg_one_bore_compact --start-mode tabletop --num-envs 2 --nodes 81 --perception-mode stereo_closed_loop --output runs/r19-compact-stereo
    bash scripts/python.sh -B scripts/run_routing.py --board one_peg_one_bore_compact --start-mode tabletop --num-envs 2 --nodes 81 --render-profile realistic --max-windows 2 --output runs/r19-compact-preview
    bash scripts/python.sh -B -m pytest -q tests

实验预览位于 runs/routing-p5-learning/agy-r19/realistic_preview_compact.png。逐项实测和 SHA-256 见 [readiness.json](configs/runtime/readiness.json) 的 routing_p4_p5_r19。

## R20 短治具交接、恢复信号与软线裕度

R20 按实际柱端和板面计算短柱坐钉深度，在下降和搬运时调节拇指载荷，并按原 12 mm 材料跨度预算约束双臂。H8/DDIM 的模型风险需要连续三个控制窗才确认，连续两个低风险窗解除。单窗原生安全拒绝仍然生效。软线 EI=0.005 的 MPC 孔缘预测增加 0.40 mm 径向裕度，原生验收仍使用 0.15 mm 保守扫掠上界、8 mm 左滑移、至少 26 mm 拉穿与 0.50 s 保持，以及 0.015 N 全手卸载门槛。

| 原生对照 | 进程退出码 | 进入送线 | 严格通过 | 学习动作执行窗 | 活跃决策 P95（ms） |
|---|---:|---:|---:|---:|---:|
| 原长板专家，标称 | 0 | 2/2 | 2/2 | 0 | — |
| 短板专家，标称 | 0 | 2/2 | 0/2 | 0 | — |
| 留出短板 19102，双目 | -11 | 1/2 | 0/2 | 0 | — |
| DDIM，长板干净 | 0 | 2/2 | 0/2 | 114 | 16.87 |
| DDIM，长板带噪 | 0 | 2/2 | 1/2 | 243 | 10.00 |
| H8，长板干净 | 0 | 2/2 | 0/2 | 230 | 3.40 |
| Cosserat-FGN MPC，EI=0.005 带噪 | 0 | 1/2 | 0/2 | 527 | 11.81 |
| Cosserat-FGN MPC，EI=0.015 带噪 | 0 | 2/2 | 1/2 | 433 | 6.40 |
| DAgger，长板采集 | 0 | 2/2 | 1/2 | 155 | 5.41 |
| 短板反事实采集 | 0 | 2/2 | 0/2 | 0 | — |
| 短板深度反馈试验，标称 | 0 | 2/2 | 0/2 | 0 | — |
| 软线出口接近试验，EI=0.005 带噪 | 0 | 0/2 | 0/2 | 203 | 9.02 |

原长板两路拉穿 38.13 / 37.80 mm，最大滑移 5.25 / 6.15 mm。R18 同 15 组配对种子的 26/30 严格验收保留原始回执，R20 复验覆盖标称两路。

标称短板两路先后完成送线、绕孔卸载、右手接收和拉穿动作。拉穿 32.52 / 33.42 mm，左滑移 24.43 / 24.09 mm，保守扫掠 0.189 / 0.189 mm。两路在拉穿时失去已完成的柱侧保持。lane 0 在交接前的柱平面交点 X 达到约 516 mm，实际柱端 X 为 510 mm，随后线缆掉到柱面以下。

留出板 19102 双目诊断中，柱心／柱长的中位误差为 1.91 / 6.84 mm，孔心／孔厚为 0.80 / 0.51 mm，视觉参与率为 52.0%。一路完成坐钉、进入送线后重抓超时，另一路止于坐钉。Kit 退出 −11，结果归入诊断。表中的进入送线指专家状态推进，学习接管单独按实际执行窗统计。

DDIM 干净组记录 5 个单窗风险信号与 0 个确认风险窗，两路都因专家检测线尖未满足交接而重抓超时。R19 的 11 个计数对应单窗风险信号，原生状态实际重抓一次。DDIM、Cosserat-FGN MPC 配对使用同一批 R19 权重，R20 轻量训练有独立离线回执。

H8 分组验证用低误报阈值 0.999999。独立测试干净／带噪的 F1 为 0.000 / 0.000，召回为 0.0% / 0.0%，误报率为 0.0% / 0.0%。阈值符合误报约束，恢复识别仍未达到目标。

短板专家标签与长板在线纠偏批次用于一轮温启动。离线留出集第一步归一化动作 MAE 如下。

| 策略 | 训练轨迹 | 干净 | 带噪 |
|---|---:|---:|---:|
| BC | 46 | 0.0392 | 0.0403 |
| BC+DAgger | 56 | 0.0533 | 0.0543 |
| H8 | 56 | 0.0543 | 0.0552 |
| DDIM 八候选 oracle | 46 | 0.0701 | 0.0705 |

DDIM 离线取八候选中的真值最小误差；新权重的原生比较与 R20 双目 Student 重训仍待完成。

短板深度反馈试验两路滑移 6.68 / 6.95 mm、保守扫掠均低于 0.15 mm，但两路都在穿孔后未完成送线交接。软线出口接近试验两路均在接夹前终止。两项试验改动均已撤回，独立回执保留。

短板反事实采集执行 90 个绕柱扰动窗和 387 个送线扰动窗。新增轨迹的 H10 绕柱卡滞阳性为 0，送线为 20。送线带噪 PR-AUC 为 0.543，召回为 50.0%。加入新增整组轨迹重新校准后，独立留出集仍只有 2 个绕柱卡滞阳性窗，F1 为 0.000。该校准未纳入原生部署。

完整 CPU+CUDA 回归 437 passed。验收表及报告 SHA-256 见 [readiness.json](configs/runtime/readiness.json) 的 `routing_p4_p5_r20`。本地证据索引位于 `runs/routing-p5-learning/agy-r20/result.json`。R19 现实化紧致板预览继续使用原图和哈希。

## R21 Physics-Guided Diffusion

采用同一个屏蔽接触力通道的 6D 腕增量＋进给 DDIM 权重，比较纯 DDIM、仅物理后重排、去噪物理引导＋后重排。每窗 6 个候选、4 步 DDIM。引导版对末两步预测的干净动作计算梯度，采用 H4 前缀估计孔轴对齐、轴向进给、治具 SDF、锚点滑移、卡滞概率和 Ensemble 分歧，裁剪梯度后更新去噪轨迹，再用完整 H8 预测重排。Cosserat-FGN 场景编码在每窗复用，CUDA Graph 重放覆盖梯度与排序，候选通过一次设备到主机拷贝交给原生 FP64 守卫。纯 DDIM 使用运动学预测进入同一个守卫。学习输入使用仿真几何观测、本体状态与标称材料，旧触觉通道置零。阶段调度和最终物理判据仍由原生专家及守卫执行。

配对矩阵每格两路、每条件一个固定种子。学习策略接管送线阶段，桌面起抓、绕柱、绕孔和出口接夹沿用同一套专家状态机。BC 与 DAgger 使用已有基线权重及其观测接口。已验证 **14/30** 个格。表格按“严格通过数/路数 · 活跃决策 P95（ms）”记录。某格没有模型决策时 P95 显示为“—”。此样本量用于观察行为和耗时。

| 原生场景 | BC | DAgger | 纯 DDIM | DDIM 后重排 | Physics-Guided Diffusion |
|---|---:|---:|---:|---:|---:|
| 原长板，干净 | 0/2 · 3.47 | 0/2 · 5.34 | 0/2 · 5.88 | 0/2 · 10.40 | 0/2 · 9.81 |
| 原长板，带噪 | 0/2 · 6.81 | 0/2 · 6.16 | 0/2 · 4.78 | 0/2 · 9.17 | 0/2 · 8.91 |
| 标称短板，干净 | 待测 | 待测 | 待测 | 待测 | 0/2 · 6.67 |
| 留出短板 19102，干净 | 待测 | 待测 | 待测 | 待测 | 0/2 · — |
| 留出 EI=0.005，带噪 | 待测 | 待测 | 待测 | 待测 | 0/2 · 8.23 |
| 留出 EI=0.015，带噪 | 待测 | 待测 | 待测 | 待测 | 1/2 · 9.42 |

原长板标称严格通过 2/2。拉穿 37.73 / 37.71 mm，左锚点滑移 5.47 / 6.13 mm，R18 的 26/30 严格回执单独保留。

标称短板严格通过 0/2。拉穿 31.94 / 32.25 mm，左锚点滑移 14.34 / 17.17 mm，保守扫掠上界 0.149998 / 0.149998 mm。左手使用实测网格保持板前净空，送线及拉穿使用柱根偏置。控制窗回放显示 lane 0 在右手卸载前越过柱端，柱侧保持仍未达标。

软线 EI=0.005 的预测孔缘缓冲提高至 0.65 mm，原生 0.15 mm 验收线照常执行。带噪 MPC 严格通过 0/2，实际接管 504/1034 窗，活跃 P95 6.30 ms，峰值扫掠 0.149995 mm。

干净长板的三种 DDIM 按纯扩散、后重排、物理引导排序，进入绕孔的路数为 0 / 0 / 2，严格通过数为 0 / 0 / 0。

两档留出刚度的带噪物理引导组，EI=0.005 / 0.015 的严格通过数为 0/2 / 1/2。两组分别应用 128 / 133 个策略控制窗。

留出短板到达送线接管的路数为 0/2，两路均停在绕柱。

合成 81 节点 GPU 基准的纯 DDIM、后重排及物理引导 P95 1.87 / 4.04 / 3.78 ms。该基准与表中的原生安全门控耗时独立。

固定已训练模型和原留出场景，12 个窗口各取 6 个候选。一次梯度更新让 100.0% 的候选物理代价降低，代价中位下降 0.113。

H8 将两个含送线风险的完整种子组纳入验证后从头训练，原测试组保留。按验证集确认窗 F1 选出的阈值为 0.5739。原留出集干净/带噪召回 27.8% / 33.3%，F1 0.104 / 0.124，误报率 3.29% / 3.28%。运行时沿用三窗确认与两窗解除。

全量 CPU+CUDA 回归 441 passed。逐格物理完成率、实际接管、决策 P50/P95、拉穿、滑移和穿透见本机回执 `runs/routing-p5-learning/agy-r21/result.json`，源码、求解器及回执哈希登记在 [readiness.json](configs/runtime/readiness.json) 的 `routing_p4_p5_r21`。

持有登记权重、分段接触清单与配对计划时，可用相同种子运行五种策略并保存原生回执。

```bash
bash scripts/python.sh -B scripts/evaluate_routing.py \
  --plan runs/routing-p5-learning/agy-r21/paired-plan.json \
  --output runs/routing-p5-learning/agy-r21-replay --gpus 0 2
```
