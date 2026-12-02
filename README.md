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
