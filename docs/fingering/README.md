# 钢琴指法与手型展示研究

2026-12-15 · 正式页面已接入求解器、本地 Python MuJoCo 物理后端与 Three.js 正交俯视手部叠层 · 架构决策见 [ADR-0006](../adr/0006-mujoco-backend-and-blender-hand-assets.md)

[触键与踏板约定](../adr/0004-key-contact-and-pedal-sustain.md) · [MuJoCo 与 Blender 资产决策](../adr/0006-mujoco-backend-and-blender-hand-assets.md) · [SPEC 第 7.5 节](../../SPEC.md#75-双手骨骼与琴键物理模拟验收) · [领域术语](../../GLOSSARY.md)

## 正式页面与三维手部模拟

右手弹 C4、E4、G4，125 毫秒后接 A4。乐句模型、轻量网络、经典和 Lumikey 四种模式都选 **1-2-4 -> 5**，小指可以提前准备。把 A4 交给 4 指保持 500 毫秒，在中途加入同一和弦，四种模式都会改用 **1-2-3**，4 指不必抬起。

底部 88 键共享键盘保留左手靛蓝（`#5145bf`）与右手青绿（`#007765`）双色提示。前端在离线或无后端时默认运行为轻量纯目标视图，仅保留目标琴键高亮、指号圆标与下一步预告；连接本地 Python MuJoCo 服务后，顶部按键与琴键反馈之间叠加 Three.js 单一正交俯视双色半透明手模，先离屏合成再按约 46% 统一透明度叠加到键盘上方，不提供自然肤色切换模式。手模统一基于 Blender 单源标准 `M` 手型资产模拟；当求解器选用 `S` 或 `L` 档 `Hand Span Profile` 时，工具栏明确提示「手模按标准 M 手型模拟」。

![《武昌》第一小节的双手黑键八度，手掌下面仍能看清琴键和键缝](production-preview.png)

### 本地 MuJoCo 后端启动与降级行为

- **纯目标降级模式**：不启动 Python 后端时，`useHandSimulationProvider` 与 `UnifiedPiano88` 默认使用 `NullHandSimulationProvider`，界面零报错退回目标琴键、指号标签与下一步预告，不加载或运行任何浏览器端重物理引擎。
- **本地 MuJoCo 物理后端**：通过 Vite 开发/预览服务器同源 HTTPS `/api/physics`（含 WebSocket `/api/physics/ws`）连接本地 FastAPI + MuJoCo 服务（默认端口 `8766`，与 `server/fingering_service.py` 默认端口 `8765` 可并行运行），无需 CORS 或明文混合内容配置：

```bash
python3.12 -m venv .venv-physics
.venv-physics/bin/pip install -r services/hand_physics/requirements.txt
.venv-physics/bin/uvicorn services.hand_physics.app.server:app --host 127.0.0.1 --port 8766
```

- **离线 Blender 高清视频导出 CLI**：可将任意后端输出的 `HandSimResponse` 轨迹 JSON 读取到只读源资产 [m-hand.blend](../../assets/hands/m-hand.blend) 中，以 Cycles 或 Eevee 渲染带双色透明材质与 88 键下键动画的 `.mp4` 视频（详参 [assets/hands/README.md](../../assets/hands/README.md)）：

```bash
.venv-physics/bin/python -m services.hand_physics.cli.export_video \
  --trajectory trajectory.json \
  --output hand_sim.mp4 \
  --camera top-down \
  --fps 30
```

### 求解、触键协议与物理仿真分层

- [指法搜索](../../src/solver/solveFingering.ts)与 [Key Contact 提取](../../src/handSim/protocol.ts)严格解耦：求解器保留三音及四音和弦的顺序指组、前瞻保持音检验与松键记录，物理层仅通过版本化只读 `Key Contact`（`hand`, `finger`, `midi`, `startSec`, `endSec`, `silentSubstitution`, `arpeggioOrder`, `ambiguousArpeggio`, `phraseId`）接收目标，绝不反写谱面指法、音频或时值。
- [触键索引](../../src/components/handPostureModel.ts)合并连音并读取求解器选定的松键时刻。只有松键时已生效的踏板能产生余音，同键重击会截断余音。改动左手后，右手 9 条松键记录在乐句重算和单音锁定中均稳定保留；第 36 小节的 F4 已在 tick 3408 松开，tick 3411 没有余音。
- [MuJoCo 资产与控制器](../../services/hand_physics/app/controller.py)采用每手 28 自由度的标准 `M` 手型 MJCF 模型（前臂旋前旋后、腕部三自由度、CMC4/CMC5 掌弓、拇指 CMC1 鞍状关节与其余四指 MCP/PIP/DIP 限位及胶囊碰撞体），与 Three.js 读取的 `public/assets/hands/hand-left.glb`、`hand-right.glb` 及 `hand-manifest.json` 源于同一 Blender `.blend`，静息与关节前向运动学对齐误差在 0.5 mm 以内。
- [运动规划与关节力矩控制](../../services/hand_physics/app/planner.py)利用 OSQP 逆运动学与重力补偿 PD 力矩驱动手腕与指关节，兼顾悬空指黑键前缘避让、穿指/跨指高度、大跳加速度前瞻制动、同音重奏提前抬指回弹（低于 60% 阈值后二次下键）以及无声换指连续维持键深。
- [独立接触与碰撞校验器](../../services/hand_physics/app/validator.py)直接读取 MuJoCo `MjData`（`qpos`、`site_xpos`、`data.contact`、`mj_contactForce`）判定白键（10 mm 行程，6.0 mm 触发阈值）与黑键（8 mm 行程，4.8 mm 触发阈值）真实下键，诚实报告 `timing-deviation`、`light-touch-only`、`missing-contact`、`extra-key`、`unordered-arpeggio` 与 `collision-overlap`（大于 5.0 mm）；除起音瞬间 `timing-deviation` 外，失败帧隐藏对应手型（`hidden=true`）并由前端退回目标键与指号提示，从不伪造键深或指尖坐标。
- [分窗流式调度与局部失效缓存](../../services/hand_physics/app/scheduler.py)按 1.0 秒划分谱面时间窗（冷启动附加 0.30 秒键值上方预演），优先计算光标或播放头所在时间窗并按距中心距离向外后台补全；按 `contactsHash` 做 LRU 缓存，编辑 `Finger Anchor` 时结合 `previousContactsHash` 与 `invalidatedPhraseIds` 复用未受影响乐句窗口，并在左右手横距充分分离时保留未修改手轨迹。前端 [StreamingHandSimClient](../../src/handSim/streamingClient.ts) 按 ready 窗口进行精确 `scoreSec` 插值采样，确保 `0.25x` 到 `1.5x` 变速、暂停续播、拖动、跨窗 A-B 循环与等待模式结果完全确定，并在快速操作时通过 `AbortController` 与 `focusEpoch` 丢弃过时响应。

### 正式版回归数据

所有验收门禁以 [SPEC 第 7.5 节](../../SPEC.md#75-双手骨骼与琴键物理模拟验收) 为准，固化为无头 Python `pytest` 套件并通过 GitHub Actions `physics-verify` 与前端 Node `verify` 双轨 CI 并行执行：

```bash
.venv-physics/bin/pytest services/hand_physics/tests -v
```

#### 《武昌》连续物理基准评测（`M` 档标准手型，同步 `8ad3f10` 后 5 模式全量对比）

运行 `.venv-physics/bin/python services/hand_physics/benchmarks/wuchang_benchmark.py --mode <mode>`（通过 [export_wuchang_contacts.mjs](../../services/hand_physics/benchmarks/export_wuchang_contacts.mjs) 加载同步自 `8ad3f10` 的求解器与前端神经先验导出 [测试曲《武昌》](../../test-corpus/05-realworld-wuchang.musicxml) 5 种模式 `Key Contact`，其中 `local-service` 连接临时只读启动的 `8ad3f10` V2.9 CUDA 本地服务导出，与 `classic` 相比 `1,224` 音符中有 `399` 处指法不同；固定后端端口隔离为模型服务 `8765`、MuJoCo 物理服务 `8766`）。在 2.0 ms 物理步长下对全曲 237 秒逐帧闭环仿真并由 `validator.py` 独立核验（旧浏览器静态基线曾为 84.67%）：

| 指法模式 | 通过步数 / 总步数 | 通过率 | 有序触键命中 | 重奏回弹 | 缺少/轻触（含轻触） | 误压额外键 | 碰撞大于 5 mm | 需隐藏手型 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic` | 100,304 / 118,377 | 84.73% | 1,191 / 1,191 (100.00%) | 242 / 242 | 3,253 (820) | 804 | 9 | 8,308 |
| `sequence` | 100,592 / 118,377 | 84.98% | 1,191 / 1,191 (100.00%) | 242 / 242 | 3,687 (1,266) | 663 | 0 | 8,037 |
| `temporal` | 100,372 / 118,377 | 84.79% | 1,189 / 1,191 (99.83%) | 238 / 242 | 3,323 (751) | 577 | 26 | 8,294 |
| `model-assist` | 100,518 / 118,377 | 84.91% | 1,191 / 1,191 (100.00%) | 242 / 242 | 3,148 (793) | 581 | 9 | 8,108 |
| `local-service` | 100,625 / 118,377 | 85.00% | 1,189 / 1,191 (99.83%) | 241 / 242 | 3,103 (831) | 753 | 9 | 8,020 |

在复测过程中定位并修复了两类面向任意指法的通用规划/IK 问题（`controller.py` 新增手腕先验不可达时的无先验 FK 回退与偏移和弦悬停滚转/偏航对齐，`planner.py` 收紧大跨度黑键 `1-5` 八度下键前的指尖横向对正门限）：`local-service` 通过率由修复前的 81.89%（有序命中 1,145 / 1,191，轻触 4,015 步，误压 2,085 步）提升至 85.00%（有序命中 1,189 / 1,191），`sequence`、`temporal` 与 `model-assist` 亦同步提升；5 组模式中所有无序超八度琶音（固定 4,952 步 `unordered-arpeggio`）按规范诚实隐藏手型而绝不伪造顺序。上述数字仅反映当前 `M` 档物理模拟结果，不用于评价演奏者手型或打分。

## 文献与参考边界

| 证据与实现 | 对本项目的启发 | 适用边界 |
| --- | --- | --- |
| Parncutt 等的[旋律指法人体工学模型](https://static.uni-graz.at/fileadmin/_Persoenliche_Webseite/parncutt_richard/Pdfs/PaSlClRaDe97_FingeringModel.pdf)区分放松、舒适和实际可用的指对跨度 | 将持续撑开、挤压与超过最大跨度分开计分 | 原论文处理短旋律，表中单位为半音。这里还有黑白键纵深、同时和弦与保持音，不能直接移植阈值 |
| Nakamura、Saito、Yoshii 的[统计指法研究](https://arxiv.org/abs/1904.10237)与[作者的 HMM、和弦模型和评测实现](https://statpianofingering.github.io/demo.html)讨论上下文和多位标注者 | 允许多种合理接法，以短句为单位比较。保留经典和模型辅助两组基线 | 和某一版教材一致只能说明吻合度，不能确定个人手感 |
| Srivatsan 和 Berg-Kirkpatrick 的[指法连贯性研究](https://arxiv.org/pdf/2209.05622)把近期选择纳入预测，并评估连续片段 | 统计可避免的同指异键、重复乐句指法一致性。若有多份标注，补报同一标注者连续四音命中率 | 本文的 48 例是独立构造的压力测试，未复现论文训练或准确率 |
| Engel 等的[钢琴预备动作实验](https://pubmed.ncbi.nlm.nih.gov/9063705/)观察到穿指前的手腕和手指动作随片段变化 | 允许空闲手指提前找键，保持指钉在琴键上，预备窗随可用时间变化 | 研究中的提前量随任务变化，不能选其中一个最大值作为全曲常数 |
| [PianoPlayer](https://github.com/marcomusy/pianoplayer)根据手型、音长、移动速度和前方音符组合搜索。[Lumikey](https://github.com/lumikey/piano-fingering-model)的输入包含各指历史与后续音符 | 优先保留可用指组，让当前搜索与既有模型共同排序。做分组对照后再决定是否改权重 | Lumikey 已在本仓库使用。模型无法挽回搜索前删除的候选，本次沿用原权重 |
| [FürElise 项目](https://for-elise.github.io/)用实测按键事件校正手部轨迹。[vrm-piano](https://github.com/kaazu/vrm-piano)将指法、手腕、手指逆运动学与键盘联动 | 先确定接触的键和时段，再在剩余自由度内调整关节与掌面 | 该研究未接入本仓库实测硬件动作回放，仅作逆运动学规划参考 |
| [RoboPianist 论文](https://proceedings.mlr.press/v229/zakka23a.html)与[琴键模型源码](https://github.com/google-research/robopianist/blob/main/robopianist/models/piano/piano_mjcf.py)在同一物理环境中模拟双手和键盘，分别定义黑白键的转轴、阻尼、刚度和行程 | 用指腹受力产生键程，记录实际按下的键和回弹时刻，核对是否误触 | 该项目使用机器人手。真人关节范围、施力和手型参数需要另行校准 |

## 历史求解与松键回归记录

以下求解器候选扩展对照与松键记录回归来自设计阶段 `8153d8e` 与修复对比（通过 `tests/fingeringContacts.test.ts` 持续回归）：

- **快速接音与保持内指对照**。M 档在 48 个快速接音片段中修复后可避免 48/48 同指异键，保持 D4/A4 内指的 2 组示例均保留持音不被提前松开，[测试曲《武昌》](../../test-corpus/05-realworld-wuchang.musicxml)811 个起音切片按 `Key Contact` 提取并通过 [曲谱回归测试](../../tests/fingeringContacts.test.ts)。
- **松键记录两个回归例**：
  1. [局部重算](../../src/solver/localResolve.ts#L266-L332)把第一个左手 E♭3 从 5 指改为 4 指时，右手 9 条含踏板松键记录在 `phrase` 与 `pinOnly` 下均完整保留，不再丢失。
  2. 第 36 小节右手 F4（`P1-m35-n533`）在 tick 3408 因不可达而松开时，由于 tick 3411 未踩踏板且下一段踏板从 3432 开始，[手型投影](../../src/components/handPostureModel.ts)严格不延续虚幻余音。

复测前端与求解器全量预算：

```sh
npx vitest run --maxWorkers=1
```

## 验收与证据边界

1. **求解与触键回归**：`tests/fingeringContacts.test.ts` 与 `tests/solver.test.ts` 验证全部硬约束、`Finger Anchor`、`Tie Continuation`、松键记录、无声换指及琶音隔离不回退。
2. **无头 MuJoCo 验收套件**：`services/hand_physics/tests/test_spec_7_5.py`、`test_assets_and_mjcf.py`、`test_biomechanics_and_validator.py`、`test_articulations.py`、`test_streaming_cache.py`、`test_e2e_api.py` 与 `test_video_export.py` 分别核验单源 M 手型几何、键面受力刚度、全奏法时序、分窗缓存与前后端代理及离线渲染。
3. **成本与真实体验边界**：本机性能预算沿用 [现有测试预算](../../tests/perfBudget.ts)；模拟得分反映当前 MuJoCo 规划器在 `M` 档物理模型下的接触表现，不用于评判真实演奏者的生理手型或演奏水平。
