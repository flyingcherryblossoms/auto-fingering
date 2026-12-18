# MusicXML 钢琴自动指法

> 在浏览器中读入 MusicXML 或 MXL，推导双手指法，逐步练习，再把确认过的指法导出到乐谱。也可以直接从 12 个大调的音阶和琶音开始。

**中文** · [English](README.en.md)

[![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)](https://vite.dev/)
[![Vitest](https://img.shields.io/badge/tested%20with-Vitest-6E9F18?logo=vitest&logoColor=white)](https://vitest.dev/)
[![CI](https://github.com/sunstrikes/auto-fingering/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/sunstrikes/auto-fingering/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

![双手练习 C 大调音阶，下一步预告右手穿指](docs/screenshots/practice.png)

*练习页用紫色标出左手、青绿色标出右手。当前弹 E 时，下一步已提示右手用拇指穿到 F。查看 [iPad 竖屏](docs/screenshots/practice-ipad.png) 或 [指法模型、训练与评测](docs/practice-and-fingering.md)。*

## 功能特性

- **指法推导与乐谱修复**。默认使用本机「高精度服务」集成模型（通过本地 Python 指法服务计算，不可用时自动回退）；也可切换到约 164 KiB 的乐句模型直接在浏览器里运行。模型结合前后音符和已知指号估计每个音的指法，再按手型、持音和移动时间选择路径。手动锁定一个音时，附近的指法也会参考这个选择。
- **基本功与逐步练习**。12 个大调 × 音阶或大三和弦琶音 × 一个或两个八度，共 48 份双手谱。可分手练、试听当前步、循环当前小节，练完后查看一次弹对的步数并重练易错小节。
- **双手 88 键与风险可视化**：五线谱内联指法气泡、`Hand Position` 色带、`Transition Cue`（穿指/跨指/移把/大跨度）与画布左侧逐小节风险边栏；支持多行分页与横向卷轴切换、缩放及 `<` `>` 警告跳转；底部 88 键共用键盘以靛蓝/青绿区分左右手，接入本地 Python MuJoCo 后端与 Three.js 正交半透明双色叠层连续模拟标准 `M` 手型 `Hand Posture`（后端离线时自动降级为目标键位、指号与下一步预告；选用 `S`/`L` 档时提示「手模按标准 M 手型模拟」）。
- **智能组块拆合与检索锚点**：在独立 Web Worker（`chunking.worker`）中进行符号组块切分、重复族（`Passage Cluster`）识别与运动叠加分析；支持在小节线手动拆合（Split/Merge）及编辑 `Performance Cue` 检索锚点。
- **交互式微调**：停止状态下点击任意音符即可设锚点，在 Web Worker 中局部重算受影响乐句；支持 `phrase` / `pinOnly` 两种锚点语义、撤销/重做，以及 `Before → After` 变更对照。
- **自由练琴（Free Studio）**：
  - `0.25x–1.5x` 连续变速与等比 BPM 缩放，独立节拍器与 1 小节 `Count-In` 预备拍；
  - Web MIDI 电钢琴热插拔、端口选择、MIDI 本地发声开关与多种钢琴音色，以及无琴时的虚拟 88 键 / QWERTY 输入；
  - `Waiting Mode` 逐拍等待：累计命中（和弦先后落下）、同一音高防穿透、错音红色警示、倚音等待或跳过，以及严格模式开关；
  - `Practice Mode`：双手 / 只练右手（左手自动伴奏）/ 只练左手（右手自动伴奏）；
  - 整小节 `A-B Loop`，可插入每遍 1 小节空拍。
- **科学练琴（Guided Session）**：
  - 单曲时长制排课（`15 / 25 / 40 min`）、Macro Section 范围筛选、盲考、冷启动专项测验与全曲快速分诊；
  - 基于 `Motor-FSRS` 与 `MotorScheduler` 的交错调度、Stage 0 逐拍落键（`1 遍 ≥90%` 或 `2 分钟`上限自动毕业）、速度阶梯与过桥窗（`Bridge Window`）；
  - 零重排 OSMD SVG 渐隐脚手架（`L0–L3` 提示层级、L3 静音拍与 `B0` 1.5s 偷看指法）、可调预设的 `EHS` 眼手跨度遮罩、Micro-Rest / Early Macro-Rest 与听想预演（Audiation Priming）；
  - 支持用 `A0` / `A0+A#0` / `B0` / `C8` 琴键指令（及可选 `CC64` 延音踏板）全程免离手控制练习流。
- **5 维声学画像与外部聚焦教练**：通过 `Bounded Window Attribution` 在连续演奏后生成 5 维客观声学画像（节拍均匀度、声部突出度、连断奏、踏板清晰度、双手同步）与问题小节热点；`External-Focus Coach` 默认使用本地模板反馈，也支持可选 BYOK / PKCE 接入外部模型（仅发送结构化摘要，绝不上传原始 MIDI 时间戳）。
- **无损导入导出与本地持久化**：支持 `.musicxml` / `.xml` / `.mxl`，保留原谱排版、`<direction>`、`<lyric>` 与已有 `<fingering>`，只回写标准 W3C MusicXML 的 `<notations><technical><fingering>`；使用 IndexedDB 缓存乐谱、锚点草稿与练习历史，支持跨设备 JSON 备份导出与并集重放合并。
- **MuseScore 导入 CLI**：提供 `npm run musescore:import`（`bin/musescore-import.mjs`），从 MuseScore 4 页面提取 SVG 与 MIDI 并转换为 `.musicxml` / `.mxl`。
- **数据去向**。指法推理在本机的 Web Worker 中完成。手动上传或拖放文件时，页面会尝试把原文件发送到同一站点的 `/api/scores` 乐谱库。项目的开发和预览服务器会保存到 `uploaded-scores/`，同一服务器的其他使用者也能打开。内置练习和示例不写入这个乐谱库。

![科学练琴（Guided Session）Stage 0 交互界面](docs/screenshots/guided.png)

*科学练琴（Guided Session）Stage 0 逐拍落键视图：当前活动组块聚焦高亮、后续小节渐隐防干扰、底部显示 `A0+` 琴键指令徽标与 88 键手位指引。*

## 快速开始

环境要求：**Node.js `>=22.12.0`**（Vite 8 / Vitest 5 工具链要求）与 npm；如需启用本地高精度指法或 MuJoCo 物理手模后端，另需 **Python 3.12**（`>=3.11,<3.13`）。

### 仅启动前端（无需 Python 后端）

前端默认无后端即可运行：浏览器内自带指法模型，88 键键盘自动退回目标键位、指号与下一步预告。

```bash
git clone git@github.com:sunstrikes/auto-fingering.git
cd auto-fingering
npm install
npm run dev
```

打开 [本地练习页](https://localhost:5173)，选择「基本功练习」或打开 [示例谱](test-corpus/)。自签名 HTTPS 用于支持 Web MIDI。

构建与本地预览：

```bash
npm run build
npm run preview
```

### 一键启动全部服务（前端 + 高精度指法服务 + MuJoCo 物理手模）

项目通过 [scripts/start.sh](scripts/start.sh) 一键启动前端（Vite HTTPS）及本地 Python 能力：高精度指法推理默认以**按需单次子进程**方式运行（不常驻服务、不占用独立端口，并将推理产物持久化到磁盘缓存与浏览器 IndexedDB），MuJoCo 物理手模则经同源 HTTPS 代理转发请求（无需跨域或明文配置）：

| 组件 | 入口 | 默认地址 / 形态 | Vite 路由 | 说明 |
| --- | --- | --- | --- | --- |
| 前端界面与共享乐谱库 | `vite`（`dev` / `preview`） | `https://0.0.0.0:5173`（preview 为 `4173`） | `/api/scores`（内置中间件） | 必需；首次运行自动在 `.certs/` 生成自签名证书 |
| 高精度指法推理（按需单次） | [fingeringProxy.ts](server/fingeringProxy.ts) + [fingering_service.py](server/fingering_service.py) | 按需拉起单次子进程（推理完即退，零常驻内存） | `/api/fingering`（内置中间件 + 磁盘缓存） | 默认；首次导入时跑一次 PyTorch 集成模型并持久化到 `uploaded-scores/.fingering-cache`，后续秒读缓存 |
| MuJoCo 物理手模服务 | [server.py](services/hand_physics/app/server.py) | `http://127.0.0.1:8766` | `/api/physics`（含 WebSocket） | 可选；在 88 键键盘上方叠加连续 3D 半透明手部模拟 |

按顺序完成环境准备并启动：

1. 安装前端依赖：

```bash
npm install
```

2. 创建 Python 3.12 虚拟环境并安装两个后端的依赖（也可将两个后端装在 `.venv-fingering` 与 `.venv-physics` 两个独立环境中；`scripts/start.sh` 会按已安装模块自动识别，或通过 `--fingering-python` / `--physics-python` 手动指定）：

```bash
python3.12 -m venv .venv-physics
.venv-physics/bin/pip install -r services/hand_physics/requirements.txt
.venv-physics/bin/pip install -r server/requirements-service.txt
```

3. 运行一键启动脚本（首次启动若 `models/local-service/manifest.json` 缺失，脚本会自动从 HuggingFace 下载指法权重；按 `Ctrl+C` 可同时停止全部前后端服务）：

```bash
# 开发模式（默认 https://localhost:5173）
./scripts/start.sh
# 或
npm start

# 生产预览模式（默认 https://localhost:4173，缺少 dist/ 时自动执行 npm run build）
./scripts/start.sh --mode preview
# 或
npm run start:preview
```

常用参数变体（不带参数直接运行 `./scripts/start.sh --help` 可查看完整选项与环境变量）：

```bash
# 仅启动前端与按需指法推理，不启动 MuJoCo 物理服务
./scripts/start.sh --no-physics

# 禁用按需指法推理（或 --frontend-only 仅启动前端）
./scripts/start.sh --no-fingering

# 手动指定端口，或由脚本自动避开被占用端口
./scripts/start.sh --web-port 8400 --physics-port 8768
./scripts/start.sh --auto-port

# 仅检查依赖、权重与端口占用情况，不实际启动进程
./scripts/start.sh --check
```

验证服务是否全部就绪：打开终端输出的本地地址（如 `https://localhost:5173`）或局域网地址并信任自签名证书；「指法风格」默认即选中「高精度服务」，可使用 PyTorch 指法模型，88 键键盘上方会自动显示三维半透明手部模拟。也可运行以下命令检查同源代理接口（如改用其他前端端口请替换 `5173`）：

```bash
curl -kfsS https://localhost:5173/api/fingering/health
curl -kfsS https://localhost:5173/api/physics/health
curl -kfsS https://localhost:5173/api/scores
```

如需单独手动运行单次指法推理 CLI 或常驻物理服务，可分别运行：

```bash
# 单次指法推理 CLI（也支持兼容模式 uvicorn server.fingering_service:app --port 8765）
python3 server/fingering_service.py --oneshot --input req.json --output res.json
.venv-physics/bin/uvicorn services.hand_physics.app.server:app --host 127.0.0.1 --port 8766
```

### 离线 Blender 高清视频导出（可选）

如需从 MuJoCo 模拟轨迹 JSON 导出 Blender 离线高清视频（需本机安装 Blender 与 FFmpeg，详情见 [Blender 资产说明](assets/hands/README.md)）：

```bash
.venv-physics/bin/python -m services.hand_physics.cli.export_video --trajectory trajectory.json --output hand_sim.mp4
```

## 使用流程

1. **选谱**。在首页或乐谱库打开「基本功练习」，先试 C 大调音阶、两个八度、仅右手。也可以上传 `.musicxml`、`.xml` 或 `.mxl`。
2. **选指法**。在设置里选 S、M、L 手型。默认使用「高精度服务」，需要微调时拖动「模型影响程度」，松手后重算。也可改用乐句模型、轻量网络或 Lumikey。用「忽略原指法」重算前，可先导出一份当前版本。
3. **查看、拆合组块与微调**：选择多行分页或横向卷轴浏览，点击 `<` `>` 在警告/高风险之间跳转；点击「组块拆合 · 检索锚点 · 编辑」微调分段与提示语；停止状态下点击音符设置锚点并局部重算。
4. **练琴**。用 `←` `→` 逐步读谱，点「听本步」试听，点「练本节」从小节开头等待并循环。选择「等待模式」后按播放，可以边弹边前进。需要按键回声时打开「按键发声」。熟悉后进入「专注读谱」，点「隐藏指法」自测，按 `Esc` 退出。
   - PC 上点击「电脑键位」查看按键，`Z–M` 和 `Q–I` 对应两排白键，`[` 和 `]` 降低或升高一个八度。点击谱面缩放百分比可恢复自动大小。
   - iPad 上可以放大琴键，横向拖动选区，也可用多指弹和弦。音域过宽时推荐先选单手。
5. **备份与导出**：通过「练习备份」导出/合并跨设备 JSON 进度；点击「下载」导出 `.musicxml` 或 `.mxl`，指法以标准 `<fingering>` 标签写回，其他记号保持不变。

## 技术架构

```mermaid
flowchart LR
  A[".musicxml / .mxl"] --> B["主线程解析<br/>Score Document"]
  B --> C["fingering.worker<br/>本地双向 LSTM + CRF + 约束求解"]
  B --> I["chunking.worker<br/>符号组块 + 重复族"]
  C --> D["Hand Position / Transition Cue<br/>风险与换指提示"]
  D --> E["OSMD 渲染<br/>+ 88 键可视化"]
  I --> E
  E --> F["锚点 / 组块编辑<br/>局部重算"]
  F --> C
  E --> J["科学练琴 / Free Studio<br/>MIDI 归因 + 5 维声学画像"]
  J --> K["IndexedDB 持久化<br/>+ JSON 并集备份"]
  E --> G["无损回写 fingering"]
  G --> H[".musicxml / .mxl"]
```

| 层 | 选型 |
| --- | --- |
| UI | React 19 + TypeScript（strict）+ Tailwind CSS 4 |
| 3D 手部叠层 | Three.js 单一正交俯视双色半透明叠层（先离屏合成，约 46% 不透明度），读取标准化 `.glb` 资产 |
| 物理后端（可选） | Python 3.12 + MuJoCo + OSQP + FastAPI（经同源 HTTPS `/api/physics` 代理，按需分窗流式仿真；离线时退回目标键提示） |
| 构建 | Vite 8（Rolldown）+ Web Worker（`fingering.worker` / `chunking.worker`） |
| 乐谱渲染 | [OpenSheetMusicDisplay](https://opensheetmusicdisplay.org/) + 零重排 SVG 渐隐 / EHS 遮罩 |
| 状态与历史 | Zustand（`useStudioStore` / `useGuidedSessionStore`，含撤销/重做） |
| 本地持久化 | IndexedDB（`indexedDbStorage`）+ 跨设备 JSON 并集重放合并（`backupMerge`） |
| 容器读写 | JSZip（`.mxl` 的 `STORE` mimetype 约束） |
| 音频 | Web Audio API + [smplr](https://github.com/danigb/smplr) 采样，失败时退回内置泛音合成 |
| 外设 | Web MIDI API（热插拔、端口选择）+ 虚拟 88 键 / QWERTY 兜底 + 琴键指令路由 |
| 测试 | Vitest、jsdom、Chromium 和 WebKit 练习流程检查 |

## 目录结构

```text
bin/
└── musescore-import.mjs # MuseScore 4 导入 CLI 入口
src/
├── domain/              # 领域模型与纯数据契约（NoteEvent / OnsetSlice / PracticeStep ...）
├── musicxml/            # 解析、无损回写、乐谱修复写回、.mxl 容器读写
├── solver/              # 动态规划、A*、束搜索、重复音型、动作代价、局部锚点重算与修复建议
├── prior/               # 本地乐句模型、TCN、Lumikey、权重加载与校验
├── chunking/            # 符号组块静态分析、运动叠加分析、手动拆合覆盖
├── guided/              # 科学练琴内核（Motor-FSRS、交错调度、声学画像、EHS、渐隐脚手架、琴键指令等）
├── coach/               # 闭世界外部聚焦教练（本地模板、摘要载荷、校验与 BYOK 适配器）
├── workers/             # fingering.worker & chunking.worker 入口与强类型 RPC
├── audio/               # 钢琴音源、节拍器、播放/片段时钟/等待/A-B 循环调度
├── midi/                # Web MIDI 热插拔、端口选择、软件输入、环形缓冲与会话采集
├── persistence/         # IndexedDB 持久化、草稿重映射、多设备 JSON 并集备份合并
├── store/               # Zustand 全局状态（Studio / Guided Session）、Undo/Redo、Diff
├── hooks/               # 持久化、乐谱生命周期、组块分析、科学练琴与外部教练控制 Hook
├── handSim/             # 物理模拟 Key Contact 协议、分窗流式客户端、Three.js 俯视叠层与降级提供器
├── components/          # ScoreViewer / UnifiedPiano88 / GuidedSessionLaunchCard / PracticeSettingsModal ...
├── practice/            # 等待模式状态机、练习步进投影与练习统计
└── musescore/           # MuseScore 4 SVG/MIDI 解析、对齐与 MusicXML 4.0 构建
server/
├── fingering_service.py # PyTorch 高精度指法推理 FastAPI 服务
├── physicsProxy.ts      # Vite /api/physics HTTP 与 WebSocket 同源代理插件
└── scoreLibrary.ts      # Vite /api/scores 共享乐谱库中间件
services/
└── hand_physics/        # Python MuJoCo 物理后端、IK/运动规划、分窗缓存调度与 Blender 导出/渲染 CLI
scripts/                 # 一键启动脚本 (start.sh)、浏览器回归检查以及 fingering/ 训练与评测脚本
tests/                   # Vitest 单元测试与 test-corpus 回归门禁
docs/                    # ADR、设计方案、截图与部署说明
test-corpus/             # 01–05 回归样本（含真实曲目《武昌》）与 ms4-fixtures
```

## 开发脚本

| 命令 | 说明 |
| --- | --- |
| `npm start` | 一键启动前端开发服务器与全部本地 Python 后端（`./scripts/start.sh`） |
| `npm run start:preview` | 一键启动生产预览与全部本地 Python 后端（`./scripts/start.sh --mode preview`） |
| `npm run dev` | 启动 Vite 开发服务器（默认 <https://localhost:5173>） |
| `npm run build` | 生产构建到 `dist/` |
| `npm run preview` | 预览生产构建（默认 <https://localhost:4173>） |
| `npm run typecheck` | `tsc --noEmit` 类型检查 |
| `npm run dataset:fingering` | [从公开谱本重建训练集](docs/fingering/training-data.md#重建训练集)。加 `-- --offline` 可复用缓存，`-- --verify` 只校验已生成的文件 |
| `npm run benchmark:fingering` | 用《武昌》测本机指法推理、整谱重算和局部锁指，不用下载训练集 |
| `npm test` | 运行全部 Vitest 用例 |
| `npm run musescore:import` | 运行 MuseScore 4 转 MusicXML CLI（`bin/musescore-import.mjs`） |
| `npx vitest run --coverage` | 生成覆盖率报告（`coverage/`） |

## 测试与回归门禁

回归样本位于 [`test-corpus/`](test-corpus/)，固定了以下验收标准（详见 [SPEC.md](SPEC.md) 第 7 节）：

- 硬约束零违规：既有 `Finger Anchor`（无物理冲突时）遵循率 100%，`Tie Continuation` 不写指法，同手同拍无非允许重指冲突。
- 《武昌》样本含 73 小节、1,290 个音符事件，其中 1,224 个起音需要指法。经典算法的整谱求解预算为 200 ms。经典算法、已载入的乐句模型和轻量网络都检查 20 ms 的局部改指预算。
- 导出兼容：回写后的 `.musicxml` / `.mxl` 在 OSMD 与 piano.cishoon.top 中正常加载，`<lyric>`、`<direction>`、`<slur>` 等原谱信息无损。
- 交互练琴与科学练琴：节拍器与预备拍、等比调速、Web MIDI 事件解析、等待模式状态机、A-B 循环、符号组块、Motor-FSRS、声学画像、EHS 遮罩与渐隐脚手架均有独立单元测试。
- 在本地用 `npm test` 测量原始性能预算。V8 采集覆盖率会影响计时，可单独运行 `PERF_BUDGET_SCALE=3 npm test -- --coverage` 复现 CI 默认的计时倍率。

在开发或预览服务器上运行浏览器检查。可用 `CHROME_PATH` 指定 Chrome 路径，`STUDIO_URL` 指定服务器地址。

- `node scripts/check-practice-browser.mjs` 验证双手和弦、练习谱、缩放、重复音定位和模型切换。安装 Playwright WebKit 后还能运行 `BROWSER=webkit node scripts/check-practice-browser.mjs`。

- **M1 验收**（对 `npm run dev`，默认 `https://localhost:5173/`）：`node scripts/check-m1-browser.mjs`，验证模拟 MIDI 等待模式、`.mxl` 刷新恢复、乐谱修复撤销/重做及备份恢复。
- **M2–M5 科学练琴验收**（建议 `npm run build && npm run preview`，默认 `https://localhost:4173/`）：`node scripts/check-m2-m5-browser.mjs`，验证符号组块、拆合覆盖、启动卡、`A0+A#0` 暂停/恢复、L2/L3 零重排脚手架、`B0` 偷看、Micro-Rest、5 维声学画像、BYOK 教练（无密钥/原始时间戳泄漏）与 EHS 遮罩。
- **多视口布局回归**（对 `npm run dev`，默认 `https://localhost:5173/`）：`node scripts/check-score-layout-browser.mjs`，跨桌面（`2560×1320`、`1920×950`、`1440×900`）与 iPad 视口检查横向卷轴/多行分页、组块编辑器弹窗与防遮挡不变量。

## 部署

静态部署只需托管 `dist/`。指法模型随站点发布，首次使用时按需加载。若不希望分发内置权重，运行 `VITE_BUNDLE_PRIOR=0 npm run build`。纯静态站点不提供共享乐谱库，上传动作仍会尝试访问同源接口。

- `.github/workflows/ci.yml`：在 Node 22/24 上运行类型检查、Vitest 测试与生产构建（含 `VITE_BUNDLE_PRIOR=0` 瘦身构建校验），并并行运行 Python 3.12 + MuJoCo 无头物理验收套件（`pytest services/hand_physics/tests/ -v`）。
- `.github/workflows/deploy-edgeone.yml`：打 `v*` tag 或手动触发，把 `dist/` 发布到 EdgeOne Pages；需配置 `EDGEONE_PAGES_API_TOKEN` secret（可选 `EDGEONE_PROJECT_NAME` 变量）。
- EdgeOne Pages 部署步骤、匿名预览与项目认领说明见 [docs/deployment-edgeone.md](docs/deployment-edgeone.md)。

## 文档

| 文档 | 内容 |
| --- | --- |
| [SPEC.md](SPEC.md) | 产品目标、数据契约、算法与验收门禁 |
| [GLOSSARY.md](GLOSSARY.md) | 领域术语表（中英对照） |
| [ADR-0001](docs/adr/0001-dual-hand-88key-timeline-studio.md) | 双手 88 键时间轴工作室架构决策 |
| [ADR-0002](docs/adr/0002-interactive-practice-midi-waiting-loop.md) | 交互练琴（节拍器/MIDI/等待模式/A-B 循环）架构决策 |
| [ADR-0006](docs/adr/0006-mujoco-backend-and-blender-hand-assets.md) | 本地 MuJoCo 物理后端与 Blender 单源 M 手型资产架构决策 |
| [手部模拟与回归数据](docs/fingering/README.md) | MuJoCo 手部物理规划、Three.js 俯视叠层与实测回归数据 |
| [指法与练习迭代](docs/practice-and-fingering.md) | 本地网络、数据出处、与旧版对比、复现实验 |
| [历史方案](docs/chord-and-scale-fingering-plan.md) | 早期和弦与音阶指法方案 |
| [docs/octave-span-and-score-repair-plan.md](docs/octave-span-and-score-repair-plan.md) | 八度跨度与乐谱修复建议方案 |
| [docs/musescore-import-phase0.md](docs/musescore-import-phase0.md) | MuseScore 4 导入方案与实现说明 |
| [test-corpus/README.md](test-corpus/README.md) | 回归样本说明与预期结果 |

## 浏览器兼容与限制

- 面向 PC 和约 10.1 英寸 iPad 的横、竖屏布局。Web MIDI 需要浏览器支持和授权，若不可用可使用屏幕琴键或电脑键盘。
- 面向钢琴双手谱，音域固定 A0–C8（88 键）；三行以上总谱、四手联弹、非钢琴乐器指法不在范围内。
- 首次播放会懒加载钢琴采样，网络不可用时自动退回 Web Audio 合成音，不影响指法功能。
- 指法结果由代价模型推导，仅作为练习参考；不同手型/演奏习惯可通过设置中的 `S`/`M`/`L` 与锚点自行调整。

## 许可与第三方声明

本项目基于 [Apache License 2.0](LICENSE) 发布，版权归 sunstrikes 所有（见 [NOTICE](NOTICE)）。

默认[乐句模型](docs/practice-and-fingering.md)从 Mutopia、RANOTE 和 PDMX 选取带指法的谱本，去重后使用 34,911 个训练指号。参见[公开语料、来源对照与筛选](docs/fingering/training-data.md)。可选的 [Lumikey](https://github.com/lumikey/piano-fingering-model) 使用不同的训练数据。各项署名、PIG 数据说明及构建开关见 [NOTICE](NOTICE)。
