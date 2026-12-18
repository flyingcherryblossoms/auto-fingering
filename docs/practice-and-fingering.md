# 逐步练习与本地指法模型

## 先练一小节

从首页或「乐谱库」打开「基本功练习」，选 C 大调音阶、两个八度和仅右手。第一小节先听 E 再看下一步，右手要从 3 指换到 1 指弹 F。点「练本节」从本小节开头循环。能稳定穿指后取消循环，再连起来练。

- **看谱**。左手为紫色，右手为青绿色。当前步把同一时刻需要按下的音放在一起。倚音分步，延音线的续音无需重按。原谱的升降号拼写会保留。
- **自测**。进入「专注读谱」收起琴键，点「隐藏指法」同时遮住谱上和练习条里的指号、换指提示与锁指列表。点音符可以跳转。想检查时点「显示指法」，或按 `Esc` 退出专注模式。这个开关不改写指法和导出的谱。
- **跟弹**。等待模式按音高判断命中。和弦可以逐音按下，已命中的音有勾号，谱面对应音头变淡。「听本步」不会推进游标或计入成绩。启用严格时值时还需满足保持时间。练完一遍会提示一次弹对的步数和建议重练的小节。程序不知道你实际用了哪根手指。
- **调整指法**。选择接近自己的 S、M 或 L 手型。停下后点音头锁定指法，比较前后几个音是否好弹。提示需要大跳时可先减速，检查是否需要提前松键、分手或拆开和弦。保留的原谱指法和手动锁指可能相互冲突，需查看标记。
- **没有电钢琴时**。PC 可显示电脑键位，用 `[` 和 `]` 移动音域，`←` 和 `→` 按步浏览。iPad 可放大屏幕琴键并横向拖动。练习时需要回声可打开「按键发声」，使用自带音色的电钢琴时可以关掉，避免听到两次。
- **界面尺寸**。宽屏默认 105%，较小的窗口为 85%。手动调整后点击百分比恢复自动缩放。布局按 PC 和约 10.1 英寸 iPad 设计。浏览器测试使用 CSS 像素视口，无法替代真机触感、音频延迟和 USB MIDI 测试。

![iPad 竖屏逐步练习](screenshots/practice-ipad.png)

## 练习时容易遇到的问题

| 场景 | 容易误导练习者的地方 | 现在如何处理 |
| --- | --- | --- |
| 双手落键或同手和弦 | 以单手切片为单位前进，容易把同一拍分成两次操作 | [练习步](../src/practice/waitingMode.ts)合并同拍起音，分别标明每只手的目标，保留倚音顺序 |
| 小节内反复弹同一个音 | 只靠音高定位，点后一个音可能选到前一个，改错指法 | [谱面定位](../src/components/ScoreViewer.tsx)结合小节、起音时间、谱表与音高，跳转时同步练习位置 |
| 分手慢练、循环难点 | 跳到另一只手或循环外的告警，谱面和等待判定容易脱节 | [导航](../src/components/warningUtils.ts)按当前手和范围筛选，区分移位、持音和提前松键 |
| 连错几次后终于过关 | 最后一次弹对会掩盖先前错误，完成整段也不知道重练哪里 | [练习统计](../src/practice/practiceAnalytics.ts)另计首次就弹对的步数，并给出一键重练的小节。切换范围或跳步会丢弃未完成的一遍 |
| 读谱时依赖手型图 | 88 键缩小后不易点准，持续看着指号也难检验是否记住动作 | [键盘](../src/components/UnifiedPiano88.tsx)可放大、横向移动和多指触控。专注模式收起键盘，可随时隐藏或恢复指号 |

## 为什么同时使用网络和约束搜索

旧版会给特定和弦转位、指数组合和黑白键排列单独加减分。改变调性、速度或手型后，同一音型可能需要另一批例外。把原有的快速超距代价放到 200 毫秒边界两侧测试，2 指到 5 指跨八度时，相差 0.02 毫秒就能导致代价相差 33。在另一个例子里，求解器为了避开这项代价，宁可让腕部移动整个音程。

现在分开处理三个问题。

1. [动作代价](../src/solver/costModel.ts)根据相邻手指间距、黑白键接触深度、用掉的舒适跨度比例和移腕时间评价指法。连续击键可以移动手腕。超出静止跨度时，结合前音时值、可用时间与剩余距离估计移动负担。200 毫秒附近的告警等级可以变化，代价保持连续。同时按下或持续保持的音仍要通过跨度检查。
2. [重复音型](../src/solver/recurringRuns.ts)把连续单声部里完整的八度重复或原路折返折叠成共享路径。固定接合位置的候选指后求最短路径，反向弹奏按反向动作计分。只有一个八度的往返也会考虑接着弹下一轮的移动。只有重复出现的位置获得有限的偏好，独立的收尾、转折、锁指和持音都能改变结果。它不需要列出各调的标准指号。
3. [乐句模型](../src/prior/sequence.ts)用双向 LSTM 读每只手的上下文，为每个音预测前后两指的 25 种组合得分。线性链条件随机场（CRF）把已知指号作为观测，对未知指号的所有可能组合求和，得到每个音使用 1 到 5 指的概率。锁定一处指法后，前后的建议都能随之变化。

[求解器](../src/solver/solveFingering.ts)将动作代价和模型偏好放在一起取舍。乐句模型按预期错指数量计分，每音为 `λ × (1 − P(候选指号))`。重复位置把这个错误概率和是否偏离共享指法取平均，原有的重复偏好仍保留。轻量网络与 Lumikey 用 `λ × min(6, −log P(候选指号))`。各模式的 λ 量纲不同，切换时恢复对应默认值。

无跨步持音时用反向动态规划，有持音依赖时用 A* 与有界束搜索。[局部重算](../src/solver/localResolve.ts)参考整只手的音符与锁指，还要衔接编辑范围两侧保留的手位。即使网络置信度很高，和弦、持音与可行的手动锁指仍由求解器约束。跨谱表、复杂多声部和远距离跳跃需要人工检查。等待模式下可点警告箭头逐处试听。

## 模型与运行环境

在「练习设置」的「指法风格」里选模型。默认使用本机高精度服务；初次使用相应本地模型才下载权重。拖动偏好强度后松手触发重算，可一键恢复默认。

![手型、指法风格、影响程度和公开数据来源](screenshots/fingering-settings.png)

| 设置 | 推理方式 | 权重大小 | 默认 λ |
| --- | --- | ---: | ---: |
| 高精度服务，默认 | 本机 Python PyTorch 集成服务 | 本地服务 `models/local-service` | 1.0 |
| 乐句模型 | 双向 LSTM、CRF 与约束搜索 | 167,840 字节 | 10 |
| 轻量网络 | [时序卷积网络](../src/prior/temporal.ts)（TCN）与约束搜索 | 122,532 字节 | 1.25 |
| Lumikey | 带指法历史的 Transformer 与约束搜索 | 两份合计 809,016 字节 | 0.85 |
| 经典 | 动作代价、重复音型与约束搜索 | 0 | 无 |

乐句模型的[输入](../src/prior/scoreFeatures.ts)按从拇指到小指的方向对齐左右手。每个音有 108 个特征，包括相邻音程、琴键位置和距离、黑白键、起音与时值、和弦及持音信息。双向 LSTM 每个方向有 96 个隐藏单元，导出时逐行量化为 8 位整数，缩放系数和偏置保留为 32 位浮点数。浏览器检查版本、维度、长度与 CRC32，解码后在 Web Worker 里用 TypeScript 推理。仅训练需要 Python，使用时无需 GPU 或推理服务。

若加载、服务连接或推理失败，网页会提示并回退到基础算法，仍可继续练习。`VITE_BUNDLE_PRIOR=0 npm run build` 排除 `dist/models`，界面仅保留高精度服务与 Lumikey 选项，默认仍为高精度服务。自定义模型 URL 只适用于 [Lumikey](https://github.com/lumikey/piano-fingering-model)。指法推理在本机完成。手动上传和拖放文件还会尝试将原文件发送到同源 `/api/scores` 乐谱库，开发和预览服务器会保存原件。内置练习不会写入该库。

## 整谱评测

[训练和评测清单](fingering/training-data.md)记录了许可、提取、划分、重叠检查和各来源对验证结果的贡献。以下两组共 54 份留出谱，未参与模型训练或参数选择。固定训练权重和求解代价后再对照指号。统一使用 M 手型，移除指号后输入完整单手序列，只比较原谱有标注的起音。**匹配率衡量与这份参考谱的一致程度**。同一乐句可有多种合理指法，结果无法直接说明能否学得更快。

| 留出谱 | 参考指号 | 上版默认 TCN，`9bec883` | 新版默认 | 改善 / 退步 / 持平，份 |
| --- | ---: | ---: | ---: | ---: |
| 车尔尼 Op. 849 全套 | 4,474 | 2,730（61.0%） | 3,030（67.7%） | 27 / 3 / 0 |
| PDMX 留出曲 | 3,520 | 2,251（63.9%） | 2,382（67.7%） | 18 / 5 / 1 |
| 合计 | 7,994 | 4,981（62.31%） | **5,412（67.70%）** | **45 / 8 / 1** |

合计多匹配 431 个指号，提升 5.39 个百分点。106 条有标注的单手序列中，全部已标指号都匹配的从 4 条增至 6 条。当前求解器搭配上版 TCN 仍匹配 4,981 个，经典模式匹配 4,820 个，Lumikey 辅助匹配 4,900 个。

考虑到有些长曲标注较密，另按每份谱等权计算，平均匹配率从 62.88% 升到 68.32%。每次去掉一份谱的左右手，再按其余指号汇总，54 次的提升范围是 5.10 到 5.58 个百分点。这个范围用于检查单份谱对结果的影响，未估计在其他曲库上的置信区间。

[按左右手与起音方式拆分](fingering/training-data.md#哪类指法最缺标注)，右手单音多匹配 307 个，左手保留前音时新按一个音的匹配数持平。

### 可弹性与锁指

- 直接逐音选乐句模型概率最高的手指能匹配 5,482 个指号，但同一和弦出现 18 对重指，快速同指换键 89 次。加上约束后分别为 0 对、27 次。上版默认分别为 0 对、20 次。快速同指换键指相邻两个单音相隔不超过 350 毫秒、键不同而手指相同，包含未印指号的音。新增 7 次均在 PDMX 137597，隔着休止用拇指换键，只有后音标了 1 指。建议结合实际速度和奏法判断。
- 普通提示由 513 增至 535，严重提示由 303 增至 306。新增的 3 个跨度警告出现在车尔尼 Op. 849 第 25 首右手、PDMX 6189645 和 6356226 左手，均为相隔 125 毫秒的连续跨键。这里需要检查移腕时间，未增加同时按键或持音的跨度警告。
- 模拟手动指定部分指法时，每只手每遇到第 4 个印刷指号就锁定一次。只评剩余的 6,038 个指号。上版匹配 4,106 个（68.00%），仅把锁指交给新版求解器可匹配 4,308 个（71.35%），同时让 CRF 看到锁指后匹配 **4,437 个（73.48%）**。两版均保留 1,956 个锁指中的 1,948 个，其余 8 个与约束有冲突。人工锁指实验依赖这套取样方式。

### 历史回归

下列资料曾用于观察算法行为，不能合并到新留出测试中。三组的新版默认均未出现和弦重指或快速同指换键。

| 资料 | 参考指号 | 上版默认 | 新版默认 |
| --- | ---: | ---: | ---: |
| [Beringer 基本功](https://github.com/dvdrndlph/pydactyl/tree/0ad656db9b778508453a7275dc698b9129ca765e/data/corpora/beringer2) | 8,757 | 7,331（83.7%） | 7,452（85.1%） |
| [Burgmüller Op. 100](https://github.com/MutopiaProject/MutopiaProject/tree/af5f362f7544c78691b66f72d1529ffa68c7e6cb/ftp/BurgmullerJFF/O100) 18 首与[车尔尼 Op. 840](https://github.com/MutopiaProject/MutopiaProject/tree/af5f362f7544c78691b66f72d1529ffa68c7e6cb/ftp/CzernyC/O840) 10 首 | 2,047 | 1,346（65.8%） | 1,473（72.0%） |
| [肖邦](https://github.com/MutopiaProject/MutopiaProject/tree/af5f362f7544c78691b66f72d1529ffa68c7e6cb/ftp/ChopinFF) Op. 10 No. 1、Op. 25 No. 2、Op. 35 第四乐章、Op. 69 No. 2 | 2,254 | 1,268（56.3%） | 1,456（64.6%） |

Beringer 取有标注的 84 个文件，每个基本时值 0.25 秒。遇到多套指法，按单手片段选整套匹配较多的一版。456 个单手片段中，全匹配由 229 增至 267。按手别和音高序列去重只有 358 种。Mutopia 采用四分音符 120 BPM，合并同手同音与连音，忽略零时值装饰音。声部分配、跨谱表和指号转录可能有误差。

[内置练习回归](../tests/techniqueStudy.test.ts)覆盖 48 份谱 × 3 种手型 × 2 只手，检查 288 条结果的上下行对应、跨八度一致性、相邻异音同指和告警。练习谱没有写死标准指法。

## 如何复现

运行网页只需仓库中的权重。要重训或做整谱对照，先按[重建训练集](fingering/training-data.md#重建训练集)准备数据和虚拟环境。`npm run dataset:fingering` 一次完成下载、解析、去重、遮盖和校验。以下命令使用默认工作目录。如已复制三个成品 JSON 到其他位置，可修改 `work`，跳过下载。历史回归另需原始提取文件。

```sh
work="$PWD/.scratch/fingering"
py="$work/venv/bin/python"
npm run dataset:fingering -- "$work" --verify

mkdir -p "$work/baseline"
git archive 9bec883 -- src | tar -x -C "$work/baseline"
node scripts/fingering/evaluate.mjs "$work" --set holdout --baseline "$work/baseline" --json "$work/report.json"
node scripts/fingering/evaluate.mjs "$work" --set holdout --compare --locks --baseline "$work/baseline"
node scripts/fingering/evaluate.mjs "$work" --compare --baseline "$work/baseline"
```

`--set holdout` 汇总两组新测试，可改用 `ranote-test`、`pdmx-test`、`abc`、`mut`、`chopin` 或 `dev`。不传 `--set` 时分别评估已有的测试集。`--by-piece` 打印分曲结果，`--json` 同时保存详细数据。`--compare` 跳过经典、Lumikey 和单独的 TCN 预测以节省时间。浅克隆没有旧提交可省略 `--baseline` 及其参数。`whole` 为全匹配的单手序列数，`chordPairs` 和 `quickReuse` 为和弦重指对数和快速同指换键次数。纯网络没有求解器诊断，相关列为 `null`。

### 重新训练乐句模型

[训练脚本](../scripts/fingering/sequence.py)只用清单中的谱面指号，未引入用户乐谱、练习记录、PIG 数据文件或经典算法生成的指号。每 64 个音为一个训练窗口。已标音符给其他手指保留 0.003 的相对权重，未标音符允许全部指号，优化观测序列的负对数似然。增强包括倒排起音组、镜像手别和扰动速度。训练 4 个不同初始化的模型，平均它们去中心化的转移分数，作为单个学生模型的额外训练目标。网页只运行这一个学生。

使用 [NumPy 和 PyTorch 的固定版本](../scripts/fingering/requirements-training.txt)重训时，选择 Python 3.12–3.14。脚本会校验并读取 `sequence-train.json` 和 `sequence-dev.json`，可把测试集放在另一台机器上。旧工作目录没有成品文件时，脚本仍能从各来源提取文件重新组装数据。

```sh
"$py" -m pip install -r scripts/fingering/requirements-training.txt
OPENBLAS_NUM_THREADS=1 "$py" -u scripts/fingering/sequence.py "$work"
node scripts/fingering/evaluate.mjs "$work" --set dev --compare --sequence "$work/sequence-v1.bin"
shasum -a 256 "$work/sequence-v1.bin" public/models/sequence-v1.bin
```

复现[四个随机种子的来源对照](fingering/training-data.md#新增数据带来了多少提升)时，`--direct` 禁用蒸馏，`--seed` 选择随机种子，`--sources` 只改变训练来源。评测时加 `--breakdown` 可按来源、手别、起音方式和原谱指号分组，`--strength` 可以单独试验乐句模型的 λ。

发布版本使用 Linux x86-64、Python 3.14.10、PyTorch 2.10.0+cu128（仅用 CPU，4 线程）和 NumPy 2.5.3。教师种子为 888、1729、666、123，学生种子为 666。每次至多训练 14 轮，按验证集已标指号的边缘负对数似然选检查点。学生第 6 轮最优，量化前后分别为 0.87660、0.87629，量化后逐音选最大值匹配 5,829 / 8,697（67.02%）。发布权重 SHA-256 为 `a5528a7487fa039099c49f2eafadb873e80b100d123cd291fd51fe5d58a0a0aa`。同环境两次运行脚本得到相同文件。不同硬件、数学库或额外的检查点操作可能产生浮点差异。更换权重后应核对脚本打印的 PyTorch 参考值与 [TypeScript 单测](../tests/temporalPrior.test.ts)。

### 验证浏览器和训练端的输入

[特征对照](../scripts/fingering/check-features.mjs)逐音按原顺序比较 Python 与 TypeScript，任意一项误差达到 `1e-6` 即报错。复查时发现长音覆盖五个同向邻音的场景下，浏览器把当前键额外算进了持音范围。修正后重新评测，两组留出谱的整谱匹配数与锁指匹配数都未改变。上表使用修正后的结果。包括[普通文字补充检查](fingering/training-data.md#写成普通文字的数字能否用于训练)在内的 296,944 个起音，108 列的最大绝对误差约为 `2.84e−14`。

```sh
PYTHON="$py" node scripts/fingering/check-features.mjs \
  "$work"/complete.json "$work"/ranote-*.json "$work"/pdmx-*.json \
  "$work"/abc.json "$work"/mut.json "$work"/chopin.json
```

若已运行 `audit_text.py`，可以在末尾追加 `"$work"/text.json`。特征核对仅比较音符输入，训练仍需按清单执行划分、去重和标注遮盖。

### 复现上版轻量网络

[原有清单](../scripts/fingering/sources.tsv)使用 44 份 CC0 Mutopia 文件，共 83 条单手序列、72,769 个起音、6,311 个原谱指号，另有 7 份验证谱。旧流程以原谱指号作锚点，让经典求解器生成权重为 0.2 的弱标签。求解器的[历史参数](../src/solver/weights.ts)包含以 PIG 校准的公开工作。以下命令无需 RANOTE 或 PDMX。

```sh
"$py" scripts/fingering/data.py "$work"
node scripts/fingering/evaluate.mjs "$work" --prepare
"$py" scripts/fingering/train.py "$work"
shasum -a 256 "$work/temporal-v1.bin" public/models/temporal-v1.bin
```

上版 TCN 权重 SHA-256 为 `719f5d8a49c0025067959cc8ce0222d9b1c92a67e73027c17a3b91c49d893de1`。重新生成弱标签依赖求解器版本。

## 本地性能与画面检查

在 Linux x86-64、Intel Xeon Gold 6248 上对[《武昌》](../test-corpus/05-realworld-wuchang.musicxml)进行测试。共 1,290 个音符事件，排除 66 个延音线续音后有 1,224 个需分配指法的起音，组成 811 个单手起音组。下表使用构建后的 Web Worker。每格依次为求解器内耗时和浏览器请求往返耗时，单位为毫秒。往返包括传递整份谱的起音数据，首次还包括线程初始化和从本机取权重。每个浏览器独立启动五次，报告中位数。每次启动内，同谱和局部两项各预热一次、再取五次中位数。不含乐谱解析和排版。Mac mini 和 iPad 的实际耗时需真机测量。

| 浏览器 | 首次求解 | 同谱重算 | 修改第 21 小节右手指法 |
| --- | ---: | ---: | ---: |
| Chromium 145 | 180.4 / 249.1 | 17.6 / 25.3 | 7.7 / 16.4 |
| WebKit 27.2 | 168 / 243 | 17 / 26 | 7 / 16 |

同机 Node 24.18.0 预热动作代价缓存后，强制重新预测整首曲子的中位数为乐句模型 130 毫秒、轻量网络 96 毫秒。乐句模型对新谱计算量更大。平时只为每只手缓存最近一份乐谱的网络输出，依次核对音高、起音和时值。仅修改锁指时复用网络输出，重新计算条件概率和局部路径。

支持 WebAssembly SIMD 时，双向 LSTM 的前向和后向计算使用同一个[矩阵乘法实现](../scripts/fingering/gates.c)，各自持有独立的内存。模块共 728 字节，直接随程序打包。分组顺序和双精度累加与 TypeScript 相同。编译或实例化受限时自动用 TypeScript，首次计算会慢一些。求解器复用同一乐句里相同和弦的手型代价，并跳过两端有一端已被排除的移位。如果一处所有手型都够不到，仍保留路径以供诊断。

正常构建不依赖编译器。只有修改 `gates.c` 时才需用 Zig 0.14.1 运行 `node scripts/fingering/build-gates.mjs`，再核对两条路径输出。可用环境变量 `ZIG` 指定可执行文件。在 Mac mini 等本地设备上，装好项目依赖即可用 `npm run benchmark:fingering` 做 Node 计时，无需训练集。以下 Python 测试需要前文的训练依赖。

```sh
npm run benchmark:fingering
"$py" -m unittest discover -s scripts/fingering
node --test scripts/fingering/read-pdmx.test.mjs
npm test
npm run typecheck
npm run build
npm run preview
```

另开终端，按实际预览地址设置 `STUDIO_URL`，运行 `node scripts/fingering/benchmark-browser.mjs`、`node scripts/check-practice-browser.mjs` 和 `node scripts/check-score-layout-browser.mjs`。默认用 Chrome，可用 `CHROME_PATH` 指定 Chromium 可执行文件。给前两条命令加 `BROWSER=webkit` 可复测 WebKit。练习检查在 Chromium 中发出四个并发触点，在 WebKit 中用三枚电脑按键加一次屏幕触键。测试只使用本地示例。

[手型图示回归](fingering/README.md#正式版回归数据)另测触键和碰撞。与上版默认相比，《武昌》M 手型逐步预览仍有 556 / 571 步通过，连续播放从 84.81% 变为 84.67%。L 手型逐步预览由 552 增至 554 步，碰撞超限由 934 降到 816 个物理步。仿真可能出现迟到、误触和手指碰撞，页面会在必要时隐藏相关手型，保留琴键目标。
