# Model-to-Op Pressure Case Extraction (Phase M)

从**模型级压测/训练/推理实验记录**出发，系统定位静默计算错误（SDC）的**第一现场（First Scene）**与**第一算子/原语（First Operator / Primitive）**，并通过 **Exact Replay → 逐项消融 → 对照闭合 → 升级阶梯** 提取出可独立运行、可复现、可迁移的**算子级最小压测用例**。

本流程沉淀自两类真实一线的模型压测与定位实验记录：
1. **单卡/多卡（DDP、跨组副本、TP×PP）模型训练第一现场与算子提取**（910B2C device2 上的 MLP、Qwen3-130M、`dispatch_map`、v1 失败→v2 收敛复盘，见 `knowledge_base/field_reports/qwen3_first_scene_20261214.md` 与 `repro/repro_qwen3_gradw*.py`）；
2. **多卡集群整网压测 → 单卡背景压力复现 → 减模型/插桩/msprobe → 子图与算子级剥离 + 推理在线预填充捕获**（16 卡整网实验、背景 matmul 压测、张量 `.sum()` 轻量插桩、`silu_backward` 子图与背景压力升级、`fp32 matmul` 现场落盘、推理 prefill `hidden_states` 监控）。

---

## 0. 四条核心不变式（Methodology Invariants）

1. **设备与故障解耦（Decoupling Principle）**
   流程本身**不预设**任何已知指纹、触发载体或剂量规则。错误空间几何（如 `col ≡ 13 mod 16`、`(row%16, col%16)=(2,5)`）、位级特征（单 bit 翻转 vs O(1) 部分和乱码 vs `k×2^b` 进位链错误）与触发条件（精确零、指数跨度、空闲沿、背景带宽竞争等）都是 **M3/M5 的输出产物**，而非前提假设。知识库已有指纹仅用于 M3 对照加速或零/特征普查排序，绝不作为判定门槛。

2. **三重证据链定罪（Three-Fold Conviction）**
   工具（msprobe / 插桩）只圈定"已观测集合上第一个可观测分叉"，必须同时满足以下三条才构成真·第一现场：
   - **基线成立**：健康卡同种子自对照全通过（或已标定合法噪声地板，且故障信号远超地板）；
   - **上游干净**：分叉 step 中嫌疑原语的**所有输入张量**与 golden 一致（证明是本算子计算错误，而非上游传播）；
   - **结构分离**：错误张量的空间/幅值/位级结构明显区别于归约顺序噪声或通信 ULP 漂移。

3. **Replay 先行、消融收敛（Replay-First, Ablation-Driven）**
   **严禁**在拿到第一现场后凭经验直接手写合成配方（如凭先验猜零网格位置/剂量）。正确顺序永远是：**真实操作数原样回放（Exact Replay）→ 单因子逐项消融（每次消融必须保持点火）→ 负对照与健康卡闭合**。跳过 Replay 直接合成导致的 `0/N` 往往是构造缺陷，而不是物理不可复现。

4. **判 NULL 前的五点构造审计（Five-Point Pre-NULL Audit）**
   在任何一层级宣告"算子级不可复现（NULL）"并升级层级之前，必须逐一审计：
   1. **循环执行质量**：是否为**紧循环 + 设备侧标记累积**（禁止循环内逐次 `torch.any(...).item()` D2H 同步排空队列）；
   2. **内核身份一致**：`msprof` 确认物理二进制名、Shape、Dtype、Format（ND/NZ）与转置标记与模型侧完全一致；
   3. **剂量与窗口覆盖**：是否存在过量投毒反向抑制（如密集零网格反而归零）或热点 tile 窗口跨会话漂移（未铺满全 tile）；
   4. **会话活性门控**：已知阳性检测器前后书挡（bookend）确认故障窗口当前活跃（排除休眠/OFF epoch）；
   5. **并发与背景压力**：模型实验是否依赖并发背景负载（如 SDMA 拷贝流、后台 matmul 80% 利用率、L2/HBM 竞争）或空闲沿静默窗口。

---

## 1. 端到端流程图（M0 → M6）

```mermaid
flowchart LR
    M0["M0 · 记录梳理与基线<br/>拓扑/背景压力/rank自证<br/>确定性契约 + 噪声地板"] --> M1["M1 · 轻量全窗扫描<br/>msprobe md5 / 容差<br/>或 轻量sum插桩/减模型"]
    M1 --> M2["M2 · 原语分解 + 窄取证<br/>M2a 0轮逻辑归属<br/>M2b 窄范围tensor dump<br/>(故障卡非侵入自校)"]
    M2 --> M3["M3 · 结构提取与假设<br/>空间mod/幅值/位级XOR<br/>操作数特征普查"]
    M3 --> M4["M4 · 内核级确认<br/>msprof二进制/shape/layout<br/>dispatch静态表 vs tiling"]
    M4 --> M5["M5 · 最小化闭环<br/>Exact Replay → 逐项消融<br/>→ 四重对照 → 升级阶梯"]
    M5 --> M6["M6 · 登记与交接<br/>repro/ + field_report<br/>→ KB更新 / Phase 1-4放大"]
```

---

## 2. 分阶段执行规程（M0 – M6）

### M0 · 模型实验记录梳理 + 确定性基线与噪声地板

**目标**：从已有模型压测记录提取关键约束，建立"分叉即可归因硬件"的基线，并排除多卡映射错位与通信伪噪声。

#### M0.1 实验记录信息提取清单
阅读既有模型压测日志、图表或工单时，先结构化记录 6 项事实：
1. **工作负载形态**：单卡训练 / 多卡 DDP / TP×PP 并行 / 在线推理（prefill / decode）；
2. **故障表现与可观测性**：
   - 显性报错 / 崩溃 vs loss 跳变 vs **静默轨迹漂移**；
   - ⚠️ **AdamW 掩盖效应**：故障把 `~1e-4` 的梯度改写成 `O(1)` 垃圾值时，AdamW 的 `1/sqrt(v)` 归一化会把单步参数更新压回 `~lr`，导致 **loss 曲线完全不跳变**。切勿以 loss 曲线平稳作为"未触发"的判据；
3. **复现前置条件**：是否需要**后台背景压力**（例如实测某故障卡纯模型跑 2500+1000 步全一致，叠加 `run_matmul` 打到 ~80% 利用率后在第 40/109/379 步稳定复现），是否只在降压/常压/特定温度或特定 step 区间出现；
4. **多卡→单卡缩圈记录**：若原始实验在 8/16 卡整网复现，先通过**多容器单卡并行**或**同数据 DDP 跨 rank 互比**锁定物理坏卡；
5. **软件栈与版本**：CANN、驱动、torch / torch_npu、模型代码版本（先排除已知软件越界/算子 bug，避免把软件缺陷当硬件 SDC）；
6. **既有证据资产**：是否已有 dump 文件、profiling 目录、失配 step 编号或误差截图。

#### M0.2 多卡第 0 步：Rank ↔ 物理卡映射自证
多卡环境下 `ASCEND_RT_VISIBLE_DEVICES` 会重排逻辑卡号，绝不能只凭启动命令认定"rank K = 物理卡 K"。在定位前先运行自证脚本：
```bash
torchrun --nproc_per_node=4 --master_port=29501 \
  scripts/model_extract/rank_device_proof.py --reps 200
```
若尚无已知检测器，记录每个 rank 的 `RANK`、`LOCAL_RANK`、`ASCEND_RT_VISIBLE_DEVICES` 与 `npu-smi` 板卡 SN 的一一映射表。

#### M0.3 确定性契约与噪声地板标定（红线步骤）
- **确定性脚本要求**：
  - 所有随机初始化与输入数据在 **CPU 侧固定种子**生成（`torch.Generator().manual_seed(...)`）再 `.to(npu:N)`（规避 `torch_npu` 设备侧 RNG 差异或挂死风险）；
  - 关闭 dropout；固定算子顺序；DDP 场景设单桶 `bucket_cap_mb=1024`（良好实践）。
- **按拓扑选择比对模式（决定性分叉点）**：

| 场景 | 判定方式 | 原因与噪声地板标定 |
|------|----------|--------------------|
| **单卡训练 / 同数据诊断 DDP**（各 rank 相同种子、相同 batch 与初始权重） | **Bitwise MD5 逐位比对** | 同数据 DDP 共识约束使各 rank 逐 bit 一致。先跑**健康卡自对照（dev0 vs dev0）**建立噪声地板（如 `cross_entropy` fp32 标量归约存在偶发 `~1e-6` 1-ULP 抖动，记入白名单排除）；其余项必须 100% pass，否则先修非确定性，**不得继续**。 |
| **跨 Run / 跨组副本分布式**（生产形态：各 rank 不同数据分片，或 TP×PP 并行） | **相对容差比对（禁用 bitwise MD5）** | 跨 run 分布式存在通信/优化器层 ULP 级时序非确定性（实测：孤立 allreduce 逐 bit 确定，但端到端训练 step0 全一致、step1 全权重 ULP 发散，单桶化不修复）。先跑**健康组×2 互比**测噪声地板（通常 `~1e-6`），将 `Norm`/`Max` 相对漂移阈值设在地板上方 3–4 个数量级（如 `1e-2`），与故障写入 `O(1)` 漂移（`~1.0`）拉开 6 个数量级窗口。 |

---

### M1 · 轻量全窗扫描：定位第一次分叉 `(step, API)`

**目标**：以极低开销覆盖完整训练/推理窗口，锁定首次偏离的 step 与 API，并确认其输入与 golden 一致。

#### 路径 A（首选）：`msprobe`（`mindstudio-probe`）两级轻量扫描
1. **模型脚本 5 行最小接入**（逻辑完全解耦）：
   ```python
   from msprobe.pytorch import PrecisionDebugger
   debugger = PrecisionDebugger(config_path=cfg_path)
   for step in range(steps):
       debugger.start()   # 步首开启
       ...                # forward / backward / opt.step()
       debugger.stop()    # 步尾 flush
       debugger.step()    # ⚠️ 必调！漏掉则所有 step 覆写进 step0/
   ```
2. **生成配置并执行扫描**（`task=statistics, summary_mode=md5`，仅 KB/步，不扰动故障卡）：
   ```bash
   python scripts/model_extract/gen_msprobe_configs.py --out-root $WORK --steps 12
   # 单卡：golden 跑两遍（gA/gB 自对照）+ target 跑一遍
   python scripts/model_extract/compare_scan.py \
     --target $WORK/scan_golden2 --golden $WORK/scan_golden \
     --out $WORK/sanity_cmp --steps 4 --exclude cross_entropy
   python scripts/model_extract/compare_scan.py \
     --target $WORK/scan_target --golden $WORK/scan_golden \
     --out $WORK/scan_cmp --steps 12 --exclude cross_entropy
   ```
3. **多卡模式脚本**：
   - 同数据 DDP 跨 rank：`python scripts/model_extract/compare_ranks.py --root $WORK/ddp_scan --steps 12 --ref 0 --ranks 1 2 3`（脚本自动创建 `msprobe compare` 所需的 `proc0 -> rankK` 符号链接视图）；
   - 跨组副本（DDP / TP×PP）：先跑健康组两遍测地板，再跑 `python scripts/model_extract/compare_groups_tol.py --rootA $WORK/groupA_scan --rootB $WORK/groupB_scan --steps 12 --ranks 0 1 2 3 --thresh 1e-2`。
   - **DDP 诊断红利**：单卡下一次触发会经权重更新在 2–3 步内污染数百个张量（如 943/1183）；而同数据 DDP 的 `all_reduce` 每步压平传播，跨组容差模式又把 AdamW 摊平后的 `~lr` 传播压在阈值下方，使**多次独立触发事件逐一冒头、可干净计数**。

#### 路径 B（备选与长程/推理/无 msprobe 场景）
当模型使用自定义 C++/融合算子导致 `msprobe` 不可用、或故障发生在数百/数千步之后、或处于在线推理服务场景时，按成本递增选用：
1. **轻量张量标量指纹插桩（`.sum()` / CRC32 Hook）**：在模型各模块正/反向输出注册轻钩子，每步打印 `tensor.float().sum().item()`（或原始字节哈希）与 golden 逐步比对，零磁盘占用来定位精确的故障层与方向（曾借此快速锁定 `silu_backward` 与 `fp32 matmul`）；
2. **减模型 / 子图二分（Model Ablation）**：从整网逐步裁剪模块（如先去 MoE/gate、再减层数）并重跑观察是否仍触发。若剪掉某子模块后触发消失，说明该模块要么**包含故障算子**，要么**提供了触发所需的背景压力/数据分布**；
3. **长程窗口定位**：`md5` 全程扫描（数千步仅 MB 级）+ checkpoint 二分回放缩窗；或用 `list` 仅盯高危算子族（如 `["linear","matmul","mm","bmm"]`）+ `data_mode=["output"]`；
4. **在线精准捕获**：
   - `msprobe` `task=diff_check` + `bench_path=<golden dump>`：命中 `diff_nums` 个差异自动停训落盘；
   - **自校验双跑 Hook（flicker 故障最强在线手段）**：对目标算子用同一输入立刻算两遍，若输出逐位不一致则立刻落盘输入/输出张量（仅目标算子 2× FLOPs，可抓到被 AdamW 掩盖或概率极低的事件）；
   - 无健康卡时用 `msprobe acc_check -api_info <dump.json>` 以 CPU 重算作标杆；
5. **推理场景（Serving / Prefill）**：定期向 prefill 队列注入固定 prompt（或利用 padding/health-check 通道设 `max_new_tokens=0`），捕获 `hidden_states` / logits 与 golden 比对，记录日志但不污染正常推理队列。

**M1 准出判定**：拿到首个非噪声分叉 `(step, API, dtype, shape)`，且确认该 API 的所有 `input` 与 golden 一致（排除传播）。

---

### M2 · 原语归属分解 + 窄范围张量取证（顺序不可颠倒）

#### M2a · 逻辑原语归属分解（0 次运行）
把嫌疑高阶 API 展开为底层数学原语，对照 M1 的 I/O 分叉粒度完成免费归属：
- 例如 `Functional.linear.24.backward` 包含两个 GEMM：`output.0 = grad_x = grad_out @ W`、`output.1 = grad_W = grad_out^T @ act`。若 `output.0` 干净、`output.1` 出错且输入一致，则 **0 轮额外运行**即可将嫌疑锁定为 `grad_W` 这一个 matmul；
- 按调用序号反推模块名（如 Qwen3 每层 7 个 Linear：`linear.N → layers[N//7].{q,k,v,o,gate,up,down}[N%7]`）；
- 仅当嫌疑 API 是**不透明融合算子**（内部子 kernel 无法通过 L1 I/O 区分）时，才增加一轮 `msprof` 内部 kernel 拆解或 `L2` 级 dump。

#### M2b · 窄范围 Tensor Dump + 故障卡非侵入自校验
只 dump 归属后的目标原语输入/输出张量：
- 配置 `task=tensor`，用 `list` **子串匹配**精确定点（如 `["linear.24", "linear.17"]` 或 `["matmul"]`）；
- **⚠️ 致命坑 — 重型 Dump 扰动故障卡**：全量 `[".backward"]` tensor dump（数百张量/步，GB 级）曾在故障卡上诱导全域 ~0.4% 的运行间噪声（`673/675` 张量漂移），而健康卡 `dev0` 自跑为 `0/675`！因此**必须用故障卡自身跑两遍同配置窄 dump 做非侵入自检**，健康卡干净不能证明对故障卡无侵入；
- **必须覆盖完整步数窗口**：由于 SDC 随机触发，取证 run 的首发 step 通常与 M1 扫描 run 不同（如 M1 在 step8，M2 落在 step4；MLP 从 step3 变 step6）。绝不能只 dump M1 的单步，需 dump 整个窗口并在取证 run 内部重新定位首分叉，事后只保留首个分叉 step 的双侧 `.pt` 证据（清理其余 step 省磁盘）。

---

### M3 · 错误结构提取 → 触发条件假设（设备无关）

对 M2 捕获的双侧 `.pt` 张量运行原始比特取证脚本：
```bash
# 单卡
python scripts/model_extract/analyze_first_scene.py \
  --golden $WORK/tns_golden --target $WORK/tns_target --steps 12 --inspect-inputs
# 多卡 DDP
python scripts/model_extract/analyze_first_scene.py \
  --root $WORK/ddp_tns --gold-rank 0 --tgt-rank 2 --steps 12 --inspect-inputs
```

脚本按原始字节（FP-19 安全，不依赖易漏检的 NPU `torch.equal`）提取四类设备无关证据：
1. **错误空间几何（指纹输出）**：错元素数量与稀疏度 `n_bad / numel`；`last_dim % 16`、`row % 16` 及二维分形槽位 `(row%16, col%16)` 直方图；错行/错列是否聚集成连续 16 宽 M-tile / N-tile 块（暴露 tiling 映射窗口）；
2. **幅值与位级 XOR 结构**：`max_abs_diff`、`max_rel_err`、golden/target 样例值、**原始 bit-XOR 位频直方图**——
   - 单一 bit 位集中（或误差恒为 `k×2^b`）→ 位翻转 / 进位链失效；
   - 稀疏钉死在固定 `mod 16` 槽位 + `O(1)` 乱码替代 `~1e-4` 正常值 → 部分和累加器边缘 lane；
   - 全域均匀微小偏移 / 尾数位弥散 → 归约顺序差异或下游传播，**不是**硬件第一现场指纹；
3. **操作数触发特征普查**：结合物理 kernel 的 A/B 映射（⚠️ `grad_W = mm(act^T, grad_out)` 中 B 操作数是 `grad_out`，不是 `act`！），扫描所有输入操作数的：
   - 精确零（`== 0.0`、`±0.0`）总数、占比及 `(k%16, j%16)` 分布，并与出错输出列做交集检验；
   - 非规格化数（denormal）、极值、指数跨度（`log10|x|` 分位）、小幅值整数/三值分布、幅度均值/最大值；
4. **进阶加速 — 机理驱动的候选预测地图（Zero / Feature Census Hook）**：
   一旦提炼出候选触发特征（如 B 侧热点精确零），可在**健康卡跑 1 步**挂载零成本 hook 普查模型每一层每一个同类算子的特征剂量，直接按剂量排序输出高危算子清单，实现从"事后排查"升级为"事前预判"与**分级采集**（0 级特征普查 → 1 级算子族定向 md5 → 2 级按剂量排序的窄 tensor dump）。

将 M3 产物对照 `references/test_cases_lookup_guide.md` 与 `references/global_fault_patterns.md`，判断属于已知故障家族还是新发现的指纹类别。

---

### M4 · 物理内核确认与 Dispatch 映射表（`msprof`）

**核心认知**：逻辑 PyTorch API 与底层物理内核二进制不是一一对应（例如 Qwen3 中 attention 投影走 `MatMulV2`，MLP 走 `MatMulV3`；不同框架入口 `DetectMatMul` 与 `torch.matmul` 也可能路由到不同二进制）。仅匹配数学形状不能保证复现同一内核！

1. **抓取模型侧物理内核身份**：
   ```bash
   msprof --application="python train.py --device $TGT --steps 2" --output=$WORK/prof_model
   ```
   （或训练脚本内嵌 `torch_npu.profiler` 配小窗口 `schedule(wait, warmup, active)` 降低侵入性）。读取 `op_summary_*.csv` 记录：
   - 物理二进制名（看 `Op Name` 后缀，如 `MatMulCommon_MatMulV2` vs `MatMulV3Common_MatMulV3`——注意 `aclnnMm` 与 `aclnnMatmul` 入口不同但可落到同一二进制）；
   - `Input Shapes / Dtypes / Formats`（ND vs NZ，转置布局 NN/TN/NT/TT）；
   - `Block Dim`、实例耗时 `Duration (us)`、`Wait`、`aic_mac_ratio / mte2 / fixpipe` 流水占比（作为 M5 复现侧的执行状态基线！）。
   - ⚠️ 结构性慢（如 dx matmul 变体天然比 grad_W 慢）不是故障信号，需跨 step/run 比对。

2. **二分法理解 Dispatch 与 Tiling**：
   - **静态二进制选择（Dispatch）**：仅由静态元数据 `(M, K, N, batch, dtype+acc_dtype, format, transpose, SoC, CANN版本)` 决定，**与张量数值内容、负载温度、设备编号完全无关**。因此可用 `randn` 网格 1 分钟扫出 CANN 版本绑定的 dispatch 映射表：
     ```bash
     msprof --application="python scripts/model_extract/dispatch_map_sweep.py --dtype bf16" --output=$WORK/prof_sweep
     python scripts/model_extract/dispatch_map_sweep.py --parse-prof $WORK/prof_sweep --out $WORK/dispatch_map.json
     ```
   - **动态 Tiling 层**：K 轴分块与 tile→AICore 映射在每次发射时按形状计算；同一二进制在不同形状下 tiling 不同，"坏行聚集在 M-tile 窗口"即 tiling 层现象。
   - **操作纪律**：dispatch 静态验证（`msprof` 对齐），故障触发动态点火验证，两件事分开做。

---

### M5 · 最小化提取闭环：Exact Replay → 逐项消融 → 对照闭合 → 升级阶梯

本阶段是整个提取流程的核心，必须严格按以下四步推进：

#### Step 1 · Exact Operand Replay（强制首测）
直接把 M2 落盘的真实输入张量喂给 M4 确认的精确原语，使用**紧循环 + 设备侧标记累积**模板点火：
```bash
python scripts/model_extract/op_replay_template.py \
  --op mm --input-a $EVID/act.pt --input-b $EVID/grad_out.pt \
  --transpose-a --reshape-a -1,2048 --reshape-b -1,1024 \
  --device $TGT --reps 200 --json-out $WORK/replay_dev$TGT.json
```
**关键执行规范**：
- **严禁循环内逐调用 D2H 同步**：不要在 `for i in range(reps):` 里写 `if torch.any(g != r):`！每次 `.item()`/隐式 bool 转换都会排空 NPU 队列，拉长内核墙钟（实测 392 µs vs 紧循环 267 µs / 训练 197 µs）并显著压抑触发。必须在设备侧预分配标记张量 `flags[i] = ...`，整轮结束后一次性 `.cpu()`；
- **双采样防闪烁 Golden**：取连续两次原始比特完全一致的输出作为 golden（防第 0 次运行刚好触发污染基准）；
- **分支判断**：
  - 若 Exact Replay 点火且指纹匹配 M3 → 证明数据+单原语即充分，进入 Step 2 消融；
  - 若 Exact Replay 为 `0/N` → 必须先完成 **§0 五点构造审计**（核对 `msprof` 二进制与墙钟、紧循环无 sync、bookend 阳性书挡确认会话活跃、≥3 独立进程）；全部通过仍为 `0/N`，才判定存在执行上下文依赖并进入 **Step 4 升级阶梯**。

#### Step 2 · 单因子逐项消融（One-Factor-at-a-Time Ablation）
从真实操作数出发，**每次只替换一个因子**向纯净合成配方收敛。每次替换后立即点火：
- **继续点火** → 该因子非本质，可化简；
- **点火归零** → 发现了必要触发规律！立刻退回一步并在该因子上做局部扫描以刻画规律。

推荐消融顺序：
1. **非触发操作数合成化**：真实激活/权重 → 同幅度高斯随机张量（验证不需要真实语义数据）；
2. **触发操作数背景与特殊值解耦**：真实 B → 合成高斯背景 + 真实零/特征掩码（分离数值分布与特征位置）；
3. **特征剂量与位置最小化**：真实掩码 → 热点子集 → 单点/稀疏密度窗口扫描（⚠️ 警惕**非单调剂量陷阱**：密集零网格 `16k×64j` 反而让缺陷 leaf 空转导致 `0/200`，每列仅放 1 个稀疏零 `k=2` 反而恢复 5–7/200；int8 满量程 `0%` 而 ternary `zf=0.05–0.2` 达 `100%`）；
4. **全窗口覆盖防漂移**：故障资源的活跃 `(M, N)`-tile 窗口会**跨会话漂移**（如训练期命中 N-tiles 33–47，后续会话漂移到 N-tiles 0–15）。最小合成配方必须把稀疏触发点**铺满所有 tile 窗口**（如全部 64 个 j-tile），禁止钉死在单次观测的局部列区间；
5. **几何缩放与边界探查**：在 M4 dispatch 映射表的同一二进制区间内尝试缩小 `M/K/N`（保持 mod-tile 结构），探测是否存在硬结构门槛（如 `cumsum` 的 `M ≥ 14336`）。

#### Step 3 · 四重对照闭合（Control Closure）
合成最小算子用例上线前必须全部通过：
1. **健康卡对照**：同脚本跑健康卡（`--device $GOLD`）必须 `0/N`；
2. **负对照臂**：去掉核心触发特征（dense 无零臂 / 错位零 `(k+1, j+1)` 臂 / 切换 dtype 或 axis）必须 `0/N`，证明是机制特异性而非伪影；
3. **指纹闭环**：出错坐标的 `mod 16` / 幅值 / 位级 XOR 必须与 M3 模型第一现场一致；
4. **独立进程稳健性**：至少 ≥3 个独立 OS 进程复现（对抗进程级 lane-pin / 窗口漂移；epoch 门控型故障需带 bookend 阳性对照与重试）。

#### Step 4 · 升级阶梯（Escalation Ladder — 仅当单算子通过五点审计仍 NULL 时启用）
按最小复杂度逐级抬升，**任何一级稳定点火即收敛**：

| 层级 | 构造方式 | 典型适用场景与实测来源 |
|------|----------|------------------------|
| **Level 0 · 纯算子级** | 单原语 + 合成触发输入 + 紧循环 | 数据模式/累加器 lane 门控（如 `repro_qwen3_gradw.py` 5–7/200） |
| **Level 1 · 算子 + 并发/时序上下文** | 单原语叠加：① 并发持续 SDMA 拷贝流；② 后台重算子压力（如 `run_matmul` ~80% 利用率、交替大 GEMM 压 L2/HBM）；③ 迭代反馈输入；④ 空闲沿 `burst → sleep(t_off) → attack` | 纯算子孤立执行过冷或依赖带宽/电压/弛豫耦合（如 `1月神机定位记录` 中单跑 `silu_backward` 迭代 + matmul 背景压力复现；49 号卡空闲沿范式） |
| **Level 2 · 模块 / 最小子图级** | 保留紧邻上下游算子的 `nn.Module` 或最小子图（如 `nn.Linear.backward`、或 `silu_backward + MLP 2×matmul + mul` + 背景 matmul） | 触发依赖短程内核流调度、缓存驻留或特定内存复用模式（如 `1月神机定位记录` 1125：孤立 `silu_backward` 长期未复现，叠加 MLP 附加计算+背景压力后每次必现） |
| **Level 3 · 最小工作负载级（兜底）** | 固定种子精简模型跑 K 遍（如 12 步），最终参数权重按位 MD5 互比（健康卡 100% 一致，故障卡分叉） | 上述三级均未点火或作为回归兜底安全网（如 `repro_qwen3_gradw_workload.py`，3/3 run 稳定触发） |

---

### M6 · 登记沉淀与闭环交接

提取收敛后，按以下四步沉淀进 `npu-pressure-test` 知识体系：
1. **入库可执行用例**：写入 `repro/repro_<model>_<op>.py`（含完整 docstring、参数化 `--device`/`--reps`、validated golden、紧循环设备侧校验、指纹输出、JSON 结果）；必要时保留 `repro/repro_<model>_workload.py` 作 Level-3 兜底；
2. **撰写现场报告**：写入 `knowledge_base/field_reports/<model>_first_scene_<YYYYMMDD>.md`，记录模型配置、第一现场坐标与指纹、内核身份、消融轨迹、对照结果与坑点——供 **Phase K** 自动蒸馏为客观事实卡与设计原则；
3. **回写全局故障库**：更新 `references/global_fault_patterns.md`、`global_history/fault_pattern_index.md`（若产生新术语同步写入 `references/glossary.md`）；
4. **可选交接至 Phase 1–4**：若提取出的算子级用例触发率偏低（如 2–5%/call）或仍需进一步压缩最小 shape / 放大命中率，可将其直接作为 Phase 1.1 / `4b-seed` 的定向种子，进入 §3.2.5 **乘胜追击（amplify mode）** 闭环进化！

---

## 3. 实测案例库与反模式复盘

### 案例 A · Qwen3-130M 训练（device2，单卡 + DDP + 跨组，2026-12-14/15）
- **M0–M1**：130M bf16 4 层模型，AdamW `lr=1e-5` 掩盖梯度破坏（裸跑 loss 差异仅 `~1e-6`）。`dev0` 自对照锁定唯一噪声地板 = `cross_entropy` 标量。md5 扫描在 step8 抓到 `Functional.linear.24.backward.output.1` & `linear.17.backward.output.1`（输入 md5 全一致）。
- **M2**：M2a 零轮归属为 L3/L2 `o_proj grad_W` GEMM。踩坑：全量 `[".backward"]` dump 在故障卡上诱发 `673/675` 张量全域扰动 → 改为 `list=["linear.24","linear.17"]` 窄 dump 干净捕获 step4 唯一分叉（128 错元素）。
- **M3**：128/128 `col ≡ 13 mod 16`（坏列 541–765，M-tile 120–122），`O(1)` 垃圾值替换 `~1e-4` 梯度；B 操作数 `grad_out` 含 7253 个精确零，其中 14 个落在 `(k≡2, j≡13) mod 16`。1 步零普查 hook 成功预测 `o_proj` > `v_proj` > `QK^T`，后续分别在单卡（`o_proj`）、同数据 DDP（`Torch.matmul.0/6.forward` `QK^T`，111 错元素 100% `col≡13`）、跨组容差（`linear.23` `v_proj`，Norm drift `0.964`）全部实测命中！
- **M4**：`msprof` 确认 attention 投影走 `aclnnMatmul_MatMulCommon_MatMulV2`（197.2 µs，blockDim 24），MLP 走 `MatMulV3`；64 点 `randn` 扫描成表回测 100% 命中。
- **M5（最关键教训：v1 反模式 → v2 突破）**：
  - *反模式 v1（`0/200` 假阴性）*：跳过 replay，直接手写 `16k×16j` 零网格 + 逐调用 `torch.any` 同步循环，误判"算子级必然 NULL"；
  - *修正路径*：Exact Replay 实测 **2/200**（`col 29 ≡ 13`）→ 要素分解证实仅 14 个热点零 + 合成基底即达 **9/200** → 逐一清除三个构造缺陷（① 紧循环去同步，墙钟 392 µs → 267 µs；② 稀疏单 `k=2` 替代密集零网格；③ 铺满全部 64 个 j-tile 覆盖漂移热点窗口）→ 最终 `repro/repro_qwen3_gradw.py` 达成 **dev2 5–7/200 (`col13_frac=1.0`), dev0 0/200**。

### 案例 B · 4 层 bf16 MLP 探测器（device2，2026-12-14）
- ReLU 输出天然提供 ~50% 精确零喂给 `grad_W` 的 B 操作数（`MatMulV3`）；md5 扫描仅 400 KB/12 步；tensor 取证在 step6 捕获 `Functional.linear.2.backward.output.1`（54/54 错元素 `col≡13 mod 16`），step7 即扩散到 18 张量/数百万元素——印证"必须逐步全窗比对，不可从终态反推"。

### 案例 C · 16 卡整网压测 → 子图与背景压力升级 + 推理监控（`1月神机定位记录`）
- **多卡缩圈 + 背景压力必要性**：16 卡整网 11 组实验多组结果分叉；切单卡纯模型跑 2500+1000 步均 bit 一致，**叠加后台 `run_matmul` 打到 ~80% 利用率**后，故障卡 6 在第 40/109/379 步稳定复现，并用 `msprobe` 同步模式 tensor dump 抓到 `step 127` 反向 `dk` 输出首错。
- **减模型 + 轻量 `.sum()` 插桩 + Level 1/2 升级**：对 `bigop` 模型去 MoE/gate 未复现 → 改在正反向插入 tensor `.sum()` 打印，定位到 `silu_backward`（及另一次实验中的 `fp32 matmul`）；随后实测：
  - 孤立 `silu_backward` 随机输入长跑 → 未复现；
  - **`silu_backward` + MLP 附加计算（两次 matmul + mul）+ 后台 matmul 压力（Level 2）** → 多次运行**每次必现**；
  - 孤立 `silu_backward` 迭代输入 + 后台 matmul 压力（Level 1）→ 可复现，但耗时远长于 Level 2；
  - 完整印证了 M5 Step 4 升级阶梯的实战价值。
- **推理在线捕获**：在不侵入正常推理流的前提下，通过固定 prompt prefill（`max_new_tokens=0`）捕获 `hidden_states` 与 golden 对比，实现在线静默错误监控。

---

## 4. 速查检查表（Quick-Reference Checklists）

### 真·第一现场 vs 假分叉
- [ ] 健康卡自对照（单卡/同数据 DDP）全 pass，或噪声地板（跨组）已实测且阈值设在其上方 3–4 个数量级
- [ ] 分叉 step 中该算子的所有输入与 golden 一致（排除上游传播）
- [ ] 错误结构具可区分特征（稀疏/tile-mod 聚集/单 bit XOR/大幅值异常），非全域均匀微小归约漂移

### 触发要素三问
1. **在哪个操作数？**（以 `msprof` 物理 kernel 形态的 A/B 映射为准，切勿想当然）
2. **在什么坐标/分布？**（`k mod 16`、`j mod 16`、tile 窗口、指数跨度、小幅值/双符号等）
3. **剂量与密度窗口？**（警惕非单调窗口：过密/满量程可能反向抑制！）

### `msprobe` 高频坑点速查
1. **必调三件套**：`start()` / `stop()` / `step()` 缺一不可，漏 `step()` 全部写进 `step0/`；
2. **`compare` 路径粒度**：`-tp`/`-gp` 必须指向 `stepN/`（其下恰一个 `proc*` 目录），多卡 `stepN/rankK/` 需建 `proc0` 软链视图；
3. **`list` 是子串匹配**：`[".backward"]` 即可抓全部反向，`["linear.24"]` 即可窄范围定点；
4. **故障卡重 dump 扰动**：GB 级全量 dump 可改变故障卡行为，务必窄范围 + 故障卡自身双跑验非侵入；
5. **取证须全窗口**：首发 step 逐 run 漂移，取证 run 不可只 dump 扫描命中的单步；
6. **跨 run 分布式禁 bitwise**：通信/优化器 ULP 抖动导致 step1 起全权重发散，必须切相对 Norm/Max 容差模式；
7. **容错截断文件**：多 rank 高并发落盘偶现极少数截断 `.pt`（如 2/591），取证脚本须跳过异常文件而非崩溃。
