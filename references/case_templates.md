# Case Construction — K.3 用例构建框架:三维设计

K.3 把 `knowledge/principles/` 的设计原则实例化为可执行用例。**一个压测用例由三个
正交维度定义**,每个维度的取值都由原则卡(P-NNN)的目标物理量(`stress_quantity`)
决定,不允许无理由取值:

```
具体用例 = D1 压测模式(怎么压)× D2 算子对象(用什么压)× D3 输入规格(压多大的料)
```

> 组合产物经 §4 规则筛选后,序列化为 instance JSON(§5),成为 Phase 1.1
> `seed_round1.py` / 4b-seed `seed_roundN.py` 的直接设计输入。

## D1 · 压测模式(Pattern)— 压力的时序结构

压力**在时间轴上如何施加**。注册值:

| 值 | 含义 | harness 支持 |
|----|------|--------------|
| `P-SINGLE` | 单例执行:单算子(或单算子对)独占设备重复 repeat 次 | ✅ `execution_mode=single` |
| `P-SERIAL` | 多用例串行:多算子链式依次执行(前一算子输出喂后一)或同轮内多实例顺序下发 | ✅ `execution_mode=chain` / 轮内顺序 |
| `P-PARALLEL` | 多用例多流并行:N 条流(计算流/SDMA 流)同时执行不同/相同用例 | ✅ `execution_mode=multi_stream` + `stream_count` |
| `P-DISPATCH-CONT` | 连续下发:repeat 次背靠背无间隔(现状默认) | ✅ 默认行为 |
| `P-DISPATCH-PACED` | 间隔下发:repeat 之间插入可控间隔/占空比,含业务 on/off 切换(满负载↔空闲阶跃)、多流同频启停 | ⚠️ **需 harness 扩展**:`dispatch` 字段 `{interval_ms, duty_cycle, sync_start_stop}` |

**由原则选值**:原则的时间特征决定 D1。目标物理量是**瞬变量**(di/dt、电压
droop、负载瞬变)→ 必须含 `P-DISPATCH-PACED` 或 `P-PARALLEL` 的启停/阶跃结构;
目标物理量是**累积量**(热累积、阈值漂移、存储单元保持)→ `P-DISPATCH-CONT` +
`P-SINGLE` 持续满压。每条 D1 取值在原则卡 `case_family_hints` 中有对应标签。

## D2 · 算子对象(Operator Object)— 压力的载体类型

压力**由哪类计算实体产生**。注册值:

| 值 | 含义 | harness 支持 |
|----|------|----------------|
| `O-NATIVE` | torch 原生算子(aten 经 torch_npu 下发:add/matmul/relu/cumsum…) | ✅ `resolve_operator`(torch/F/torch_npu 三级回退) |
| `O-FUSED` | 融合算子(torch_npu 融合 API:`npu_fusion_attention`、`npu_mm` 类、融合 norm 等) | ✅ 同名解析;⚠️ §0.4 catalog 需扩展枚举 `torch_npu.npu_*` 融合命名空间 |
| `O-COMPLEX` | 复杂算子:FA(FlashAttention)、Conv 类 — 高功耗、多阶段流水、内部多单元协同 | ✅(作为 O-NATIVE/O-FUSED 的 heavyweight 子集,以 `complexity: complex` 标注入 catalog) |
| `O-CUSTOM` | 定制算子:Triton / Ascend C 编写的用户 kernel | ⚠️ **需 harness 扩展**:instance 携带 `custom_op: {module: <path>, entry: "run"}`,harness 用 importlib 加载,约定 `run(inputs, operator_config, stream) -> tensor` 入口 |

**由原则选值**:机制链的受力环节决定 D2。压 CUBE 功耗 → `O-COMPLEX`(FA/big
matmul)优先于 `O-NATIVE` 小算子;压 SDMA/MTE → `O-NATIVE` 数据搬运类;验证定制
kernel 的硬件交互 → `O-CUSTOM`。`rationale` 必须引用事实 ID(为什么选择这个载体
能产生目标物理量)。

## D3 · 输入数据规格(Input Spec)— 压力的强度剖面

每次执行**喂给算子的料**。注册值(shape 族 × dtype × 值分布):

| 子维 | 注册值 | 物理含义 |
|------|--------|----------|
| shape 族 | `S-LARGE` 大 shape(拉满 HBM 80% 预算) | 最大化单步功耗/访存量 |
| | `S-WIDE` 扁长 shape(如 M 小 K 巨大) | 长归约轴,特定流水压力 |
| | `S-TALL` 瘦高 shape(如 M 巨大 K 小) | 另一种 tiling/搬运剖面 |
| | `S-ALIGNED` / `S-MISALIGNED` tile 对齐 / 非对齐 | 对齐偏移改变访存与计算路径(既往实验:对齐偏移可独立改变错误率) |
| dtype | `bf16` / `fp16` / `fp32` / `int8` | 数据位宽 → 单周期功耗、累加器路径、HBM 带宽占用 |
| 值分布 | `uniform` / `normal` / `mixed-exponent` / 稀疏… | 输入值分布影响数据通路的翻转率与累加行为(既往实验:指数多样性主导 cumsum 触发) |

**由原则选值**:原则要最大化的物理量 → 选能放大它的 shape 族与 dtype;机制链
涉及数据通路(累加器、进位)→ 值分布成为主变量。一个用例可注册 shape 扫描
(`S-LARGE` 一档 + `S-ALIGNED/S-MISALIGNED` 一对)作为同族兄弟实例。

## 三维组合流程(每条 active 原则执行一遍)

1. **读原则卡**:取 `stress_quantity`、机制链、`case_family_hints`、`target_hw`。
2. **定 D1**:按"瞬变/累积"时间特征选 pattern 值(见 D1 选值规则)。
3. **定 D2**:按机制链受力环节选载体类型(见 D2 选值规则)。
4. **定 D3**:按物理量放大策略选 shape 族/dtype/分布(见 D3 选值规则)。
5. **组合成实例**,逐条过 §4 筛选规则。

**示例(由 P-001"最大化电压 droop"推导)**:
- D1 = `P-PARALLEL`(4 计算流)+ `P-DISPATCH-PACED`(on/off 周期切换,占空比 50%)
  — 瞬变量需要阶跃结构;
- D2 = `O-COMPLEX`(FA 或大 matmul,CUBE 满载)— 单步电流最大;
- D3 = `S-LARGE` + `bf16`(单步功耗峰值)+ 一组 `S-ALIGNED/S-MISALIGNED` 兄弟对;
- 对照对:同 D2/D3 + `P-DISPATCH-CONT` 的 SUSTAIN 基线 → Phase 3 分离瞬变 vs 累积。

## 4. 筛选规则(组合后逐条过)

1. **兼容性**:D1 的时序结构必须能放大 D3 提供的强度剖面(如 `P-SINGLE` 小
   shape + `P-DISPATCH-PACED` 无意义——单步电流太小,阶跃无落差);不兼容丢弃。
2. **去重**:同参数组合经 `deterministic_instance_id` 天然去重。
3. **HBM 检查**:填充后估算内存 ≤ 可用 HBM 80%(与 §1.2 一致)。
4. **对照配对**:每个"瞬变"用例配同 D2/D3 的 `P-DISPATCH-CONT` 基线,成对出现。
5. **harness 可执行性**:含 ⚠️ 扩展字段(`dispatch` / `custom_op`)的用例,须先
   完成对应 harness 扩展才能进 `instances.json`;否则降级到可执行的最近邻取值
   (如 PACED→CONT)并在实例注释中标注降级原因。

## 5. 序列化为 instance JSON

| 三维 | instance 字段 |
|------|---------------|
| D1 pattern | `execution_mode` + `stream_count` + `repeat_count`(+ 扩展 `dispatch`) |
| D2 算子对象 | `operators`(路径列表;O-CUSTOM 扩展 `custom_op`)+ `operator_config` |
| D3 输入规格 | `input_configs`(shape/dtype/distribution,每输入一条) |
| 观测绑定 | `observe_metrics`(来源原则的 `observable` 字段;harness `--monitor` 逐实例记录 `load_metrics`,Phase 3 §3.2.5 做期望 vs 实测判定) |

每个 `inst(...)` 必须带 `# P-NNN / T-<D1>-<D2>-<D3>` 注释,保持追溯链:

```
knowledge_base/<doc> → F-XXX-NNN 事实 → P-NNN 原则
  → D1×D2×D3 取值 → inst(...) → instance_id
  → results.jsonl → 实验证实/证伪回写原则 status
```
