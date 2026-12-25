# knowledge/principles/ — K.2 用例设计原则产物

由 Claude(编排层,可委派子代理)从 `knowledge/facts/` 的客观事实**推导**出的
用例设计原则。原则回答的是"该造什么样的压力",还不是具体用例(具体用例是 K.3)。

**本目录由流水线生成,不手工编辑。** 事实卡更新后,引用该事实的原则需重新评审。

## 铁律:每条原则必须可追溯到事实

原则 = 从事实出发的**机制链推理**。不允许凭空原则;每条原则的 `derived_from`
必须列出至少一个事实 ID。多个事实可汇聚成一条原则;一条事实也可支撑多条原则。

## 原则卡格式(`PRINCIPLES.md` 单文件,每条原则一节)

```markdown
## P-001 · <原则名,如"最大化电压骤降(voltage droop)">
- **derived_from**: [F-PAP-001, F-SPEC-003]     # 支撑事实,必填
- **mechanism_chain**: 事实 → 失效路径的因果链。例:"业务电流瞬变(di/dt)→
  供电网络 L·di/dt + IR drop → 核心等效电压 Vmin 瞬时下降 → 时序裕量收缩 →
  静默计算错误概率上升"
- **design_principle**: 用例应最大化/激发什么物理量或状态。例:"最大化负载电流的
  变化率与幅度:业务 on/off 切换、多流任务同频率启停、空闲→满负载阶跃"
- **case_family_hints**: 适用的用例族标签,对应 references/case_templates.md
  的模板族(如 load_toggle, multi_stream_sync_start_stop, power_ramp)
- **target_hw**: 该原则主要施压的硬件单元(CUBE/VECTOR/SCALAR/MTE/L1/L2/power-grid…)
- **observable**: **可观测指标绑定(必填)** — 该原则的用例执行时应可观测到的
  物理量变化,取自 npu-smi 监控集(`aicore`/`aivector`/`power`/`temp`/`hbm_bw`,
  由 `npu_smi_monitor.py` 采样,harness `--monitor` 逐实例记录 `load_metrics`):
  ```yaml
  observable:
    metric: power            # 主观测指标(可多个,逐一列出预期)
    expected: "满载段 mean ≥ 空载基线 +X W;on/off 切换段呈方波"   # 预期方向/幅度
    baseline: "同卡空载 30s 均值"                                # 基线定义
    sampling: "per-instance load_metrics.mean/max vs baseline"
  ```
  判定用途:K.3 设计的每个用例把该字段带入实例的 `observe_metrics`,Phase 3 的
  两层判定(§3.2.5)据此区分"机制未实现"与"机制已实现但阈值未到"。
- **measurable_proxy**: 故障层面的观测指标(错误率随切换频率/并发流数的变化…)
- **confidence**: high(多事实+实测支撑)| medium | low(单一 claimed 来源)
- **status**: active | deprecated(原因)— 被实验证伪的原则保留并标记,不删除
```

## 与实验结果的双向关系

原则是**假设**;每轮压测结束按 §3.2.5 的三类信号回写(追加 `evidence_log` 条目):

1. **故障激发(fault-fired)**:用例激发 device-specific 故障 → 原则证实,
   confidence 提升;记录激环境、错误率、最小激发用例(若已提炼)。
2. **机制证实但未激发(mechanism-validated)**:未激发故障,但 `observable`
   指标按预期变化(如目标是拉高温度的用例确实拉高了 temp)→ **正向信号**:
   机制链在硬件上成立,只是故障阈值未到。confidence 小幅提升,记录已达成的
   指标水平(如 "temp +18°C @ 0% fault");后续轮次应沿该机制继续加压而非放弃。
3. **机制未实现(mechanism-flat)**:指标也无预期变化 → 机制链未在硬件上实现,
   该组 D1/D2/D3 取值无效;降 confidence,记录无效取值, redesign 或 deprecate。

证伪记录回写 `references/global_fault_patterns.md` 的 negative_cases,
与既有"先验非教条"规则(§0.3)一致:原则同样受环境漂移影响。
`PRINCIPLES.md` 头部维护一张速览表:P-ID | 原则名 | target_hw | confidence |
status,供 Phase 1.1 / 4b-seed 快速选用。
