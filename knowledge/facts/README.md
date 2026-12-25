# knowledge/facts/ — K.1 事实提取产物(客观事实卡)

由 **fact-extractor 子代理**从 `knowledge_base/` 的原始文档中提取,按
`<category>/<doc-slug>.md` 一文档一文件存放,外加汇总索引 `FACT_INDEX.md`。

**本目录由流水线生成,不手工编辑。** 文档变更(sha256 变化)后对应事实卡由 K.1 重提覆盖。

## 铁律:只写客观事实,不涉及用例设计

事实卡描述的是**文档中陈述的物理/架构/行为事实**——它"是什么",不是"所以该测什么"。
凡出现"因此应设计…用例"、"建议测试…"字样的条目,一律属于 K.2 的职责,必须剔除。

## 事实卡格式(每条事实一节)

```markdown
---
doc: knowledge_base/papers/voltage-noise.pdf   # 来源文档(相对 skill 根)
doc_sha256: <inventory 中的哈希>                # 溯源 + 变更检测
category: papers
extracted_at: 2026-08-31
---

## F-PAP-001 · <一句话事实标题>
- **statement**: 客观陈述,机制层面。例:"负载电流瞬变(di/dt)通过供电网络的
  L·di/dt 与 IR drop 使核心等效电压(Vmin)瞬时下降;下降幅度与电流变化率正相关。"
- **conditions**: 事实成立的前提/边界(负载模式、频率、温度范围、工艺角…)
- **quantitative**: 文档给出的定量数据(数值、比例、公式);无则写 "—"
- **example**: 文档中的具体例子(若有)。例:"全核同步启停时实测 droop 达 12% Vdd"
- **source**: 页码/章节(如 "p.4, §3.2"),必须可回溯
- **evidence**: measured(实测)| analytical(理论推导)| claimed(厂商/作者声明)
- **relevance**: power-integrity | clock | memory-hierarchy | interconnect |
  thermal | compute-datapath | reliability | other
```

## 编号与索引

- 事实 ID:`F-<类别前缀>-NNN`,类别前缀:papers→PAP, design_docs→DES,
  hardware_specs→SPEC, field_reports→FLD;新类别取 ≤4 字母大写前缀。
  同一文档内 NNN 从 001 顺序编号。
- `FACT_INDEX.md` 由 K.1 收尾时重建:按 relevance 分组的倒排索引
  (relevance → [事实 ID + 一句话标题]),供 K.2 快速检索,不复制正文。
- 提取宁可遗漏也不编造:`statement` 必须是文档实际陈述或可直接推出;
  文档间相互矛盾的事实**都保留**,在 `statement` 末尾注 "(conflicts with F-XXX-NNN)"。
