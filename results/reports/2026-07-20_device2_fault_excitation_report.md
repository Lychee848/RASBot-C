# device2 故障激发用例分析报告

**报告日期:** 2026-07-20
**机器:** `910B2C-SN1023C5679692-dev2`(Ascend 910B2C,板卡 SN `1023C5679692`,故障卡 **device2**)
**健康对照:** device0(SN `1023C5679668`,全程 0%)
**软件栈:** torch 2.1.0+cpu / torch_npu 2.1.0.post12 / ascend-toolkit 8.1.T107
**会话:** `20260716_360e8534`(R1–R4,无人值守 autopilot ON)
**目标:** 复现 device2 的 Pattern 5 故障(cumsum Surface B,此前休眠约 5 个会话),并基于根因设计/验证新的激发算子。

---

## 一、摘要(Executive Summary)

- ✅ **故障成功复现并定位**:经过约 5 个会话的休眠后,device2 的 Pattern 5 静默计算错误在本会话**强活跃复现**。累计 **375/10100 = 3.71% 设备相关不一致**(control 全程 0/10100)。
- ✅ **根因锁定**:故障是**一个边缘的 bf16 ADD-累加器 lane**(输出 tile 中 col ≡ 13 mod 16 的物理槽位),间歇性吐出错 partial-sum(~O(2) 量级)。
- ✅ **找到 3 类激发用例**:`cumsum`(VECTOR scan)、`matmul`、`bmm`(CUBE K-归约)。
- ✅ **泛化成功 1 例**:R3 中 `bmm` 触发(signature 与 cumsum/matmul 完全一致)→ 把 CUBE 故障面从 matmul 推广到批 matmul。
- ❌ **泛化被证伪 3 例**:R4 中 `conv2d`/`conv_transpose2d`/`matvec` **不触发** → 反向**收窄**了机理:故障是 **kernel/datapath 专属**(matmul-GEMM + cumsum-scan),不是所有 CUBE K-归约共享。

---

## 二、实验总览(R1–R4)

| 轮 | 主题 | device2 运行 | device-specific | control |
|----|------|-------------|-----------------|---------|
| R1 | cumsum 复现电池(8 用例:canonical + sparse + 正/负对照) | 2700 | **159 (5.89%)** | 0 |
| R2 | canonical detector × 3 独立进程复确认 | 1500 | **81 (5.40%)** | 0 |
| R3 | 机理验证 + bmm 泛化(10 用例) | 3400 | **74 (2.18%)** | 0 |
| R4 | CUBE 泛化测试:conv / matvec(7 用例) | 2500 | **61 (2.44%)** | 0 |
| **合计** | | **10100** | **375 (3.71%)** | **0** |

---

## 三、找到的激发用例(会触发的算子 + 配置)

### 1. cumsum —— VECTOR scan 累加(复现率 ~5%,最稳定的检测器)

| 配置 | device2 | control |
|------|---------|---------|
| `cumsum [16384,8192] bf16 dim=1 uniform` @400 | **4.00%** (16/400) | 0 |
| `cumsum [32768,8192] bf16 dim=1 uniform` @300 | **7.33%** (22/300) | 0 |
| `cumsum [16384,8192] bf16 dim=1` 3 独立进程 @500 | **6.2% / 5.6% / 4.4%**(3/3 进程触发) | 0 |

**Signature**:坏点列 **col ≡ 13 mod 16 = 100%**(1060/1060 采样位置);量级 **O(1–2)**(mean max_abs ~1.94–2.05);稀疏+钉死(11–205 元素 / 134M);行带 ~0.5×M(进程内稳定)。

### 2. matmul —— CUBE K-归约(突发 ~1.8%,稀疏放大 ~13%)

| 配置 | device2 | control |
|------|---------|---------|
| `matmul [8192,16384]×[16384,8192] bf16` dense(突发型) | ~1.8%(历史,19 进程中 1) | 0 |
| `matmul longK sparse_uniform zf=0.05` @400 | **9.75–13.25%** | 0 |

**Signature**:坏列 col ≡ 13 mod 16,列跨进程漂移;量级 O(2);**稀疏输入放大 ~7–10× 且每个进程都触发**(dense 则突发不稳)。

### 3. bmm —— CUBE K-归约泛化(R3 新发现,4.33%)

| 配置 | device2 | control |
|------|---------|---------|
| `bmm [4,8192,16384]×[4,16384,8192] bf16` @300 | **4.33%** (13/300) | 0 |

**Signature**:**col ≡ 13 mod 16 = 130/130 = 100%**;量级 O(2)(mean 1.90);稀疏+钉死+批内行带 —— **与 cumsum/matmul 完全同一个 lane**。

> 紧耦合最小复现脚本下 bmm 可达 ~100%(设备上比较、无 D2H 间隙 → 压力更高)。

---

## 四、为什么这些用例能激发故障?(根因机理)

### 根因:一个边缘的 bf16 ADD-累加器 lane

NPU 把输出按 **16 宽 tile** 排布,每个 tile 有 16 个并行累加槽位(编号 0–15)。**第 13 号槽位是"边缘"的**——间歇性算错一次 partial-sum(~偏差 2)。

凡是经过这个 13 号槽位的累加,都可能出错 → 所以坏点 100% 钉在 **col ≡ 13 mod 16**(13, 29, 45, 109, 141, 205…)。

### 触发必须同时满足 4 个条件

| 条件 | 说明 | 反例(违反则 0%) |
|------|------|------------------|
| **① bf16 datapath** | 只有 bf16 累加器路由经过该槽位 | fp32 = 0%(更宽累加器绕开)、fp16 = 0% |
| **② ADD-累加** | 必须是写"逐输出元素 partial-sum"的累加(scan 或 K-归约) | sum/prod(标量)= 0%、add elementwise(不累加)= 0%、cummax/cummin/cumprod(非加)= 0% |
| **③ 行数 M ≥ ~16384** | 张量要大到能覆盖到 ~0.5×M 处的故障 tile-block-row | cumsum [8192,32768] = 0%(M=8192 < 阈值,即使扫描轴很长) |
| **④ 足够的累加步数** | 步数 = 彩票张数,越多命中率越高 | 单 dense matmul 突发(~1/19 进程);bmm 4 批 → 4× 步数 → 稳定触发 |

### 两条 datapath 命中同一个 lane

| 算子 | 到达 col≡13 的路径 | 累加方式 |
|------|-------------------|----------|
| **cumsum** | **VECTOR** scan-add(每列 running sum 横向步进) | 加法累加 |
| **matmul / bmm** | **CUBE** matmul-GEMM K-归约(每元素 = K 个乘积求和) | 乘加累加 |

> **关键澄清:不是"压力过大/过热"。** 同样的大 shape,换成 fp32 / dim=0 / sum / cumprod 全部归零 → 证明故障是"特定 datapath 上的特定槽位",大 shape 只是**概率放大器**(更多累加步 → 更多命中机会),不是压力阈值。

---

## 五、泛化用例探索(R3 成功 + R4 证伪 → 机理收窄)

### R3:bmm 泛化成功 ✅

假设:"CUBE K-归约都能触发"。`bmm` 验证通过:4.33% 触发,col≡13 100%,signature 与 matmul 完全一致 → CUBE 故障面从 matmul 推广到**批 matmul**。

同时 5 个负对照(cummax/cummin/cumprod/add/sum)全 0% → 锁死"ADD 累加路径专属"。
并解决了一个历史 open question:**行阈值**——cumsum [8192,32768]=0% 证明由行数 M(≥16384)门控,非扫描轴长度。

### R4:conv / matvec 泛化被证伪 ❌(高价值负结果)

假设:"任何 bf16 CUBE K-归约都能触发"。测试 conv2d / conv_transpose2d / matvec **全部 0%**,而同轮正对照正常触发(cumsum 5.25%、matmul-sparse 10%)。

**关键推理**:conv2d 输出 `[64,512,54,54]` **确实写了 col≡13 mod 16 的输出位置**(W 维上的 13/29/45),写次数和 matmul 相当 —— 但 conv 干净、matmul 触发 10%。

⇒ **故障不在"输出位置/共享输出 buffer",而在 matmul-GEMM kernel 内部的 partial-sum 累加器**(以及 cumsum-scan 的累加器)。conv 用自己的累加器(im2col/winograd 路径)→ 干净;matvec/GEMV 用另一个 kernel(且 1D 输出无二维列 tile)→ 干净。

### 机理收窄(R3+R4 后的精确版)

| | 会触发 | 不触发 |
|---|--------|--------|
| **算子** | cumsum、matmul、bmm | conv2d、conv_transpose2d、matvec、add/mul、sum/mean、cummax/cummin/cumprod |
| **共性** | 走 **matmul-GEMM** 或 **cumsum-scan** kernel,写二维输出 tile,col≡13 lane | 用**别的累加器/kernel** |

→ 故障是 **kernel/datapath 专属**(matmul-GEMM + cumsum-scan 两条 lane,都在 col≡13),**不是所有 CUBE K-归约共享一个资源**。这把"一个共享物理资源 vs kernel 专属 lane"的 open question,推向了 **kernel 专属** 的答案。

> **排除项**:`logcumsumexp`(NPU CPU fallback,测不了)、`einsum`(位置参数,harness 表达不了)—— 已记入知识库,避免后人重踩。

---

## 六、负对照(特异性,锁机理)

即使故障活跃期,以下同 shape 配置**全部 0%**(device2 与 control 都 0),从不同角度锁死机理:

| 负对照 | 配置 | 证明 |
|--------|------|------|
| `cumsum fp32 dim=1` | [16384,8192] | bf16 专属(精度掩蔽) |
| `cumsum bf16 dim=0` | [16384,8192] | 扫描轴/kernel 专属 |
| `sum / prod` | [16384,8192] | 累加必需(标量归约不写 tile lane) |
| `cummax / cummin` | [16384,8192] dim=1 | ADD 专属(非加 scan) |
| `cumprod` | [16384,8192] dim=1 | ADD 专属(乘法 scan) |
| `add / mul` elementwise | [16384,8192] | 累加必需(不累加) |
| `mean` | [16384,8192] dim=1 | 标量归约 |
| `conv2d / convT2d / matvec` | 见 R4 | kernel 专属(非 GEMM/scan) |

---

## 七、结论

1. **device2 Pattern 5 故障在本会话强活跃复现**,cumsum/matmul/bmm 三类算子稳定触发,control 全程 0%。
2. **根因**:边缘 bf16 ADD-累加器 lane(col≡13 mod16),间歇 partial-sum 错(O(2))。
3. **激发条件四要素**:bf16 + ADD-累加 + 行数 M≥16384 + 足够累加步数。
4. **泛化边界**:bmm(批 matmul)成功泛化;conv/matvec 不触发 → 机理是 **matmul-GEMM + cumsum-scan kernel 专属**,不是通用 CUBE K-归约。
5. **故障间歇/休眠型**:历史曾休眠 5 个会话;一次 0% 不代表"修好",判健康需多次独立进程 + 对照卡。

---

## 八、复现方法

最小终端复现脚本(独立可运行,带 `--device` 参数):

```bash
cd /data02/zhang.sdc/sdc_agent
python .claude/skills/npu-pressure-test/repro/repro_cumsum.py --device 2   # 坏卡,预期 ~5%
python .claude/skills/npu-pressure-test/repro/repro_bmm.py   --device 2   # 坏卡,预期 ~30%+(紧耦合)
python .claude/skills/npu-pressure-test/repro/repro_bmm.py   --device 0   # 健康卡对照,预期 0%
```

---

## 九、附录:每轮逐用例数据

### R1(cumsum 复现电池,8 用例 × 2700 reps/卡)
| 用例 | dim | 初始化 | zf | dev2 | ctl | 率 |
|------|-----|--------|----|------|-----|----|
| cumsum [16384,8192] bf16 | 1 | uniform | – | 16 | 0 | 4.00% |
| cumsum [32768,8192] bf16 | 1 | uniform | – | 22 | 0 | 7.33% |
| cumsum [16384,8192] bf16 | 1 | sparse | 0.05 | 20 | 0 | 5.00% |
| cumsum [32768,8192] bf16 | 1 | sparse | 0.05 | 18 | 0 | 6.00% |
| cumsum [16384,8192] bf16 | 1 | sparse | 0.10 | 30 | 0 | 7.50% |
| matmul longK(POSCTRL) | – | sparse | 0.05 | 53 | 0 | 13.25% |
| cumsum [16384,8192] fp32(NEG) | 1 | uniform | – | 0 | 0 | 0% |
| cumsum [16384,8192] bf16 dim=0(NEG) | 0 | uniform | – | 0 | 0 | 0% |

### R3(机理验证 + 泛化,10 用例 × 3400 reps)
| 用例 | dev2 | ctl | 率 | 预测/结论 |
|------|------|-----|----|-----------|
| cummax [16384,8192] bf16 d1 | 0 | 0 | 0% | 🟢 控制项 ✅ |
| cummin | 0 | 0 | 0% | 🟢 ✅ |
| cumprod | 0 | 0 | 0% | 🟢 ✅ |
| add elementwise | 0 | 0 | 0% | 🟢 ✅ |
| sum d1 | 0 | 0 | 0% | 🟢 ✅ |
| **bmm [4,8192,16384]×[4,16384,8192]** | 13 | 0 | **4.33%** | 🔴 **泛化成功** ✅ |
| addmm longK+bias | 0 | 0 | 0% | 单批 dense 突发 |
| cumsum [8192,32768] d1 长扫描 | 0 | 0 | 0% | M=8192<阈值 |
| cumsum [16384,8192] d1(POS) | 22 | 0 | 5.50% | 🔴 ✅ |
| matmul longK sparse(POS) | 39 | 0 | 9.75% | 🔴 ✅ |

### R4(CUBE 泛化测试,7 用例 × 2500 reps)
| 用例 | dev2 | ctl | 率 | 预测/结论 |
|------|------|-----|----|-----------|
| conv2d [64,512,56,56]×[512,512,3,3] | 0 | 0 | 0% | 🔴→❌ 泛化证伪 |
| conv_transpose2d | 0 | 0 | 0% | 🔴→❌ |
| matvec matmul [16384,16384]×[16384] | 0 | 0 | 0% | 🔴→❌ |
| mul elementwise(CTRL) | 0 | 0 | 0% | 🟢 ✅ |
| mean d1(CTRL) | 0 | 0 | 0% | 🟢 ✅ |
| cumsum [16384,8192] d1(POS) | 21 | 0 | 5.25% | 🔴 ✅ |
| matmul longK sparse(POS) | 40 | 0 | 10.00% | 🔴 ✅ |

---

*详细原始数据见 `results/910B2C-SN1023C5679692-dev2/session_20260716_360e8534/round_001..004/`(每轮 instances.json / results.jsonl / per_case_report.md / findings.md);蒸馏后的全局知识见 `references/global_fault_patterns.md`(Pattern 5)与 `global_history/operator_error_rates.json`。*
