# NPU 故障卡 device2 压测分析报告

**日期** 2026-11-18 · **故障编号** Pattern 5 · **数据基础** 2026-06-25~11-16 共 20 个压测会话、>30 万次算子调用

---

## 0. 软硬件环境

### 硬件

| 项 | 值 |
|---|---|
| 机型 | 华为 16 卡训练服务器，单板 1 芯 |
| 故障卡 | **Ascend 910B2C,device2**;板型 IT21HMDB02-B2;SN `1023C5679692`;PCIe `0000:71:01.0`;HBM 64GB |
| 健康对照 | device0(SN `1023C5679668`)、device4、device8 —— 全部实验中 0 误报 |
| 系统 | Debian 11 (bullseye),kernel 5.10.135.bsk.6-amd64 |

### 软件

| 项 | 当前环境(2026-11 实测) | 实验期历史栈 |
|---|---|---|
| CANN | ascend-toolkit **8.3.T107**(8.3.0.1.200) | 8.1.T107(2026-06~08 会话) |
| 驱动 / 固件 | 25.5.0 / 7.7.0.3.220 | — |
| torch / torch_npu | 2.6.0+cpu / 2.6.0.post3.dev20251215 | 2.1.0+cpu / 2.1.0.post12(早期);**2.5.1**(2026-09~11) |

**版本坑:** torch_npu ≥2.5.1 的 `aclnnCumsum` 只接受 `dim=-1`(字面 `dim=1` 报错,语义等价已验证);`torch.rand/randint(device='npu')` 会挂死,**RNG 一律 CPU 侧生成再 `.to(device)`**。故障激发率随环境/会话漂移(§5),换栈后须重验。

---

## 1. 结论速览

- **故障本质:** device2 存在一个时序边缘(marginal)的 **bf16 加法累加器 lane**,钉在输出 tile **col ≡ 13 (mod 16)** 槽位。数据相关刺激越过其 setup 裕量时,吐出 O(1–2) 的错误 partial-sum —— 静默计算错误(SDC),非性能问题。
- **两条触发路径(同一 lane,不同刺激模式):**
  - **Surface A(CUBE/GEMM 类):** matmul 系 K 归约。触发载体是**精确零**,且必须落在 **B 操作数 × 输出列 j≡13 mod16 × 累加步 k≡2 mod16**。稠密输入**永不触发**(0/8000 实测)。
  - **Surface B(VECTOR/cumsum):** bf16 列轴扫描累加。触发载体是**指数跨度带来的对齐移位**。**行数 ≥14336** 为硬门槛。
- **最小用例(一行):** `torch.cumsum(torch.ones(14336,2048, device='npu:2', dtype=torch.bfloat16), dim=-1)` 对首跑 bit-exact 比对,~2.7%/call,500 reps ≈ 13 次命中。
- **最强单发:** matmul 高斯基底 + 256 个定向零(B、j≡13、k≡2)→ **~85%/call**;单零即可触发(1.0%/call)。
- **实测证伪、勿再试:** 升功耗、拉带宽、di/dt 脉冲、频率扫掠、邻居卡负载、升温、稠密高汉明距离输入、结构化/周期置零、fp32/fp16、npu-smi/msprof 计数器旁路监测。
- **判定纪律:** 故障会**整会话休眠**(曾连睡 5 会话)且**会话内分钟级闪烁**;单次 0% ≠ 健康。必须 ≥3 独立进程 + 健康卡对照 + 已知配方**前后书挡门控** + 错误位置验 col≡13 签名。

---

## 2. 根因模型

NPU 输出按 **16 宽 tile** 排布,每 tile 16 个并行累加槽位。device2 的 **13 号槽位 setup 裕量趋零**;延迟长尾(对齐移位毛刺 × 进位链 × 邻 lane 翻转 × 供电波动的联合事件)越界即出错一拍。此模型解释全部签名:

| 签名 | 观测 | 含义 |
|---|---|---|
| 错误列 | **col ≡13 mod16 = 100%**(数万采样点,跨会话/进程/算子不变) | 钉死的物理 lane |
| 幅值 | **O(1–2)** bf16 partial-sum 量级;非 1-ULP、非 NaN | 丢/重一个乘积项或进位 |
| 稀疏度 | 每事件 11–205 坏点 / 1.34 亿元素(~1e-6) | 稀疏+钉死 = 固定硬件地址 |
| 行带 | ~0.5×M;会话内稳定,跨会话漂移(见过 0.417×/0.875×/0.5×M) | launch 布局决定命中哪个 tile-block-row |
| lane-pin | 单进程可随机进入次次必中(100%)状态 | 单进程读数不可信 |

**两条 Surface 对照:**

| | Surface A — GEMM 类(CUBE) | Surface B — cumsum(VECTOR) |
|---|---|---|
| 算子 | matmul / mm / addmm / linear / einsum / **bmm** / **gmm** | **仅 cumsum**(cummax/cummin/sum/prod/add/mean 全 0) |
| 触发载体 | **精确零编码**:±0.0 同等触发;一切非零(直至最小 denormal 2⁻¹³³)= 0% —— 边界锐利到 1 ULP 的"零特殊路径" | **指数跨度的对齐移位**:sign×10^U(−9,9) 最强;纯 {±1} 对消反抑制;量级 ×2^k 无影响 |
| 稀疏必需? | **是**(稠密 0/8000,加 SDMA 也 0) | 否(稠密 uniform ~5%/call) |
| 位置门控 | **B(非 A)× j≡13 mod16 × k≡2 mod16,三层必要且充分**(补空间全实测 0%,CI 上界 ≤0.38%);k 族内偏移 2/18→100%、34→76%、50→29% | **M ≥14336** 锐利跳变(12288=0/1200,14336=9.6%);扫描轴=最后一维 |
| 背景流放大 | **无效**(cube 1.06×、SDMA 1.01×,真零) | 有效,仅限真 SDMA 引擎(§4) |
| 每调用天花板 | 会话内 ~28–29%,背景只能推向它、不能突破 | 同左 |

**kernel 专属性:** 故障在 matmul-GEMM 与 cumsum-scan kernel **内部的 partial-sum 累加器**,不在输出位置/共享 buffer。证据:conv2d 等量写 col≡13 位置却 0%;conv_transpose2d/matvec 0%;**baddbmm 与 bmm 数学等价、同 shape 却 0%**(P≈1e-10 真零)vs bmm 6.3%;**fp32 GEMM 无此路径**(0/500 稠密 + 0/300 定向零,同过程 bf16 正对照 13%,P≈1e-18)。
> 泛化含义:决定暴露的是**具体 kernel 而非算子名**;移植检测器时须用 msprof 核对 kernel 身份。

---

## 3. 最小压测用例(可直接复制)

### 3.1 绝对最小 —— 一行,无 RNG

```python
import torch, torch_npu
torch.npu.set_device(2)
x = torch.ones(14336, 2048, device='npu:2', dtype=torch.bfloat16)
g = torch.cumsum(x, dim=-1)                    # golden = 首跑
hits = sum(torch.any(g != torch.cumsum(x, dim=-1)).item() for _ in range(500))
print(f"{hits}/500")   # 活跃期 ~2.7%/call ≈ 13 次;健康卡恒 0
```

cumsum(ones) 是纯阶梯:唯一刺激是累加和与常数 1 间增长的指数差(纯对齐移位)—— 移位机理最干净的隔离证明。期望错误全落 `col%16==13`,幅值 ≈2.0。行数 14336 是结构门槛,列 2048 已够(56MB / 2.6ms/call)。

### 3.2 吞吐最优(筛选)

`cumsum [14336,2048] bf16 dim=-1,uniform` → ~6%/call @2.6ms ≈ 23 命中/秒;100 reps ≈ 6 次期望命中。

### 3.3 单发概率最高(go/no-go)

**Surface B**(2026-08-31 验证,两放大器独立可乘):

```python
g = torch.Generator().manual_seed(0)           # CPU 侧 RNG
u = torch.rand(14336, 8192, generator=g) * 18 - 9
s = torch.where(torch.rand(14336, 8192, generator=g) < 0.5, -1.0, 1.0)
x = (s * torch.pow(10.0, u)).to(device='npu:2', dtype=torch.bfloat16)
# cumsum dim=-1 + 后台持续真 SDMA(aclrtMemcpyAsync, 64MB)→ 15.7%/call
# 大 shape [16384,8192] 同配方 17.1%/call;个别会话饱和 100%
```

20 reps 即 P(≥1 命中)≈96.7%。

**Surface A**(2026-11-03/11 验证,当前最强):`[8192,16384]×[16384,8192] bf16` 高斯基底 + B 中 N 个定向零(列 j≡13 mod16、行 k≡2 mod16):**N=16 → 25.8%;N=256 → 85.2%**;N=4096 → 73.8%(峰值在 c256 附近);**单零(列 j=13、k≡2 mod64)→ 1.0%/call**,为已知最小触发(输入的 1.5e-6%)。harness 的 `normal_fixed_zeros` 分布(`col_mod=16,col_res=13,row_mod=16,row_res=2,zero_count=N`,seed 固定保 golden 确定性)直接生成。

**bmm 变体:** 最优配方是 **A 稠密 × B 稀疏 zf=0.05 = 6.3%**(matmul 是双侧稀疏;bmm 的 A 侧置零 = 0%)。**勿照抄 matmul 配方。**

### 3.4 现成脚本

```bash
cd /data02/zhang.sdc/sdc_agent
python .claude/skills/npu-pressure-test/repro/repro_cumsum.py --device 2   # ~5%
python .claude/skills/npu-pressure-test/repro/repro_bmm.py   --device 2   # 紧耦合更高
python .claude/skills/npu-pressure-test/repro/repro_cumsum.py --device 0   # 健康对照 = 0%
```

harness 批跑:`python .claude/skills/npu-pressure-test/scripts/operator_harness.py -i instances.json -o results.jsonl -m <machine> -d 2 --monitor`

---

## 4. 关键设计要素与负对照

### 4.1 必要条件(违反任一条 = 0%)

**共有:** ① **bf16**(fp32/fp16 = 0%,GEMM 侧已证 fp32 无此路径);② **对的 kernel**(GEMM 家族或 cumsum-scan;conv 系、GEMV、baddbmm、非加累加算子全 0%);③ **足够累加步数**(步数=彩票张数:bmm 4 批稳定触发,单批 addmm 靠突发)。

**Surface A 附加:** ④ **精确零落在 B × j≡13 × k≡2**;随机零洞窗口 **0.5–5%**(等距/周期/共享掩码同剂量 = 0%;≥10% 也 0%,窗口随 K 漂移)。

**Surface B 附加:** ⑤ **M ≥14336**(M=8192 配 32768 长扫描轴也 0%);⑥ **dim=-1**(dim=0 = 0%);⑦ 输入**指数多样性**决定率:mixed±9 ≈10% > signed uniform 7.8% > unsigned 4.3% > rand 3.7% > ones 2.7% > zeros 0%。

### 4.2 已证负对照(勿重跑)

| 负对照 | 结论 |
|---|---|
| fp32 / fp16 同 shape 同配方 | dtype 门控 |
| cumsum dim=0 | 扫描轴专属 |
| sum / prod / mean / add / mul 同 shape | 必须"逐输出位累加" |
| cummax / cummin | 非加 scan 不走该 lane |
| cumprod | 0/2300,但测于休眠窗,**弱负**,待活跃期复测 |
| conv2d / conv_transpose2d / matvec / baddbmm | kernel 专属 |
| A 操作数置零(任意剂量/位置) | B 侧专属 |
| 冷列 / 奇数 k / k∉{2,18,34,50} mod64 | 位置三层门控 |
| −0.0 vs +0.0;2⁻¹³³ 等非零填充 | 符号不敏感;零路径边界锐利到 1 ULP |
| 等距置零 / 单 k 位轮换 / 全行共享冻结伪随机掩码(周期 1021) | 规律性即惰性 |
| 稠密 + 最大汉明距离设计(HD 阶梯、指数交替 dE=20/50) | 0/16500,功耗最高臂也 0% |
| 对消压力 A=[A1,−A1]×[B1;B1](最大重归一化) | 0/500,累加器侧对消不传染 Surface A |
| [12288,2048](行欠一档) | 0/1200,混合输入也救不回 |

### 4.3 签名核对

新用例激发后先验:**坏点 100% col≡13 mod16 + 幅值 O(1–5) + 稀疏钉死**。缺一即先怀疑伪影(§5.2)。

---

## 5. 放大器、间歇性与真伪判别

### 5.1 放大器:唯一有效的是真 SDMA 引擎流量(仅 Surface B)

- **引擎专属:** 仅真 SDMA 流量(`aclrtMemcpyAsync`,NPUBurn `sdma_burst` 移植版)有效;torch D2D `copy_` 降为 AIV `TensorMoveAiCore` kernel,**不放大**(1.04–1.17×,z=−17/−20);等带宽 vector(0.93×)、290W cube(1.12×)同无效。
- **剂量单调饱和:** buffer 2MB→256MB = 1.69×→3.02×→3.44×→3.69×;L2 窗口假说被否。
- **工作集门控 + 会话相关:** 08-31 大 shape 2.18×、小 shape 1.06–1.34×;11-09 小检测器 +64MB 反达 3.09×(最低功耗臂)。**倍数是环境先验,用前当会话重测。**
- **乘数非唤醒源:** 基础率 0 时 ×任何倍数仍 0。
- **代理观测量:** SDMA 下检测器 kernel **Duration 拉伸 2.86×**(仅 SDMA 臂);L2 victim 反相关;**npu-smi 计数器全无预测力**。

### 5.2 实测证伪的"加压"手段

升功耗(253→275W,无剂量响应,反相关)· HBM 带宽争抢(检测器自身已饱和 HBM 98%)· di/dt 脉冲(间歇 SDMA 1.23× < 连续 1.67×)· 频率方波 T=2ms–2s 无共振 · DVFS(钉死 1800MHz)· 邻居卡 0–14 卡 × CUBE/MTE/MIX(ON/OFF=1.00×,22 万次调用)· 温度 +9°C(≤0.3pp)· multi_stream 并发(伪影发生器)。
> **结论:共享服务器压测无需清场;该故障吃"数据模式"不吃"负载"。**

### 5.3 间歇性与判定纪律

1. **整会话休眠:** 曾 0/2300(P≈1e-50 真休眠);换 docker 环境后触发面整体迁移(历史负例变正例)。**记录的率是环境先验;新环境活体重验,勿丢历史用例。**
2. **会话内分钟级闪烁:** 9/9 进程活跃 → 6 进程休眠 → 100% lane-pin 回归。**门控必须前后书挡**,后置单 0 无法区分"臂无效"与"窗口关闭"。
3. **进程级 lane-pin:** 两 Surface 均有单进程 100% 钉死。**臂间比较必须 ≥3 独立进程。**
4. **两 Surface 独立门控:** matmul 活跃的进程 cumsum 可 0/2300(4 次确认)。**各用各的门控,不互代。**
5. **golden 腐蚀(2026-10-19):** 高激发率下首跑自身可错(~55%/call),污染全部比对。harness 已加 `verify_golden`(连续两次 bit 一致才采纳;`golden_tries` 是侧信道:dev2 4–12 vs 健康卡 2)。自证判据:真故障 bad-count 分布多样(实测 1051 种),坏 golden 钉死单一 bad-count。
6. **单次 0% 不能翻案** —— 判健康 = 多会话 × 多进程 × 书挡在位 的全阴。

### 5.4 真伪故障判别(假阳性模式库)

| 伪影 | 表象 | 规避 |
|---|---|---|
| P0:≥5 路 CUBE 并发 | matmul ~99.5% 不一致,健康卡同假 | cube 并发 ≤2;跨卡验证 |
| P1:幂迭代 `matmul(cur,cur.t())` | 6 步 bf16 NaN 爆炸,全卡 100% | 每轮从固定输入重算 |
| P2:signed 输入喂 sqrt/log | NaN 位型非确定,~50% 假不一致 | 域受限算子喂非负输入 |
| P3:multi_stream + normal 输入 | 双卡同假 100%;uniform 干净 | 多流一律 uniform |
| P7:multi_stream + SDMA | 全张量不一致且**按卡抽签**(同实例好卡 100%、坏卡 0% 均出现过) | 禁用该模式做 bit-exact;改单流+后台 stressor |
| golden 腐蚀 | 所有事件同一 bad-count 尖峰 | verify_golden + bad-count 多样性 |

**真故障指纹:位置钉死 + 稀疏(~1e-6)+ 幅值 O(1–5)≈ 单 partial-sum + 时间随机 + ≥1 健康卡同配置全阴。**

---

## 6. 对其他故障卡的泛化设计启示

20 个会话最大的产出不是本卡配方,而是可迁移方法论(全文见 `references/random_stimulus_design_principles.md`):

- **P1 先锁门控域,再谈数值。** GEMM 类旋钮 = 随机/定向**零洞**;扫描类 = **随机指数抽取**。值分布设计(HD、指数极值、交替模式)在稠密域一律无效 —— 新卡先从"数据模式类别"入手。
- **P2 最大熵放置,lane 间独立。** 逐元素独立伯努利,或每行独立的冻结伪随机(PRROW 42.3% > 真随机 26%,确定性设计可复现并超过 RNG)。**绝不共享掩码、绝不周期化** —— 锁步相干 = 稳态 = 惰性;边缘单元只吃不可预测的局部时间线。
- **P3 密度开窗扫描。** 窗口非单调且随 shape 漂移(K=16384:0.5–2% 峰、5% 减半、≥10% 归零;K=2048 时 4% 可 100%)。新卡从 {0.5,1,2,5,10}% 五点起步。
- **P4 三件对照缺一不可:** 结构孪生臂(同剂量等距放置,预期 0%,兼作伪影防火墙)、健康卡孪生、已知配方书挡门控。
- **P5 统计纪律:** ≥3 独立进程;臂交错抗时漂;饱和时降事件数去饱和再比(matmul 减 K;cumsum 行数 14336 是硬门槛不能减)。
- **P6 签名确认先于结论:** 先验指纹(钉死+稀疏+O(1) 幅值)再谈"同类故障"。
- **P7 环境乘数最后加:** SDMA 类背景是纯乘数(×1.7–5.6,会话相关),唤不醒 0;邻居卡无需清场。

**同类边缘累加器故障的新卡探测族(优先试):**
1. bf16 GEMM + 0.5–2% 随机零洞(或定向零:列扫 16 余数 × 步扫 16 余数,定位热 lane/leaf);
2. bf16 cumsum 大行数 + 混合指数输入;
3. 激发后做**剂量/位置分解**(嵌套零集:16 定向零=25.8% vs 1 随机位零≈0%)把故障定位到 leaf 级;
4. **零特殊路径检验:** ±0.0 vs 最小 denormal 填充 —— 边界锐利度直接区分"零编码路径"(本卡结论)与"对齐移位压力"。

**跨卡迁移实证:** device12 的 chain3 idle-edge 设计在 device2 激发(10%/edge,uniform-only,全瞬态),但 idle edge 非必要(t_off=0 等价)——**配方可迁移,每个结构要素须在新卡单独证必要性。**

**工程坑(直接绕行):** torch_npu 2.5.1+ NPU 侧 RNG 挂死;cumsum 用 `dim=-1`;紧 SDMA enqueue 循环会淹没流队列饿死 H2D(每次拷贝要同步);harness 输出为 append 模式,复用路径会污染数据;长任务必须 `setsid` + 增量 jsonl + 进度打印(曾有 12h 任务随会话销毁全损)。

---

## 7. 数据与复现索引

| 内容 | 位置(.claude/skills/npu-pressure-test/ 下) |
|---|---|
| 故障模式库 Pattern 0–7 全文 | `references/global_fault_patterns.md` |
| 设计原则 P1–P7 | `references/random_stimulus_design_principles.md` |
| 最小复现脚本 | `repro/repro_{cumsum,bmm}.py` |
| 压测 harness(含 `normal_fixed_zeros`/`mixed`/`ones`、verify_golden) | `scripts/operator_harness.py` |
| 稀疏机理 H1/H2 判别(2026-11-03) | `results/910B2C-SN1023C5679692-dev2/session_20261103_6887a17a/round_001/EXPERIMENT_REPORT.md` |
| 剂量/位置分解(16 零=5.9% 等) | 同上 `round_002/EXPERIMENT_REPORT_R2.md` |
| 位置完备性封闭(k 全余数扫描、单零 1.0%) | 同上 `round_003/EXPERIMENT_REPORT_R3.md` |
| SDMA 终判、定向零验证、Surface A 背景零结果、零特殊路径、buffer 阶梯 | `results/910B2C-SN1023C5679692-dev2/session_20261109_1cb7f1ab/round_00{2..6}/EXPERIMENT_REPORT_R{2..6}.md` |
| 早期机理定位(2026-07-20,R1–R4) | `results/reports/2026-07-20_device2_fault_excitation_report.md` |
| 原始 results.jsonl | `results/910B2C-SN1023C5679692-dev2/session_*/round_*/` |

---

*凡标注"会话相关/环境先验"的数值,换环境使用前须按 §5.3 纪律活体重验。*
