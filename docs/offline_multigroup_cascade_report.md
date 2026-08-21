# SGLang 离线 Multi-Group Cascade Decode 优化技术报告

> 项目性质：SGLang 推理框架二次开发 / 长上下文 Decode Attention 优化
> 实验平台：单卡 NVIDIA H20 96GB
> 主验证模型：Qwen3-30B-A3B-FP8
> SGLang 基线：`12eadf86f12aec2e6f81a6e38b61b964a4c6b529`
> 项目分支：[`offline-multigroup-cascade`](https://github.com/vcbvbfgfd/sglang-multigroup-cascade/tree/offline-multigroup-cascade)
> 项目提交：[`6cb7a6f0a`](https://github.com/vcbvbfgfd/sglang-multigroup-cascade/commit/6cb7a6f0a73a1258e9743a6d1ee44c0d39bd7c63)
> 报告日期：2026-08-21

## 摘要

本项目面向**请求全集可预见、多个请求簇分别共享长前缀**的离线大模型推理任务，在 SGLang 中实现了一条可显式启用的 **FA3 Multi-Group Cascade Decode** 路径。

普通 Paged Attention 即使通过 Radix Cache 复用了公共前缀的 KV 存储，在 Decode 阶段仍会按请求分别遍历公共 KV。Whole-batch Cascade 可以把一个 batch 的全局公共前缀单独处理，但当 batch 中同时包含多个互不相同的前缀簇时，全局公共前缀会很短甚至为 0，优化失效。

本项目的核心增量是把优化范围从“整个 batch 只有一个公共前缀”扩展为“一个 batch 内存在多个独立公共前缀组”：

1. 在调度层对离线请求构建压缩前缀树，通过 Tree DP 和 request-count knapsack 选择互斥且高收益的前缀组；
2. 在 FA3 后端基于真实物理 KV page table 恢复多个共享前缀组；
3. 将各组 query 重排后合并为一次 varlen Prefix Attention，所有请求的私有部分执行一次 Suffix Attention；
4. 使用 log-sum-exp（LSE）规则按组合并两段 Attention state，并将输出恢复到原请求顺序；
5. 对短前缀、小组或不支持的模型结构自动回退原生 FA3，保持默认 SGLang 路径不受影响。

在单卡 H20、Qwen3-30B-A3B-FP8、TP1、Eager FA3、BS64、每请求私有 suffix 128 token、生成 64 token 的合成离线负载上：

| Workload | 原生 FA3 | Multi-Group Cascade | 吞吐提升 |
|---|---:|---:|---:|
| 2 个独立前缀组 | 435.27 tok/s | 741.95 tok/s | **+70.46%** |
| 4 个独立前缀组 | 435.09 tok/s | 741.46 tok/s | **+70.42%** |
| 8 个独立前缀组 | 434.55 tok/s | 736.40 tok/s | **+69.46%** |
| 4 个不规则前缀组 | 544.17 tok/s | 754.29 tok/s | **+38.61%** |

结果说明，在公共前缀已经进入 Radix Cache、Decode 被长上下文 KV 读取主导的条件下，多组 Cascade 能显著提高公共 KV 的访问效率。该结论不等价于所有在线或冷启动推理场景都能获得同等收益。

---

## 1. 背景与问题定义

### 1.1 离线推理中的多前缀共享

批量评测、合成数据生成、同一文档多问题问答、Agent 多分支探索等任务，通常在执行前就能获得全部 prompt。它们常呈现以下结构：

```text
Group A: Prefix_A + Suffix_A1
         Prefix_A + Suffix_A2
         Prefix_A + Suffix_A3

Group B: Prefix_B + Suffix_B1
         Prefix_B + Suffix_B2
         Prefix_B + Suffix_B3
```

SGLang 的 Radix Cache 可以让同组请求共享 Prefix KV 的物理页，主要解决两件事：

- 避免公共前缀被重复 Prefill；
- 避免为每个请求重复存储公共前缀 KV。

但在普通 Decode Attention 中，每个请求仍独立计算：

```text
Attention(Q_i, [KV_shared, KV_private_i])
```

公共 KV 虽然只存储一份，却会被同组多个 Decode query 重复遍历。长上下文 Decode 往往受 KV 读取和 Attention kernel 效率约束，因此仍有优化空间。

### 1.2 Whole-batch Cascade 的局限

Whole-batch Cascade 通常寻找整个 running batch 的最长公共物理前缀：

```text
L_global = LCP(request_0, request_1, ..., request_n)
```

如果 Group A 与 Group B 使用不同前缀，则：

```text
LCP(Prefix_A, Prefix_B) ≈ 0
```

此时 whole-batch 路径会回退原生 Attention，即使每个局部组内部存在 16K、32K 甚至更长的共享前缀。

本项目要解决的问题因此不是“再实现一次 whole-batch Cascade”，而是：

> 在整个 batch 没有全局公共前缀时，仍然自动识别多个局部前缀簇，并在一次 Decode forward 中共同执行多组 Cascade Attention。

### 1.3 项目目标与非目标

项目目标：

- 面向离线批处理，利用全部请求已知这一先验；
- 在 SGLang 调度层实现前缀分组与 batch packing；
- 在 FA3 后端实现多组 Prefix/Suffix Attention 与 grouped LSE merge；
- 通过 H20 上的 kernel microbenchmark、端到端吞吐和正确性测试建立收益边界；
- 作为显式 opt-in 功能接入，不影响默认路径。

当前非目标：

- 不优化冷启动公共前缀 Prefill；
- 不覆盖在线随机到达和严格 SLO 调度；
- 不支持 Decode CUDA Graph、TP>1、PP、SWA、MLA、投机解码和多模态；
- 不实现新的 CUDA kernel，而是组合并扩展 SGLang 已有 FA3 能力；
- 不宣称硬件无关或模型无关的普适收益。

---

## 2. FlashAttention 基础与 FA3 选型

### 2.1 FlashAttention 是什么

标准 Attention 为：

```text
O = softmax(QK^T / sqrt(d)) V
```

朴素实现会在 HBM 中物化较大的 Attention score/probability 中间矩阵。FlashAttention 的核心不是近似 Attention，而是通过分块、片上 SRAM 计算与 online softmax，减少 HBM 与片上存储之间的数据搬运，同时保持数学上的精确 Attention。该思想最早由 [FlashAttention](https://arxiv.org/abs/2205.14135) 系统化提出。

### 2.2 FA1、FA2 与 FA3 的主要区别

| 版本 | 主要问题 | 核心优化 | 主要硬件侧重点 |
|---|---|---|---|
| FA1 | Attention 中间矩阵带来高 HBM IO | IO-aware tiling、online softmax，不物化完整 `N×N` 中间矩阵 | 通用 CUDA GPU |
| FA2 | FA1 的线程块/warp 划分和非 matmul FLOPs 限制吞吐 | 减少非 matmul FLOPs；跨 thread block 并行单 head；重新划分 warp 工作，减少 shared-memory 通信 | Ampere 等架构上的并行度与占用率 |
| FA3 | FA2 没有充分利用 Hopper 的异步执行能力 | warp specialization；Tensor Core 与 TMA 异步流水；block-wise matmul 与 softmax 交错；支持 Hopper FP8 路径 | Hopper / SM90 |

[FlashAttention-2](https://arxiv.org/abs/2307.08691) 的重点是更好的并行度和工作划分；论文报告其相对 FA1 约 2 倍加速，并显著接近 GEMM 的硬件利用率。

[FlashAttention-3](https://arxiv.org/abs/2407.08608) 则针对 Hopper 引入更深的异步流水。论文指出 FA2 在 H100 上只达到约 35% 利用率，FA3 通过 Tensor Core/TMA overlap、warp specialization 和 matmul-softmax interleaving 改善这一问题。官方实现也明确将 FA3 定位为 Hopper 优化路径，参见 [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)。

### 2.3 为什么本项目选择 FA3，而不是 FA2

选择 FA3 不是因为“FA3 在所有场景必然比 FA2 快”，而是基于项目环境和所需接口：

1. **H20 属于 Hopper/SM90 平台。** FA3 的执行组织正是围绕 Hopper 的 Tensor Core、TMA 与异步流水设计；
2. **项目优化对象是长上下文 Decode。** 该阶段每个请求通常只有一个 query token，需要尽可能提高公共 KV 路径的批量并行度和数据复用；
3. **SGLang FA3 后端已有 Paged KV、varlen query、softmax LSE 返回和 scheduler metadata 能力。** 项目可以在框架层组合这些能力，而无需从零开发高风险 CUDA kernel；
4. **`merge_state_v2` 提供了数学正确的 Attention state 合并。** 这使 Prefix 与 Suffix 可以分别计算，再按 LSE 合并；
5. **实验可在真实 H20 上闭环验证。** 选型与实际可用硬件一致，而不是仅做论文层面的设计。

本项目中的“FA3 Cascade”是基于 FA3 kernel 的执行分解和框架集成，并不修改 FA3 底层 MMA/TMA kernel。

---

## 3. Cascade Attention 原理

### 3.1 Prefix/Suffix 分解

对于同一前缀组中的请求 `i`：

```text
KV_i = [KV_prefix, KV_suffix_i]
```

原生 FA3 对每个请求执行完整 Attention：

```text
O_i = Attention(Q_i, [KV_prefix, KV_suffix_i])
```

Cascade 将它拆成：

```text
(O_prefix_i, LSE_prefix_i) = Attention(Q_i, KV_prefix)
(O_suffix_i, LSE_suffix_i) = Attention(Q_i, KV_suffix_i)
O_i = LSEMerge(O_prefix_i, LSE_prefix_i,
               O_suffix_i, LSE_suffix_i)
```

对两个分段 state，合并权重可写成：

```text
LSE = log(exp(LSE_prefix) + exp(LSE_suffix))
O   = exp(LSE_prefix - LSE) * O_prefix
    + exp(LSE_suffix - LSE) * O_suffix
```

这与对拼接后的完整 KV 执行一次 softmax 在数学上等价。

### 3.2 Cascade 真正节省的是什么

Cascade **不会**把公共前缀上的点积只计算一次。不同请求的 `Q_i` 不同，`Q_i K_prefix^T` 仍必须分别计算。

其收益来自：

- 同组 query 被组织成一个更高效的批量 Prefix Attention；
- 公共 KV 页在一次组级 kernel 中被集中访问，提高 cache/locality 和有效带宽利用率；
- 避免原生 per-request 长序列 Decode 的低效组织；
- 多个前缀组可打包到一次 varlen Prefix FA3 调用中，避免每组单独发射大量小 kernel。

因此，Radix Cache 与 Cascade 的职责不同：

| 机制 | 主要作用 |
|---|---|
| Radix Cache | 复用 Prefix Prefill 结果和物理 KV 存储 |
| Cascade Attention | 提高 Decode 阶段访问共享 KV 的执行效率 |

### 3.3 固定开销与收益边界

Cascade 额外引入：

- group/query 重排；
- Prefix 与 Suffix 两次 Attention 调用；
- LSE transpose 与 merge；
- metadata 和 page table 构造/缓存；
- eager Python dispatch。

因此短前缀或小 group 可能比原生 FA3 更慢。项目必须同时具备收益门控和原生回退，而不能无条件启用。

---

## 4. 系统设计

```mermaid
flowchart LR
    A["离线请求全集"] --> B["Token Prefix Trie"]
    B --> C["Tree DP：父组或子组"]
    C --> D["Request-count Knapsack"]
    D --> E["Group-aware Queue Order"]
    E --> F["Radix Cache 物理 KV 共享"]
    F --> G["FA3 Multi-Group Prefix Attention"]
    F --> H["FA3 Per-request Suffix Attention"]
    G --> I["Grouped LSE Merge"]
    H --> I
    I --> J["恢复原请求顺序"]
```

### 4.1 离线前缀 Planner

新增 `CascadeBatchPlanner`，输入为待调度请求的 token 序列和可选隔离键 `group_keys`，输出为互不重叠的 `CascadeGroupPlan`。

Planner 主要包含四步：

1. **压缩前缀树/Trie 分解**：按照 token 序列递归寻找公共前缀节点；
2. **Tree DP**：在每个节点比较两种选择：
   - 在当前较短前缀处组成一个更宽的 group；
   - 继续向子树下钻，选择多个更长、更具体的 group；
3. **Request-count knapsack**：在最大 batch size 约束下组合子树结果，避免局部最优组占满 capacity；
4. **确定性排序**：优先减少更多重复前缀读取，其次减少 group 数以降低 launch/merge 开销，再优先覆盖更多请求。

核心度量：

```text
shared_work       = Σ(group_size × prefix_len)
saved_prefix_work = Σ((group_size - 1) × prefix_len)
```

`saved_prefix_work` 用于 Tree DP 的组选择；`shared_work` 用于和 H20 实测收益门限比较。

### 4.2 H20 标定门控

Kernel microbenchmark 的盈亏点约为 `shared_work ≈ 128K token`，但整模型测试在 1M 时仍慢 2.08%，直到 1.5M 才稳定获得 36.41% 提升。因此最终采用更保守的端到端门限：

```text
min_group_size = 8
break_even_shared_work = 1.5M token
```

代码同时保存了 kernel 实测插值点，用于估算候选组的 kernel speedup；但当前 `is_profitable` 判断仍是 H20/Qwen3 标定的保守阈值，并非跨硬件通用解析模型。

### 4.3 与 SGLang in-batch prefix cache 协作

多个共享前缀请求同时到达时，Radix Tree 中最初还没有公共 KV。若直接把所有 follower 同时 Prefill，它们可能重复计算前缀。

调度路径保留 SGLang 的 producer-first 行为：

1. 每组先让一个 producer 请求物化 Prefix KV；
2. 暂时延后同组 follower；
3. 前缀进入 Radix Cache 后，follower 通过物理 page table 共享 KV；
4. Planner 再把已经 Cascade-ready 的多个组打包到 running batch。

不满足分组条件的请求保留 FCFS 顺序，避免优化路径改变所有请求的调度语义。

### 4.4 FA3 多组 Backend

FA3 后端在 batch 组成变化时基于物理 page table 构造并缓存 multi-group plan：

1. 根据 `ForwardBatch.rids` 形成 batch key；
2. 仅在 batch key 变化时检测共享物理前缀，避免每个 Decode step 执行 GPU→CPU `.item()` 同步；
3. 生成 `grouped_req_indices`，将交错到达的同组 query 重排为连续布局；
4. 为每组提取一行共享 Prefix page table，并构造 group-level `cu_seqlens_q`；
5. 将全部 group 打包为一次 varlen Prefix FA3；
6. 对所有请求执行一次 per-request Suffix FA3；
7. 按 group 顺序调用 `merge_state_v2`，再通过 `index_copy_` 恢复原请求顺序。

执行结构为：

```text
Q(original order)
    │ index_select
    ▼
Q(grouped order) ──► one varlen multi-group Prefix FA3
    │
    └──────────────► one per-request Suffix FA3
                             │
                    grouped LSE merge
                             │ index_copy
                             ▼
                      O(original order)
```

### 4.5 回退与兼容边界

以下情况不进入 Cascade 路径：

- group size 小于 8；
- 累计 `shared_work` 小于 1.5M；
- 没有检测到真实物理共享 KV；
- page size 不为 1；
- MLA、SWA、local attention、encoder-decoder 等未覆盖结构；
- 非普通 Eager Decode 路径。

功能通过以下参数显式开启：

```bash
--attention-backend fa3-cascade \
--schedule-policy cascade \
--disable-cuda-graph
```

默认 SGLang/FA3 路径保持不变。

---

## 5. 工程改动

最终提交相对基线共修改 **11 个文件，新增 2154 行、删除 24 行**。

| 模块 | 文件 | 作用 |
|---|---|---|
| Planner | `python/sglang/srt/managers/cascade_batch_planner.py` | 前缀 Trie、Tree DP、knapsack、H20 门控 |
| Scheduler | `python/sglang/srt/managers/schedule_policy.py` | `cascade` 调度策略、producer/follower 协作、组级排序 |
| FA3 Backend | `python/sglang/srt/layers/attention/flashattention_backend.py` | 物理 KV 分组、metadata 缓存、Prefix/Suffix FA3、LSE merge |
| Backend 注册 | `python/sglang/srt/layers/attention/attention_registry.py` | 注册 `fa3-cascade` |
| 参数校验 | `python/sglang/srt/server_args.py` | 新后端/调度参数和 CUDA Graph 约束 |
| Kernel Benchmark | `kernels/attention/fa3_cascade_microbench.py` | 单组 FA3 Cascade microbenchmark |
| Kernel Benchmark | `kernels/attention/fa3_multigroup_cascade_bench.py` | 1/2/4/8 组、多 shape、分阶段耗时测试 |
| E2E Benchmark | `benchmark/fa3_cascade_e2e.py` | 单组 HTTP batch 测试 |
| E2E Benchmark | `benchmark/fa3_cascade_multigroup_e2e.py` | 等规模/不规则多组、交错请求测试 |
| Unit Test | `test/registered/unit/managers/test_cascade_batch_planner.py` | Planner、DP、knapsack、门控、隔离测试 |
| Unit Test | `test/registered/unit/layers/test_fa3_multigroup_cascade_planner.py` | 物理 page-table 多组识别与回退测试 |

实现提交 `6cb7a6f0a` 相对基线 `12eadf86f` **ahead 1、behind 0**，只包含上述 11 个代码与测试文件；本报告作为后续独立文档提交加入该分支。

---

## 6. 实验设计

### 6.1 环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA H20 96GB，SM90 |
| GPU 数量 | 1 |
| 模型 | Qwen3-30B-A3B-FP8 |
| 并行方式 | TP1 |
| Attention shape | 32 Q heads、4 KV heads、head dim 128 |
| Attention 数据类型 | BF16 |
| Decode 模式 | Eager，CUDA Graph 关闭 |
| Attention backend | 原生 FA3 vs `fa3-cascade` |
| KV page size | 1 |
| Batch size | 64 |
| 私有 suffix | 128 token/request |
| 输出长度 | 64 token/request |
| 总输出 token | 4096 token/round |

模型名称中的 FP8 指权重版本；项目 microbenchmark 的 Attention Q/K/V 数据类型为 BF16。

### 6.2 输入构造

每组使用不同的普通词表 token 重复构造公共前缀：

```python
prefix_g = [9707 + group_id] * prefix_len_g
suffix_i = [12000 + request_id] * 128
prompt_i = prefix_group(i) + suffix_i
```

该设计具有三个目的：

1. 同组 prompt 有精确可控的公共前缀长度；
2. 不同组从首 token 就不同，因此 whole-batch 全局公共前缀为 0；
3. 可以明确判断后端是否真正识别局部 group，而不是意外命中全局前缀。

请求按 round-robin 方式交错：

```text
G0, G1, ..., Gn, G0, G1, ..., Gn, ...
```

因此后端不能假设同组请求在 batch 中天然连续，必须真实执行 query permutation。

### 6.3 Prefix 预热与计时范围

正式 batch 前，每组发送一个 `prefix + 1 output token` 的预热请求，使公共前缀进入 Radix Cache 并建立物理 KV 共享。

正式记分轮使用一个 HTTP batch 同时提交 64 个完整 prompt。计时包含：

- 每请求 128-token 私有 suffix 的 Prefill；
- 64-token 自回归 Decode；
- 服务端调度和客户端 wall time。

计时**不包含**正式 batch 之前的公共 Prefix warmup。因此该结果代表“公共前缀已缓存后的离线稳态吞吐”，不是冷启动全流程吞吐。

输出吞吐计算方式：

```text
throughput = Σ completion_tokens / batch_wall_time
```

### 6.4 最终四类 Workload

| Workload | 组大小 | 每组 Prefix | 累计 `shared_work` | 实际不同 Prefix token |
|---|---|---|---:|---:|
| 2 groups | 32 + 32 | 32K + 32K | 2M | 64K |
| 4 groups | 16 × 4 | 32K × 4 | 2M | 128K |
| 8 groups | 8 × 8 | 32K × 8 | 2M | 256K |
| Irregular | 24 + 16 + 16 + 8 | 32K / 28K / 24K / 16K | 1.69M | 100K |

这里的“2M”不是单条请求拥有 2M 上下文，而是：

```text
Σ(group_size × group_prefix_len)
```

单条请求最长输入为 `32K prefix + 128 suffix`。

---

## 7. 实验结果

### 7.1 Kernel 正确性与收益边界

针对 Qwen3 Attention shape 的多组 microbenchmark：

| 检查项 | 结果 |
|---|---:|
| 测试 shape | 52 |
| `torch.allclose(rtol=0.02, atol=0.02)` | 52/52 通过 |
| 最大绝对误差 | `0.001953125` |
| Group count | 1 / 2 / 4 / 8 |
| 每 shape 测试 | 10 次预热、50 次迭代、5 组重复取中位数 |

Suffix 固定 128 时，kernel 级盈亏点约为：

```text
batch_size × prefix_len ≈ 128K token
```

| Batch | Prefix | `B×P` | Cascade speedup | 判断 |
|---:|---:|---:|---:|---|
| 16 | 2K | 32K | 0.48× | 负收益 |
| 16 | 4K | 64K | 0.89× | 负收益 |
| 16 | 8K | 128K | 1.48× | 正收益 |
| 32 | 4K | 128K | 1.47× | 正收益 |
| 32 | 8K | 256K | 2.80× | 正收益 |
| 64 | 4K | 256K | 3.03× | 正收益 |
| 64 | 8K | 512K | 3.87× | 正收益 |
| 64 | 16K | 1M | 4.72× | 正收益 |

以 BS64/G2/Suffix128 为例，Merge 基本固定在 `0.057–0.061 ms/layer`。Prefix 越长，原生 FA3 耗时近似线性增长，而 Merge/Reorder 成本基本不变，因此长前缀收益快速扩大。

### 7.2 Kernel 结果不能直接外推到端到端

Qwen3-30B-A3B-FP8 的双组端到端扫描显示，整模型的实际盈亏点明显晚于 kernel microbenchmark：

| `shared_work` | Shape | 原生 FA3 | Cascade | 端到端变化 |
|---:|---|---:|---:|---:|
| 128K | BS32 / P4K | 432.1 tok/s | 339.8 tok/s | **-21.4%** |
| 256K | BS32 / P8K | 434.0 tok/s | 376.4 tok/s | **-13.3%** |
| 1M | BS64 / P16K | 805.90 tok/s | 789.10 tok/s | **-2.08%** |
| 1.5M | BS64 / P24K | 565.04 tok/s | 770.77 tok/s | **+36.41%** |
| 2M | BS64 / P32K | 435.17 tok/s | 760.23 tok/s | **+74.70%** |

原因是端到端还包含 MoE、QKV/O projection、采样、框架调度、两次 kernel dispatch、LSE merge 和 Python 开销。该扫描直接推动了门限从 kernel 级 128K 收紧到端到端 1.5M。

### 7.3 最终多组端到端吞吐

| Workload | 原生 FA3 | Multi-Group Cascade | 吞吐提升 |
|---|---:|---:|---:|
| 2 groups | 435.27 tok/s | 741.95 tok/s | **+70.46%** |
| 4 groups | 435.09 tok/s | 741.46 tok/s | **+70.42%** |
| 8 groups | 434.55 tok/s | 736.40 tok/s | **+69.46%** |
| Irregular | 544.17 tok/s | 754.29 tok/s | **+38.61%** |

核心观察：

- 2/4/8 组的累计 `shared_work` 都是 2M，因此吞吐提升接近；
- group count 从 2 增加到 8 没有显著破坏收益，说明把多个 group 打包进一次 varlen Prefix FA3 的方向有效；
- 不规则 workload 的累计 `shared_work` 降至 1.69M，更接近门限，因此提升降低到 38.61%；
- whole-batch 全局公共前缀为 0，收益确实来自局部多组识别。

### 7.4 稳定性

| Workload | Cascade 三轮吞吐（tok/s） | CV |
|---|---|---:|
| 4 groups | 740.94 / 741.46 / 741.67 | 0.042% |
| 8 groups | 737.13 / 736.40 / 735.52 | 0.089% |
| Irregular | 755.28 / 754.29 / 754.08 | 0.069% |

2-group 结果更容易受到 GPU idle 后升频影响。正式值采用两次独立服务启动中连续热态的 4 个样本：`744.09 / 743.23 / 740.68 / 739.21 tok/s`，中位数为 `741.95 tok/s`；服务空闲后的首批冷态结果未计入 steady-state 吞吐。

### 7.5 正确性结果

| Workload | 首 token 相同 | 完整 64-token 序列相同 | 输出长度相同 |
|---|---:|---:|---:|
| 2 groups | 64/64 | 15/64 | 64/64 |
| 4 groups | 64/64 | 12/64 | 64/64 |
| 8 groups | 64/64 | 11/64 | 64/64 |
| Irregular | 64/64 | 15/64 | 64/64 |

解释：

- Kernel 级 52 个 shape 全部通过数值容差，说明 Prefix/Suffix 分解和 LSE merge 在 Attention 层面正确；
- 所有请求的首 token 一致，且输出长度一致；
- 完整自回归序列不保证 bitwise 相同。原生 FA3 执行一次 softmax，Cascade 执行两次 softmax 后再 LSE merge，BF16 下不同的归约顺序会产生微小误差；这些误差可能在后续自回归中被放大；
- 当前合成输入大量重复 token，容易形成接近的 logits，也会放大分叉现象。

因此本项目可以严谨声明“Attention kernel 在设定容差内一致、首 token 全部一致”，但不能声明“完整生成序列逐 token 完全一致”。自然语言数据集上的 logits tolerance、困惑度或任务准确率评估仍属于后续工作。

---

## 8. 关键工程问题与修复

### 8.1 逐步 GPU→CPU 同步导致端到端负优化

第一版每个 Decode step 都在 GPU 上扫描 page table，然后通过 `.item()` 将公共前缀长度读回 CPU。该操作强制同步 GPU，破坏 SGLang overlap scheduling。

在 Qwen2.5-7B、BS32/P6K/S128/O256 上：

| 版本 | 吞吐 |
|---|---:|
| 逐 step `.item()` | 1754 tok/s |
| batch-key cache 修复后 | 1915 tok/s |

修复方式：使用 CPU 侧 `ForwardBatch.rids` 作为 batch key，仅在 batch 组成变化时检测一次物理公共前缀，并在稳定 Decode step 复用 group metadata。

### 8.2 小 shape 的固定开销不可忽略

即使 kernel microbenchmark 在部分 shape 上显示正收益，端到端仍可能负优化。项目没有继续微调一个“看起来更漂亮”的低门限，而是用真实 Qwen3 端到端数据把 gate 收紧到 1.5M。

### 8.3 不能直接复用其他离线调度算法的目标函数

BatchVLLM 类离线 DP 的收益通常围绕 Prefill 复用、batch packing 或其特定下游执行模型设计。本项目的收益来自 Decode 阶段的公共 KV 执行效率，其成本包含 Prefix/Suffix FA3、group 数、Merge、Reorder、私有 suffix 和 eager dispatch。

因此可以借鉴“离线预处理 + DP”的上游结构，但不能直接照搬原目标函数；必须用本项目实测的 `T_native - T_cascade` 标定收益。

---

## 9. 项目结论与成果边界

### 9.1 已完成的成果

1. 完成 SGLang 调度层、KV cache、Attention backend 的端到端二次开发，而不只是独立 benchmark；
2. 实现压缩前缀树、Tree DP 和 request-count knapsack 的多组离线 Planner；
3. 实现基于真实物理 KV page table 的 2/4/8 组及不规则组识别；
4. 实现 multi-group varlen Prefix FA3、per-request Suffix FA3、grouped LSE merge 和输出逆置换；
5. 建立原生 FA3 回退、H20 标定门控和 batch metadata cache；
6. 新增 16 个单元测试并全部通过；
7. 完成 52 个 kernel shape 数值验证；
8. 在特定长前缀离线 workload 上获得 38.61%–70.46% 的稳定端到端吞吐提升。

### 9.2 不能泛化的结论

本项目暂时不能宣称：

- 任意输入或任意 batch 都能加速；
- 在线服务、随机到达或延迟敏感场景同样受益；
- 冷启动 Prefill 被优化；
- CUDA Graph 路径已经支持；
- 所有硬件、模型、TP 配置共享同一 1.5M 门限；
- 完整生成序列与原生 FA3 bitwise 相同。

### 9.3 后续优先级

1. 将 Planner 生成的 group metadata 直接下沉到 `ForwardBatch`，避免后端再次扫描 page table；
2. 支持稳定 group metadata 的 Decode CUDA Graph capture/replay；
3. 融合 LSE merge、逆置换和输出写回，降低中等 shared-work 的固定成本；
4. 用真实语料进行 logits tolerance、PPL/任务准确率验证；
5. 扩展 `BS × prefix × suffix × group distribution` 测量矩阵，拟合可配置 cost model；
6. 再评估 TP>1、更多 Hopper 型号以及在线/混合负载。

---

## 10. 复现说明

服务端示例：

```bash
python -m sglang.launch_server \
  --model-path <Qwen3-30B-A3B-FP8-path> \
  --tp-size 1 \
  --attention-backend fa3-cascade \
  --schedule-policy cascade \
  --disable-cuda-graph \
  --port 30001
```

最终多组 workload 示例：

```bash
# 2 groups: 32 + 32, each prefix 32K
python benchmark/fa3_cascade_multigroup_e2e.py \
  --batch-size 64 --num-groups 2 --prefix-len 32768 \
  --suffix-len 128 --output-len 64

# 4 groups: 16 × 4, each prefix 32K
python benchmark/fa3_cascade_multigroup_e2e.py \
  --batch-size 64 --num-groups 4 --prefix-len 32768 \
  --suffix-len 128 --output-len 64

# 8 groups: 8 × 8, each prefix 32K
python benchmark/fa3_cascade_multigroup_e2e.py \
  --batch-size 64 --num-groups 8 --prefix-len 32768 \
  --suffix-len 128 --output-len 64

# Irregular groups
python benchmark/fa3_cascade_multigroup_e2e.py \
  --batch-size 64 \
  --group-sizes 24,16,16,8 \
  --group-prefix-lens 32768,28672,24576,16384 \
  --suffix-len 128 --output-len 64
```

对照实验需要使用相同模型、输入、Eager 模式和服务启动条件，仅将 Attention/调度路径切回原生 FA3。正式数据应先预热 GPU，再使用多轮热态中位数，避免 idle 升频影响结论。

---

## 11. 简历与面试表述建议

### 简历版本

> 基于 SGLang 二次开发离线 Multi-Group Cascade Decode 优化：在调度层实现 token 前缀树、Tree DP 与 batch knapsack，对多簇共享前缀请求进行组级预处理与打包；在 FA3 后端基于物理 KV page table 实现 multi-group varlen Prefix Attention、per-request Suffix Attention 与 grouped LSE merge，并设计 H20 实测门控和原生回退。单卡 H20、Qwen3-30B-A3B-FP8、BS64、2/4/8 个独立 32K 前缀组上，端到端输出吞吐分别提升 70.46%/70.42%/69.46%，不规则分组提升 38.61%。

### 面试讲解主线

建议按以下顺序讲述：

1. **问题**：Radix Cache 解决了 Prefix KV 的计算和存储复用，但普通 Decode 仍重复遍历共享 KV；
2. **现有限制**：whole-batch Cascade 遇到多个不同前缀簇时，全局公共前缀归零；
3. **方案**：离线 Planner 选择多个局部前缀组，FA3 后端一次执行 multi-group Prefix Attention；
4. **数学正确性**：Prefix/Suffix 分段 Attention 通过 LSE merge 与完整 Attention 等价；
5. **工程难点**：物理 page table 分组、交错请求重排、metadata cache、in-batch prefix cache 协作和收益回退；
6. **失败与修复**：逐 step `.item()` 造成同步；kernel 盈亏点不能直接当作端到端门限；
7. **结果与边界**：特定 H20 长上下文 workload 提升 38.61%–70.46%，但仅限公共前缀已缓存、Eager Decode 和合成离线输入。

---

## 12. 参考资料与产物

### 外部资料

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)
- [Dao-AILab FlashAttention 官方实现](https://github.com/Dao-AILab/flash-attention)

### 项目产物

- [项目仓库](https://github.com/vcbvbfgfd/sglang-multigroup-cascade)
- [优化分支](https://github.com/vcbvbfgfd/sglang-multigroup-cascade/tree/offline-multigroup-cascade)
- [单一优化提交](https://github.com/vcbvbfgfd/sglang-multigroup-cascade/commit/6cb7a6f0a73a1258e9743a6d1ee44c0d39bd7c63)
- 原始多组结果：`outputs/exp009_multigroup/`
- Planner 边界结果：`outputs/exp008_offline_planner/`
- 多组 Kernel 结果：`outputs/exp007_fa3_multigroup_qwen3/`

上述原始 JSON 为实验工作区产物，未纳入代码分支；GitHub 分支仅保留实现、benchmark、测试和本总结报告。
