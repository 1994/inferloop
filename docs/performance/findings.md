# 第 29 章 已验证的结论与否决方案

本章汇总调优中得到的、对后续工作有指导意义的结论：瓶颈通常在哪里、哪些手段有效、哪些方案已被测量否决。数值是量级参考，绑定特定模型与硬件（以 RTX 5090 / sm_120 为主）；用于判断方向，不替代对当前代码的重新测量。原始证据在 `benchmarks/` 与对应 PR。

## 29.1 先找对瓶颈

- **画像会过期。** 一次优化之后，占比最高的算子可能完全换了（例如长上下文 prefill 中 GDN 从“约一半”降到 4%，attention 升到 70%）。每轮候选都基于当前代码重新 profile，不依据旧画像排优先级。
- **先区分带宽、指令与固定开销。** 长上下文 attention 的 NCU 显示 DRAM 利用率不到 1%、LSU 与 FMA 管线约一半，属于片上访问与依赖瓶颈，不能按带宽问题处理；GDN 验证的耗时来自每个候选几次依赖的跨线程归约，而不是读状态的流量（带宽下限只有实测的十分之一）。存在 bank conflict 或低效指令，不等于它是主要延迟来源。
- **核对 kernel 时间与墙钟。** decode 的 GPU kernel 时间合计等于墙钟时，瓶颈在 kernel 本身，优化 launch 或 host 无效；反之先查主机空洞。
- **PDL 链上用独占时间排序 kernel。** 带 `await_predecessor()` 的 kernel 会提前启动并在前驱结束前等待，nsys 的 kernel 区间因此包含前驱的执行时间：池化稀疏注意力验证中 `qsa_update_kpool` 的含等待区间占 GPU 时间的三分之一，独占时间只有每次约 2.5 µs，真正的热点是它所等待的前一个注意力 kernel。按同一流上 `end − max(start, 前一个 end)` 计算独占时间后再排序。
- **用逐节点计时定位。** `--device-timing node`、`fixed-work-serving.py --profile` 加 `graph-profile-summary.py` 按图与算子类型汇总；profile 运行本身会扰动计时，只用于定位。

## 29.2 decode

- **并行度不足是最常见的问题。** 每个 (行, head) 一个 warp 的 decode attention 只占满少数 SM，其余空闲，且耗时随上下文线性增长；一个 CTA 处理 16 输出行、沿 K 串行的 GEMV 在 2048 输出时不足一个 wave，只到 roofline 的 30% 左右。先把工作拆到至少一个 SM wave（按 KV 分块的 split、按行拆 tile 给多个 CTA），再谈指令优化。
- **多候选验证要叠放读同一 KV 的查询行。** 推测验证中同一序列的多个候选 lane 读同一段 KV；按 lane 逐 key 的标量 split kernel 每两个 lane 就把整段 KV 重读一遍，长上下文下只到显存带宽的 1% 左右，验证 attention 成为单步的大头。把一个 KV 头上“候选 × 查询组”的所有行叠成 m16 张量核 tile、每个 CTA 只读一次 K/V 页（FP8 / NVFP4 在共享内存里解码成 BF16），27B DFlash2 在约 3 万 token 上下文的单路 TPOT 降到原来的三分之一到四分之一。草稿的块内 attention 同理，并且要沿上下文 split，不能让单个 CTA 串行扫完整段环形缓冲。
- **split 数按实际启动宽度取，不按池宽。** 按最宽池计算的 split 数在只有一两个活跃 slot 时只启动很少的 CTA，长上下文 decode 随池变宽反而变慢；每个图按自己的宽度取 split，scratch 覆盖所有宽度中的最大值。
- **向量化加载与多行复用。** 量化 GEMV 逐字节读 block 时带宽只有峰值的四分之一；128-bit（`uint4` / `float4`）合并加载、每次加载服务多行输出是主要手段。MoE 专家 kernel 直接从 E2M1 / E4M3 解码到 FP16 并用 128B 合并加载，可以接近显存带宽。
- **小算子多就融合。** 每 token 数千个 graph 节点时，norm、softcap、clip、拼接、路由压缩等小 kernel 合计可达总时间的 15–20%。融合路由（softmax + top-k + 唯一专家压缩到单 CTA）、在验证 kernel 里直接写出提交所需的 staged 缓冲（消除 D2D 拷贝节点）、用单启动的确定性 split-K（尾块原子计数器 + 固定顺序归约）替代独立的 reduce 启动，都是有效的模式。
- **主机步间空洞。** 稳态 decode 中避免逐步 `cuMemGetInfo`、配置字符串克隆与不必要的 host 回调：fence 先用非阻塞 `cuStreamQuery`，流已完成就跳过回调；GPU 已裁决的 plain-greedy token 直接在同一 scheduler tick 内提交并派发下一步，不经输出线程往返。每一项都在每 token 数百微秒量级。
- **与主计算无依赖的状态提交可以放到辅助流。** recurrent 的 conv / delta 提交捕获到辅助 stream，与草稿提议并行，主流在下次读取状态前用 event 等待；主机不阻塞。
- **一步的完成信号要记在后续工作之前。** 块草稿可以在上一步结束时就为下一步起草，让设备在主机调度期间有事可做；但如果完成事件记录在这份草稿提交之后，主机就得等草稿算完才开始调度，重叠完全消失，而且空等看上去像是别处的主机开销。先记录事件、再提交后续草稿，35B-A3B 接 DFlash2 的单路吞吐约提高一成。前提是所有工作在同一条流上，后来的状态修改自然排在草稿之后；草稿环被重置、恢复或重新填充时要作废已起草的结果。
- **验证宽度超过 16 行仍要走张量核行 kernel。** 池化验证把所有 slot 的候选行叠在一起（16 路 × 3 行 = 48 行），超过 16 行的 BF16 dense 投影原先落到每 tile 32 行、无 split-K 的通用 MMA kernel，占 C16 GPU 时间的四成以上、只到带宽的四分之一左右。32 / 64 行的 split-K 行 kernel，加上超过 16 行时交给 cuBLAS，让 2B 的 C16 吞吐提升约四成。
- **按列跨步访问的状态要经共享内存转置。** 递归状态提交按列分 warp、每个元素一次跨行访问，每次访存只用一个 sector；一个 block 负责 8 列、先合并读入共享内存再逐列计算并合并写回，逐列算术不变、结果逐位一致，池化提交从每层约 137 µs 降到约 65 µs。
- **共享内存分阶段的 split kernel 要多个常驻 CTA。** 按 lane 的 split attention 每个 CTA 在块级屏障后串行处理小 KV tile，只按 1.5 个 wave、每 SM 一个 CTA 估算 split 时是延迟受限的；多 lane 启动按每 SM 约 8 个常驻 CTA 取 split，草稿 attention 从约 290 µs 降到约 127 µs。叠放验证同理按每 SM 2 个常驻 CTA 取 split，单路长上下文的验证 attention 每层快约四成。
- **寄存器与 spill 是硬约束。** 新 kernel 先在单层计时上胜过现有 kernel，并核对 `0 B spill`（在 CI 使用的最低工具链版本上也要核对：不同版本的 ptxas 对同一 kernel 的分配不同，较旧版本可能在只用四十多个寄存器时就溢出）与捕获后的池宽度：一次寄存器溢出让 capture 超出池预算，池被重新规划为 1 个 slot，端到端吞吐降到四分之一。

## 29.3 prefill

- **不要逐行发 GEMV。** 把 prompt 行块逐行交给 GEMV 会把整份权重读 `rows` 次，量化模型的 prefill 因此慢一个数量级；行块必须走矩阵 kernel。不足整块的尾部走谓词化 load / store 时可能比满块还慢，需要专门的窄档。
- **prompt GEMM 的 tile 随行数分档。** 128 行 tile 让 256 行 chunk 变成两个 CTA，减少同一权重 tile 的重复读取；但不能把 decode 与验证也换成宽 tile（decode 会明显变慢）。宽窄档由自动调优在具体形状上选择。
- **多档 prompt 图。** 在宽、窄图之间再捕获几档减半宽度的图，每块 prompt 在能容纳它的最窄图上重放；各档共享最宽档的 arena，只各自分配循环 workspace。短 prompt 的 prefill 因此显著缩短，KV 容量不变。
- **prompt 图的宽度决定拆块次数，每块有一份与行数无关的固定成本。** 35B-A3B 的一块约为 16 ms 固定成本加每 1000 行约 48 ms，1.8K prompt 在 1024 行上限下要拆成四块；上限提到 2048 行后只剩一块加一段窄尾，35B-A3B 与 27B 加块 draft 的 C16 吞吐各升约 5%，27B 的 C16 TTFT 约降 20%，C1 TTFT 降 2–4%。宽图要划算，前提是稠密 GEMM 走库、GDN scan 的一趟能装进一个 wave；这两项慢的时候，补齐行的成本会抵消少拆块的收益。自己也要跑 prompt 的 MTP draft 要保留第二份 prompt workspace，只有目标 arena 不超过预算的八分之一时才用 2048 行，否则仍以 1024 行为限；块 draft 复用目标模型的特征，不受此限。
- **最宽一档之内要细分宽度。** 只按减半分级时，刚过一半的 prompt 要补齐近一倍的行。从 1024 行起，最宽图到它一半之间按 1/16 细分，长 prompt 最多补齐最宽图的 1/16。细分的每级只捕获读 logits 的那张图（不读 logits 的块也能用它），35B-A3B 上七级共多约 150 MB 显存、启动多约 1 s；arena、递归 workspace 与读出缓冲都是最宽图的视图，因为 prompt 重放在同一条流上串行。需要按宽度测量 GEMM 分块的模型，首次启动会多测一轮，结果进调优缓存。1.8K prompt 上 35B-A3B 的 TTFT 降约 5%、C16 吞吐升 2–4%，2B 的 C1 TTFT 降约 11%。
- **前缀快照的边界不该决定 prompt 怎么切图。** 递归状态不能回退，所以快照边界落在块内时，曾把一段 prompt 拆成边界前后两次重放：1.8K prompt 变成 1024、512、256 和 128 行四张图，后三张的固定成本占了大头。让 prompt 图经过边界时把递归状态存下来，草稿头只需再读回边界前一行的目标 hidden（它的 KV 按行存放，边界前的行就是当时的状态），整段 prompt 就能一次重放，快照与在边界处停下的结果逐位相同。2B 接 MTP 时每个 1.8K prompt 从约 43 ms 降到 38 ms，C16 吞吐提高 6–9%。
- **按实际切分数分配切分暂存，而不是按上限乘最宽的图。** 稀疏注意力在行数少时把 KV 切成最多 16 份来占满设备，2048 行的 prompt 只切 2 份；暂存若按“最宽行数 × 16 份”分配，35B-A3B 要多占约 460 MB，且这部分没有进准入报价。切分数与暂存大小应由同一个函数推导，并计入报价。
- **混合模型的 prefix 边界不必切开 prompt 图。** GDN 与卷积状态不能按位置回取，若只在图末尾取快照，聊天请求在整页断点之后剩下的十几个 token 就要单独重放一次 prompt 图；它与行数几乎无关，在 35B-A3B 上每轮 prompt 多花约 24 ms（重放约 21 ms，其余是图间空隙）。分块 delta 规则与两种卷积都不依赖后面的行，所以同一张图经过断点时把那一刻的状态写到旁边的缓冲，结果与“一块恰好在断点结束”逐位相同，快照直接取这份缓冲。只有带块 draft 的加载这样做：块 draft 复用目标特征，可以同时跨过断点；自己也要跑 prompt 的 MTP draft 仍在同一步内分两次重放。没有 draft 时由引擎切分，因为窄尾可以搭上混合步，几乎不花钱。
- **必须切分时，把切分放在一步之内。** 引擎若在边界处结束这一步，窄尾就要等下一步，中间会插入一次槽位未满的池化验证，耗时接近满批而产出更少。执行器收下整块 prompt，在同一步里先重放到边界、取快照，再重放余下部分；1.8K prompt 的 C16 吞吐在 35B-A3B 上约升 5%，在 27B 与 2B 上约升 2–3%。
- **GDN chunk prepare 在单个 wave 内的耗时与 prompt chunk 宽度无关。** 每个 CTA 处理一个 64 行 GDN 块，门控前缀与前向代换都是串行依赖链，所以 256 行与 1024 行 prompt chunk 的单次耗时几乎相同。各行并行加载门控与 log 衰减（只把累加留给一个线程），每趟代换前先用独立加载暂存右端项再原地代换，算术与求和顺序不变、输出逐位一致，单次从约 76 µs 降到约 64 µs。
- **GDN chunk scan 的时间花在加载排队和第二趟 wave 上，不在张量核乘积上。** 每个线程加载一次、用一次，再加载下一次，整块的暂存就要付多次访存延迟；而 48 头模型的 384 个块按每 SM 两个排布，一趟放不下，尾部几十个块要再等一整趟。改为每个线程先发出本块全部加载再使用，并收紧寄存器让每个 SM 容纳三个块，算术与求和顺序不变，1024 行 prompt chunk 的 scan 单次从约 280 µs 降到约 145 µs，稠密 27B 混合模型 1.8K prompt 的 TTFT 约降 5%。同样的批量加载对 prepare 几乎无效（约 1%），它的耗时在前向代换的串行依赖链上，因此没有采用。
- **逐行分派的算子在 prompt 图里按行数放大 launch。** 一个只有逐行实现的算子会在 1024 行的 prompt chunk 里录成 1024 次微小 launch；共享专家的门控缩放（每行一个标量）就曾因此每层约 0.8 ms，占 35B-A3B 一个 prompt chunk 的约 15%。逐元素与逐行广播的算子都应走一次覆盖全部行的批量 kernel；按算子汇总图 profile 的段耗时，找“单次很小、次数乘以行数”的项。
- **MoE 模型的小型稠密 BF16 投影同样交给厂商 GEMM，极窄输出走 CUDA core。** 共享专家、路由器与超连接流混合这类投影权重小（`N ≤ 512` 或 `K = 8192` 而 `N = 4`），原生宽 tile 在验证的 128 行批次上只铺开 8 到 16 个块，每个块独自走完整个归约，单次 80 到 100 µs，在 35B-A3B 的 C16 验证里占 GPU 时间近一半。它们本来就把输入舍入到 BF16，所以“路由器保留精确 F32”并不成立：把输入窄化后交给 cuBLAS（它自行切分长归约），输出不超过 8 的投影改由每行八个 warp 分担归约、展开读取以掩盖访存延迟的 CUDA-core kernel 精确读取 F32 输入，C16 吞吐约提升 50%，1.8K prompt 的 TTFT 约降 20%。
- **DFlash2 草稿的宽 BF16 投影交给厂商 GEMM。** 草稿自带的 WMMA GEMM 每次只走 32 宽的 K 步，既不流水也不切分 K，每个块独自完成整段归约。16 路并发时提议是 128 行（16 路 × 8 个块位置），各层投影无论形状都要约 105 µs，只到带宽的一成多，在 35B-A3B 的 C16 里占 GPU 时间约 10%。这些投影本就把 F32 输入舍入到 BF16，改为窄化后交给 cuBLAS，输入舍入不变，只是归约顺序不同；C16 吞吐在 35B-A3B 上约提升 11%，在稠密 27B 上约提升 25%。词表 head 留在草稿 kernel：它的预热要临时分配整张词表宽的 F32 输出。
- **稠密词表 head 交给厂商 GEMM。** 词表 head（`vocab=248320, hidden=2048`，1 GB BF16）的耗时取决于整张权重从显存读几遍：自研 MMA tile 每个行 tile 都要重读一遍，128 行时目标与草稿 head 分别约 1.8 ms 和 1.2 ms；cuBLASLt 的 BF16 × BF16 → F32 约 0.73 ms。归约顺序因此随批内行数变化，logits 的末位可能不同，与其余已走厂商库的投影遵守同一条按准确率验收的数值契约；输出 arena 不是 F32 的 head 仍走原生 kernel。原生 kernel 作为兜底时，网格要让共用同一权重块的行 tile 相邻（行 tile 走 x），否则重读无法命中 L2。
- **批量 attention 的瓶颈是串行小 load，不是乘加。** 普通批量解码与验证共用一个 tensor-core kernel：把同一步各 lane 的 query 堆叠进一个 tile。它起初每个 key 查一次页表、逐 4 字节取 KV，每 8 个值就要等两次相互依赖的显存延迟；改为每个 tile 只查一次页表、按 16 字节成批取数后，27B 单层从约 341 µs 降到约 141 µs，不开草稿的 C16 吞吐约 +11%。算术不变时，先数每个线程串行等待的 load 次数，再考虑换算法。
- **主机上的 PLE 表在加载后要重新读进 page cache。** 加载要顺序读完全部权重文件，表页随之被挤出；此后每步的冷 n-gram 行都是一次磁盘缺页，GPU 在草稿回读与验证图之间空等 6–15 ms。单步越快，这段空等占比越高。加载结束后由一个后台线程顺序读一遍表文件，页仍可回收；约 20 GB 的表几秒读完，35B-A3B 接 DFlash2 的 C16 吞吐约 +7%。主机可用内存不足表大小两倍时不预热，否则只会互相挤占。
- **page cache 里的 mmap 页第一次访问仍要缺页。** 表已在内存、但没有映射进进程时，随机取 1024 行约 1.2–2.3 ms；用 `MADV_POPULATE_READ` 提前映射后约 0.02 ms。预热线程读完一块就映射一块，5 GB 约 0.1 s。
- **prompt 宽度的路由专家先排序，再做 grouped tensor-core GEMM。** 让每个专家 CTA 扫描全部路由、在块内解码权重的 expert-major 形式只有约 22 TFLOPS，曾占 35B-A3B 一个 1024 行 prompt chunk 的约 50 ms。每层先对路由做一次计数排序（同一专家的 pair 连续，按 32 对补成整 tile），gate、up 与 SiLU 合成一次 BF16 tensor-core GEMM，down 写入逐 pair 输出后按固定顺序合并：专家部分约快 2.7 倍（gate+up 约 100 TFLOPS），1.8K prompt 的 TTFT 约降 25%，宽验证批次也受益。prompt 图逐节点录制，必须在 prompt 捕获里显式尝试 MoE 融合段，decode 的融合入口覆盖不到它。
- **专家稀疏的批次改用 8 对窄 tile 和宽 K 步。** 验证批次（如 16 路 × 8 个块位置，256 个专家、top-8）平均每个专家只分到约 4 对，32 对的宽 tile 大半是补零；更大的问题在访存粒度：宽 tile 每个 K 步只读每行权重的 32 字节，而各行相距 1 KB，gate+up 只跑到 down 投影一半的带宽。窄 tile 让 8 个 warp 各管不同的权重行、每个权重只解码一次，gate+up 每步 256 列、down 每步 128 列（三级流水）。结果逐位不变，35B-A3B 的 gate+up 约快 2.4 倍、down 约快 20%，C16 吞吐约提升 14%。每个专家分到的 pair 多到能填满 32 对时宽 tile 更快（单测约在 1024 token 交叉），所以窄 tile 只在所需 tile 数少于宽 tile 两倍时启用；gate/up 与 down 共用同一张路由表，选择只看两者共有的形状。宽 tile 的 gate+up 也按同样方式按行分给 8 个 warp（每个 warp 16 行 × 4 个 8 对列块，128 列一步），逐位不变，单测在 512–4096 token 上快 9–38%，35B-A3B 的 C1 TTFT 约快 4%；宽 tile 的 down 投影这样改在 1024 token 以下反而变慢，所以保留原形。
- **稠密 NVFP4 MLP 交给 cuBLASLt。** cuBLASLt 的 FP4 × FP4 乘法要求权重 scale 按 128 行 × 4 组交错排布，与 checkpoint 的逐行布局不同；每次 launch 前用一个小 kernel 重排到共享的临时缓冲，再把 gate、up、down 三个乘积交给库。解码、验证与 prompt 三类行数都比原生 tile kernel 快，27B NVFP4 的 C16 吞吐约升 9%，与 GSM8K 抽查的正确率变化在采样噪声内。重排 scale 本身仍占 GPU 时间约 7%；保留第二份排好的副本要多占约 800 MB，要省掉这段时间只能让权重 scale 原地换布局，并让仍在使用的原生 kernel 读新布局。
- **声明了 NVFP4 激活的专家库，在 prompt 宽度改走 W4A4。** 排序后的宽 tile gate+up 已到 BF16 张量核峰值（约 200 TFLOPS），路由专家仍占 35B-A3B prompt 图约三分之一。checkpoint 按 W4A4 校准（modelopt 专家带 `input_scale`）时，每层先把输入行量化成 NVFP4（每行动态 scale，约 10 µs），再用 SM120 的 `mma.sync` FP4 张量核做 gate+up 与 down，专家部分快约 2 倍，1.8K prompt 的 TTFT 约降 8%；16 路验证批次同样走宽 tile，C16 的 decode 步约快 15%。GSM8K 正确率不降。只声明 FP4 权重的库保持 BF16 激活，decode 的单行路径不变。
- **长前缀之后的 prefill 吞吐**是多轮 agent 的主要剩余成本，应单独 profile。
- **外部 attention 库是候选，不是默认。** CUTLASS FMHA（SM80 `mma.sync` 前向）在 SM120 的 d64 视觉编码 attention 上冷缓存快约 1.2 倍、热缓存慢约 15%，达不到冷热两种状态都要胜出的确认门，原生 FA2 tile 保持选中。它留在编码器调优的候选里，由每张卡实测决定，不按库名推定更快。

## 29.4 精度路线

- 在消费级 Blackwell 上，“不降精度的张量核仿真 FP32”（3xTF32、BF16x9）相对 F32 CUDA core 没有量级优势；attention 的大幅加速只存在于原生 BF16 / FP8 张量核。数据中心卡的算力比例不同，结论可能反转。
- 低精度 attention 改变数值，按任务质量非劣检验放行（见[性能测量方法](methodology.md#276-任务质量非劣检验)）；目标图的 FP8-KV prefill 使用 BF16 FA4 kernel 就是这样进入默认路径的。逐题回归上界的旧门会否决双向翻转，已被非劣检验取代。
- 改变累加顺序的批宽差异会让贪心输出在数百 token 后分叉，这是预期现象，不是回归。

## 29.5 推测解码与状态回滚

- 推测的收益按完整周期时间除以实际新发布的 token 数判断。验证宽度、slot 数与回滚策略要同时看：snapshot 与 replay 的比较固定在同一 provider、同一宽度与 slots 下。
- **池化 GDN 验证在每个宽度上都用 replay 回滚。** 按 slot 暂存候选行、按接受数逐 slot 提交的路径，每次提交都要重写整份递归状态；replay 只记录 `(u, k, g)`，提交只移动游标。2B + MTP（验证宽度 3）上，delta 状态的提交从每步约 61 µs 的整份重写变成只移动游标（conv 状态仍随批量提交），C16 吞吐约 +10%、C32 约 +11%。
- **小模型的 MTP 草稿每步大半时间在读词表 head，草稿应有自己的 FP8 head。** 2B 的草稿一步约 0.88 ms，与目标共享的 BF16 head（1 GB）占 0.62 ms，已在带宽上限。草稿只提议、由目标验证，所以单独存一份 FP8 head 不影响输出；代价是每个元素一字节显存，只有它不超过权重之后剩余显存的 1/32 时才复制（2B 约 0.5 GB，27B 仍共享目标的 head）。草稿便宜之后，高并发下不再需要按并发缩减深度：2B 的 C16 每轮接受从约 1.6 个 token 升到约 2.5 个，C16 与 C1 吞吐都提高约 9–10%。
- **MTP 头补读已接受 token 的那几趟，放在步结束信号之后。** 它们约 0.25 ms，结果只供下一轮草稿使用；排在信号之后，主机取结果和调度下一步的时间就被它们盖住，2B 的 C16 再提高 1–3%。整段提议都被拒绝的序列没有 token 要补，但它的头仍要回退到提交位置，否则整批会退回逐序列起草。
- GDN 的 chunked 验证（三角求解）在 cuTile 中比手写串行验证更慢：约 60 次 16 行张量核乘积的固定延迟超过 24 次归约。实际采用的是在串行验证 kernel 的序言里用检查点加记录在寄存器重建状态，flush 融合进验证，游标由主机维护。记录用 F32 以与寄存器值逐位一致。
- 激活参数小的混合 MoE（每步权重读取小、GDN 状态读写占比高）是输入缓存重放最有收益的场景；大 dense 模型上收益可能被 Fold 抵消。
- **稀疏注意力的池化验证走张量核 QSA。** 每个 (行, head) 一个 CTA、逐 token 串行在线 softmax 的 SIMT 稀疏注意力受访存延迟限制：2K 上下文、每 slot 8 个候选行时每次约 0.8 ms，占 35B-A3B + DFlash2 在 C16 下 GPU 时间的一半。改走与 prefill 相同的张量核 QSA 后，该模型 C1 吞吐约 ×2（TPOT 10 → 4 ms），C16 约 ×1.9（TPOT 约 120 → 58 ms）。逐行定位的验证要求 QSA 的输入准备与归并都按每行自己的 metadata 读取位置。
- 能与目标 head 精确对照的剪枝（例如只在候选集合上算 LM head、并保证与完整 head 的 argmax 相同）可以同时加速草稿与验证；不精确的 shortlist 只能用于草稿。

## 29.6 容量与并发

- 资源报价的大头往往是激活 arena，而不是 KV；在报价里减免 KV 是减错了项。
- 加大单槽 token 上限或槽数并不能提升并发：前者让准备阶段挂起，后者撞上状态账目的硬上限。并发应来自按实际长度逐页报价、按需增长的页与共享池，这些已是默认路径。
- 共享 arena 加偏移表的方案曾引发草稿路径的设备越界，未能定位，已放弃。
- **词表 embedding 是显存紧张时最便宜的让位对象。** 每个 token 只查一行（5120 维 BF16 约 10 KB），整张表却常驻 1–3 GB，相当于若干个并发槽位。把它放进锁页主机内存、由 kernel 通过统一寻址原地读取，1024 行的 prompt 块按 PCIe 5.0 x16 带宽只多约 0.2 ms；32 GB 卡上的 27B NVFP4 + DFlash2 因此从 8 个槽位增加，16 路吞吐提高约两成，排队造成的 TTFT 减半，单路 TPOT 不变。与输出头共用存储的 embedding 每步要整张读取，必须留在显存。
- **报价之外的显存会在高并发下累积成 OOM。** 每个请求发布的前缀快照会分配完整的递归状态（2B 约 12 MB，27B 更大），热预算按状态预算的四分之一计，但 slot pool 已按同一预算占满显存；不同 prompt 的快照不会命中，持续累积直到驱动 OOM，引擎随之隔离（2B 的 C32、27B 的 C8 长输出都能复现）。快照只能占用没有任何报价的空闲显存。
- **逐张量同步的快照降级让 GPU 在每个 prompt 中途空等。** 快照由上百个张量组成，每个都单独分配、清零、回读、释放，而驱动的普通分配与释放都要先同步流。27B 上一次降级约 80 ms，占单请求 TTFT 的四分之一，耗时还随主机内存状态波动，表现为进程之间 TTFT 不一致；各 kernel 的耗时完全相同，只看 kernel 统计发现不了。请求期间反复出现的显存应按流序分配和释放，大块拷贝应放到独立的流上。
- NVFP4 KV 把 KV 字节降到 FP8 的约 56%：同一显存信封下 27B 能服务 FP8 KV 放不下的近 5 万 token 提示，短上下文的吞吐与 TTFT 与 FP8 持平，任务探针输出一致。

## 29.7 启动

热启动的主要成本曾经是：为了计算调优键，每个候选 kernel 都跑一遍 cuTile 前端（Rust → Tile IR → bytecode）。kernel 身份缓存（L1 key → L2 key，写在 `$XDG_CACHE_HOME/infer-cuda/kernel-identities/`）消除了这部分；草稿头 BF16 → FP8 的主机量化改用位运算（round-to-nearest-even、饱和到 ±448）而不是码表二分查找；准备戳剔除只影响服务的参数（`--listen`、`--served-model-name`、`--storage` 等），换端口不再重跑调优。剩余成本是 kernel 编译前端、池图捕获、缓存选择的逐位校验与权重 IO，前两者需要 AOT kernel 才能消除。

## 29.8 主机侧数据结构

- **控制操作之间不要重建诊断信息。** 预留、前缀复用、释放等每次控制操作都会刷新主机侧视图；如果顺带重做逐层的 kernel 审计，每次约 0.6–1.3 ms，一批请求换入时连续七八次，设备就空闲 5–9 ms。加载后不变的部分只算一次，刷新时只更新会变的字段。
- 调度索引使用预热节点的 `btree-slab`；通用 B-tree 替代品没有 reserve 接口，需要新增 unsafe 页池，实测收益不足以支持。
- 前缀缓存的摘要索引用 `AHashMap`，LRU 用独立的 `(touch_clock, digest)` 有序集合，淘汰顺序不依赖哈希迭代。
- 前缀指纹只用于实例内的内存索引，每次命中都先比较完整 tokens，所以不需要密码学哈希：两个不同种子的 64-bit aHash 组成 128-bit 指纹即可，碰撞只损失命中率，不会绕过 token 校验。
- 快速非密码学哈希只用于受信任的内部键；来自请求输入的键保留默认哈希器。

## 29.9 否决档案

以下方向已被测量否决，不要换个名字重做；若条件变化需要重开，先说明哪个前提变了：

| 方向 | 否决原因 |
|---|---|
| 单独的逆布局 K gather 生产者（消除 2 路 shared 写冲突） | 真实输入只快约 0.5%，未达每项至少 2% 的门 |
| GDN 的 QT16、tiled / WY / prepared 变体 | 任务质量失败 |
| 优先削减 GDN launch 数 | 当前占比约 4%，收益太小 |
| PLE 表常驻锁页主存、由设备 gather kernel 经 PCIe 直接读取 | prompt TTFT 不变（主机侧 gather 并非 prompt 瓶颈），而 decode 与验证图里的 gather 改走总线，35B-A3B 的 C16 TPOT 慢约 60% |
| 加载时把 PLE 表整张拷进主存，主机 gather 不再走文件映射 | 刚加载完的服务器上，映射的表页已被权重文件挤出 page cache，合成 prompt 的随机 n-gram 行每步要等磁盘缺页；拷贝后 35B-A3B 纯 decode16 步约快 23%，但真实文本（GSM8K）的常用行本就留在 page cache 里，端到端不变，却要多占约 20 GB 主存、加载多约 13 s。取而代之的是加载后在后台顺序读一遍表文件（见上文），不占匿名内存、不延长加载 |
| 每步按 FIFO 给每个待准入序列一整段 prompt 的预算 | 突发准入从约 1.37 s 降到约 1.0 s，C16 吞吐 +4.6%，但 TTFT p50 增加约 35%；稳态到达是错开的，收益只在突发首波 |
| 把 MTP 深度从 2 提到 3 | 草稿用 FP8 head 时，2B 的 C16 与 C1 吞吐和深度 2 相差约 1% 以内，深度 4 的 C16 低约 12%：多出的接受 token 被更长的草稿和验证抵消。显式给出深度会让注意力回到 canonical，比较时要同时固定注意力配置 |
| 草稿 head 复用目标的精确 INT8 索引 | 单路草稿走私有程序、池化宽批超出精确剪枝的行数，测不到收益 |
| cuBLAS 禁止降精度 split-K 归约 | 与原有实现的贪心输出分叉程度不变，C16 吞吐低约 5%，分叉来自归约顺序而非 BF16 归约 |
| SDPA 深流水、delta 代数重写等一批 GEMM / attention 改写 | 未带来端到端收益 |
| 加大单槽 token 上限 / 槽数提并发 | 见 29.6 |
| 在共享注意力 kernel 内按运行时 `fmt` 分支加入 NVFP4 | 新实例的静态共享内存与寄存器计入同一 kernel，FP8 fast d256 从 128 升到 140 个寄存器，降低所有既有格式的占用率；改为独立的 `*_nvfp4` 入口 |
| 共享 arena + 偏移表 | 设备越界，未定位 |
| 跨引擎“仿真 FP32 张量核”追平 attention | 见 29.4 |
| 深度 2 的在途批（当前批执行时提交下一批） | 稳态 decode 的 GPU 已基本占满：nsys 统计所有 stream 上 kernel 与拷贝区间的并集，RTX 5090 上 2B 与 27B NVFP4、C1 与 C16、开或关推测、贪心采样时的忙碌占比为 95–99%，步间空隙每步 0.1–0.4 ms；Metal 上 2B 为 99% 左右。收益上限约 1–5%，代价是运行时、调度队列、输出池与两个后端里大量单 flight 不变量。计算 kernel 的稳态忙碌占比低于 90% 时重新评估 |
| `BF16 Q × FP8 Paged KV` 直接分页 prefill（FlashInfer `KVRepackSmem`） | 启用 `KVRepackSmem` 会在每个 Q-tile 循环内重复将 FP8 KV 反量化为 BF16，而非在 `prepare_fi_fp8_*` 中一次性转换；SM120 4K prefill（1024-tok chunk）attention 合计耗时反增 20–30%（`24.66 → 31.54 ms`）。直读分页 FP8 KV 应走原生 FP8-MMA（`DTypeQ = DTypeKV = FP8`，无 `KVRepackSmem`）并经任务质量门禁 |
| 宽批（`M = 16..64`）精确 INT8 Cauchy-Schwarz `lm_head` 剪枝（`lmhead_jmeans_int8_scan16/64`） | 在 `vocab=248320, hidden=2048` 的 BF16 `lm_head` 上，`M >= 16` 时 cuBLASLt BF16 GEMM 耗时约 1.0–1.2 ms 且延迟平稳；宽批 INT8 剪枝受多行 `atomicMax`/`atomicAdd` 争用、每行单 CTA 串行 `bf16_verify` 尾延迟及 `M > 32` 两次权重读取拖累，RTX 5090 C16 稳态 decode 中位耗时 `11.35 → 11.56 ms`、P90 `11.96 → 13.07 ms`（端到端 `+0.6%..+1.6%`）。精确 INT8 剪枝保持在 `M <= 8` 带宽受限区间；仅无验证与原子争用的 `DFlash2` top-k 路径在宽批场景下可另行评估 |
| 全图与轻量 kernel 级 SM120 PDL（`core-ops` / `projection-ops` / `recurrent-ops` / `attention-ops` / `draft-ops` 开启 `griddepcontrol` + `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`） | 仅在低占用单流 `c=1` decode 上减少 launch 间隙（27B TPOT `16.16 → 15.95 ms` 约 `-1.3%`，2B TPOT `2.72 → 2.65 ms` 约 `-2.6%`）；对高寄存器重型 MMA 与分块扫描 kernel（如 `proj_gemm_fp4_mma_*`、`rec_chunk_scan_mma`）加插 `griddepcontrol` 会使 prefill linear `+7.2%`、delta `+13.0%`；即便剔除全部 34 个重型 MMA/扫描 kernel 仅保留 155 个轻量/decode kernel，`cuLaunchKernelEx` 序列化开销与尾波 SM 争用仍导致 4K prefill TTFT `+3.4%`（`586.8 → 606.7 ms`）、MTP2 `+0.8%`、2B C16 `+5.3%`（TTFT `+15.1%`、TPOT `+4.3%`）。PDL 保持仅用于已验证的低占用专用链（`dense-gemv`、`expert-ops`、`block-residual-ops`、`hyper-ops`、`core_mlp_down_*`），不再默认铺开到通用图节点 |
| 低行宽（`M <= 8`）16-warp 融合 NVFP4 GEMV-`SwiGLU`（`proj_gemv_fp4_m{1,4,8}_swiglu`） | 为在单个 CTA 内凑满 16 输出元素的 FP4 量化组，需要 512 线程（16 warp）顺序读取 `gate` 与 `up` 两份权重并经 CTA 级 `__syncthreads()` 归约；`m8` 寄存器占用达 125 regs × 512 线程，退化为单 CTA/SM 驻留并丧失 4-warp（128 线程）分离 GEMV 的波次并行度。在 27B 推测验证（`mtp2`）上实测退化 `+6%..+16%`（`short` TPOT `17.13 → 18.18 ms`，`cold_4k` TPOT `14.79 → 17.22 ms`）。融合 `Gate/Up + SwiGLU + NVFP4 Quantize` 仅保留在张量核 MMA 区间（`M >= 9`，`proj_gemm_fp4_mma_m{16,32,64}_swiglu`），低行宽继续使用分离的 4-warp `proj_gemv_fp4_m{1,4,8}` + `proj_quantize_swiglu` |
| 展开 `core_ops.cu` 中 6 个 RMSNorm kernel 的 `float4` 寄存器缓存以消除 `128 B` 栈帧 | 编译期 `stack 128 → 0 B` 且维持 `0 B spill`，但寄存器占用普遍膨胀（如 `core_norm_fp4` `40 → 66`、`core_norm_fp8_row` `44 → 53`、`core_norm_fp8_block` `55 → 62`、`core_fusion_norm` `40 → 47`、`core_rms_norm` `48 → 52`）。RTX 5090 配对基准收益分化：4K prefill TTFT 降 `1.1%..1.3%`（`diagnose` TTFT `150.76 → 148.39 ms`、prefill `norm` `-2.7%`），但 `c=1` decode TPOT 普遍退化 `+0.35%..+0.51%`、`short` makespan 退化 `+0.44%..+0.47%`（`diagnose` decode `norm` `13.15 → 13.49 ms`，`+2.6%`）；`c=16` makespan `+0.26%`（TPOT `-4.76%`）。未过全路径无退化门，保留原有循环写法 |
