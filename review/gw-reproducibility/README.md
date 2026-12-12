# GW 并行复现性审阅

建议先看 [LibRPA 两次提交的合并差异](https://github.com/bhjia-phys/LibRPA/compare/5c5214d259cb91ad8e84b7a8277a12f44fdfe89c...740aed51fbcb29de11dcce34cd863c2e94b4f423)，再看下方的 Si 4×4×4 实验。两个版本的验证目标和适用范围不同。

## 已提交的修复

| 仓库 | 代码 | 作用 |
|---|---|---|
| LibRPA | [5c2c5334](https://github.com/bhjia-phys/LibRPA/commit/5c2c533438e735485dd9d3d0b0c536f1054e35f3) | 在 QSGW 作用域内启用按发送 rank 归并。保留异步收包和原有消息。 |
| LibRPA | [740aed51](https://github.com/bhjia-phys/LibRPA/commit/740aed51fbcb29de11dcce34cd863c2e94b4f423) | 按 k 顺序累加 G，调整周期等价的 RI 系数归属，接入 LibRI 线程修复，并在 G₀W₀ 入口启用有序归并。 |
| LibComm | [f1612cf](https://github.com/bhjia-phys/LibComm/commit/f1612cf13f65671d852413976b6fd01d283b8594) | 在 `Copy_merge` 模式下可选地按来源暂存并归并。基于 `12457e7`，包含 LibRPA 原有的显式等待改动。 |
| LibRI | [f9a0922](https://github.com/bhjia-phys/LibRI/commit/f9a09227c4d06c56fcddbb85dabefb297a7b45ff) | CPU 细粒度收缩路径保留并行乘法，按物理迭代顺序累加。基于 `589f6f8`。 |

两份依赖库 fork 改动后的 4 个头文件，均与 LibRPA 的[固定依赖补丁](../../thirdparty/patches)应用结果逐字节相同。使用 LibRPA 管理的依赖时无需重复应用。外部 LibComm 需要提供 `LIBCOMM_HAS_SCOPED_COPY_MERGE_RANK_ORDER`，外部 LibRI 需要等效的收缩修复。三项回归覆盖 [MPI 乱序收包](../../src/test/test_copy_merge_rank_order.cpp)、[LibRI 线程数变化](../../src/test/test_libri_ordered_contractions.cpp)和[周期平移归属](../../driver/test/test_periodic_cs_owners.cpp)。

此分支保留实测基线 `5c5214d2`。整理时 AESM-Group/LibRPA 的 `master` 已前进到 `d6c1f5dc`，其中包含新的 Wc 任务分配逻辑。移植时需要重新核查这些路径。

[官方 Si 3×3×3 结果](si-k333.json)中，7 种布局各自复跑均有 5 份文件匹配。跨布局最大 mesh 差为 5.00222×10⁻¹² eV。仅凭这两个 LibRPA 提交，尚不能宣称跨布局逐位一致。

## 历史 Si 4×4×4 实验

这里记录从同一第 1 步 checkpoint 独立计算第 2 步的结果。保留 16 个频率节点和原有 Mode B 延拓，每次对照 208 个 mesh 态和 5,226 个 path 态。参照为历史版单进程、OpenMP 单线程、MKL 单线程。比较的 5 份文件为能谱、矩阵、迭代记录、混合记录和二进制 checkpoint。

| 阶段 | MPI × OpenMP × MKL | mesh 最大差 (eV) | path 最大差 (eV) | 与参照匹配 |
|---|---|---:|---:|---:|
| `joint` 调整收缩、Wc 和自能投影 | 4×1×1 | 0 | 1.39266×10⁻¹² | 2/5 |
| `zero` 加入 EXX 投影 | 4×1×1 | 0 | 0 | 5/5 |
| 同一 `zero` 二进制，只改 MKL | 4×1×2，两次 | 4.64994×10⁻⁷ | 7.25349×10⁻⁵ | 1/5 |
| `limit` 再加入局部 MKL 控制 | 1×4×1、2×2×1、4×1×1、4×1×2（两次）、4×2×2 | 0 | 0 | 5/5 |

未加局部控制时，MKL=2 两次运行彼此的 5 份哈希相同，换线程数后出现稳定偏移。加入控制后，6 次运行使用同一二进制，15 对比较均逐位匹配。旧版 joint 追加的单进程运行超时，未纳入统计。单线程参照来自此前完成的独立计算。

[查看逐次哈希、差值、墙钟秒数和逐 rank 峰值 RSS（KiB）](si-k444.json)。共享节点上的单次耗时不用于推断性能无损。可在仓库根目录运行 `python review/gw-reproducibility/verify.py` 复核归档数字及哈希之间的关系。脚本只检查摘要，原始输入、波函数及 checkpoint 未上传。

## 实验补丁的顺序和边界

下列文件仅供审阅，构建系统不会自动应用。历史源码为 `1b30ecb1` 加当时的本地物理改动及有序 MPI 归并，包含旧版 LibRI。不要直接应用到当前开发分支。补丁在历史源码对应文件统一为 LF 后按顺序做过正向和逆向应用检查。

1. [Green 函数](historical/01-green.patch) 按 k 点顺序合并。
2. [旧版 LibRI](historical/02-ordered-libri.patch) 固定 CPU 线程收缩的累加顺序。
3. [跨进程分配](historical/03-layout.patch) 将输出原子对、Wc 的 q 点和相关自能的 k 点交给独立 rank。
4. [EXX 投影](historical/04-path-exx.patch) 对单个 k 点用完整矩阵进行两次 GEMM。
5. [oneMKL 局部控制](historical/05-local-mkl.patch) 在 `cal_Sigmas()` 与 `cal_Hs()` 的调用线程临时设置 MKL 内部线程数为 1，随后恢复。

实测使用保留开关、关闭输入替换的实验构建。归档补丁移除了诊断代码，尚待独立重编译和配对性能测试。按 q 分配的原型限定 8 个 q 点、16 个频率、最多 8 ranks 和小型 CPU 矩阵。跨布局测试引入了额外的数据重分布。后续需评估负载均衡、通信量和大体系性能，重新验证官方算例及其他体系。
