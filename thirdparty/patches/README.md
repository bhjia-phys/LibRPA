# Third-party patches

Local patches cover small, focused changes. Upstream changes are preferred for dependencies that we maintain and for large changes.
The [local patch policy](../../docs/develop/thirdparty.md#local-patch-for-upstream) describes their scope and maintenance.

Patch paths are relative to each upstream archive's top-level directory and use `-p1`.
Each patch retains the upstream license. Upstream submission status for the existing patches below is not recorded.

| Patch | Purpose |
| --- | --- |
| LibComm/0001-wait-for-receive-task.patch | Wait explicitly for the receive task, which avoids the unused-result warning of `std::async`. |
| LibComm/0002-optional-rank-ordered-copy-merge.patch | Allow QSGW to fold overlapping tensor keys in source-rank order while keeping the asynchronous MPI exchange. |
| LibRI/0001-deterministic-threaded-contractions.patch | Compute independent CPU tensor contractions in parallel and accumulate their contributions in physical loop order. |
| ELPA/0001-macos-thread-affinity.patch | Avoid Linux CPU-affinity APIs on macOS. |
| greenX/0001-librpa-build-integration.patch | Select LibRPA components, use relative install paths, and preserve compiler-specific flags. |
| [LibDDLA/0001-macos-cpu-portability.patch](LibDDLA/0001-macos-cpu-portability.patch) | On macOS, resolve optional BLAS thread controls at runtime and label the fallback resource counters as process-wide. |

cereal uses unmodified upstream headers. The managed LibRI patch covers its
CPU fine-grained contraction path. An externally supplied LibRI target needs
equivalent changes to reproduce the same threaded sums. GW exact-key MPI
accumulation also needs the ordered-merge capability from LibComm.
LibDDLA uses its release
archive with the portability patch above. Compatibility requirements are in
[third-party maintenance](../../docs/develop/thirdparty.md#backend-dependency-compatibility).
