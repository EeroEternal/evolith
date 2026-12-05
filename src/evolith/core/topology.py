"""Vendor- and engine-agnostic GPU hardware topology introspection & precision tracks.

Keeps Evolith general across NVIDIA (SM90 / SM100 / SM120 / SM121), AMD (CDNA3/4),
and other accelerators by separating machine-probed physical invariants (compute unit
count, L2 size, P2P connectivity graph, NUMA islands, DMA copy engines, compiler
version) from target-specific optimization policies.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class PrecisionTrack(StrEnum):
    """Explicit admission track separating lossless swaps from lossy quantization (`AGENTS.md`)."""

    LOSSLESS = "lossless"
    CALIBRATED_LOSSY = "calibrated_lossy"


class LossyQualityGateSpec(BaseModel):
    """Dedicated quality contract required before admitting any `CALIBRATED_LOSSY` candidate."""

    max_top1_kl_divergence: float = Field(default=0.02, gt=0.0)
    max_ppl_delta: float = Field(default=0.05, gt=0.0)
    min_longctx_retrieval_acc: float = Field(default=0.98, ge=0.0, le=1.0)
    min_task_exact_match_ratio: float = Field(default=0.99, ge=0.0, le=1.0)

    def evaluate(
        self,
        *,
        measured_kl: float,
        measured_ppl_delta: float,
        measured_retrieval_acc: float = 1.0,
        measured_task_em_ratio: float = 1.0,
    ) -> tuple[bool, tuple[str, ...]]:
        reasons: list[str] = []
        if measured_kl > self.max_top1_kl_divergence:
            reasons.append(
                f"KL divergence {measured_kl:.5f} exceeds cap {self.max_top1_kl_divergence:.5f}"
            )
        if measured_ppl_delta > self.max_ppl_delta:
            reasons.append(f"PPL delta {measured_ppl_delta:.5f} exceeds cap {self.max_ppl_delta:.5f}")
        if measured_retrieval_acc < self.min_longctx_retrieval_acc:
            reasons.append(
                f"Long-context retrieval {measured_retrieval_acc:.4f} < {self.min_longctx_retrieval_acc:.4f}"
            )
        if measured_task_em_ratio < self.min_task_exact_match_ratio:
            reasons.append(
                f"Task exact-match ratio {measured_task_em_ratio:.4f} < {self.min_task_exact_match_ratio:.4f}"
            )
        return (len(reasons) == 0), tuple(reasons)


class LosslessKvCodecGateSpec(BaseModel):
    """Strict bit-exactness and compression contract for `LOSSLESS` KV-cache codecs (`P4`)."""

    min_compression_ratio: float = Field(default=1.15, gt=1.0)
    require_crc32_verification: bool = True

    def evaluate(
        self,
        *,
        mismatched_bytes: int,
        decode_err_flag: int = 0,
        crc32_verified: bool = True,
        measured_compression_ratio: float,
    ) -> tuple[bool, tuple[str, ...]]:
        reasons: list[str] = []
        if mismatched_bytes != 0:
            reasons.append(
                f"Lossless KV codec violated 0-ULP roundtrip ({mismatched_bytes} mismatched bytes)"
            )
        if decode_err_flag != 0:
            reasons.append(f"Lossless KV codec reported non-zero decode_err_flag={decode_err_flag}")
        if self.require_crc32_verification and not crc32_verified:
            reasons.append("Lossless KV codec missing CRC32 packet verification")
        if measured_compression_ratio < self.min_compression_ratio:
            reasons.append(
                f"KV compression ratio {measured_compression_ratio:.4f}x < {self.min_compression_ratio:.4f}x"
            )
        return (len(reasons) == 0), tuple(reasons)


class InterconnectTier(StrEnum):
    """Topology class derived purely from peer P2P graph and NUMA island layout."""

    SINGLE_DEVICE = "single_device"
    FULL_MESH_FABRIC = "full_mesh_fabric"  # NVSwitch / MNNVL / full xGMI / full PCIe switch
    ISLAND_P2P_DUAL_SOCKET = "island_p2p_dual_socket"  # e.g. 4+4 PCIe switch islands across 2 sockets
    PAIR_P2P_HOST_BRIDGED = "pair_p2p_host_bridged"  # e.g. (0,1),(2,3),(4,5),(6,7) PXB pairs + SHM
    HOST_MAPPED_ONLY = "host_mapped_only"  # Zero peer BAR1 P2P (`CNS` / IOMMU isolated)


class IslandTopologySpec(BaseModel):
    """Parallelism layout for a colocated pool or a disaggregated Prefill/Decode island."""

    island_id: str
    role: str = "colocated"  # "colocated" | "prefill" | "decode"
    dp_size: int = Field(default=1, ge=1)
    tp_size: int = Field(default=8, ge=1)
    pp_size: int = Field(default=1, ge=1)
    ep_size: int = Field(default=1, ge=1)
    numa_nodes: int = Field(default=1, ge=1)
    interconnect: str = "pcie_pxb_dual_numa"

    @property
    def world_size(self) -> int:
        return self.dp_size * self.tp_size * self.pp_size


class TopologySpec(BaseModel):
    """Deployment parallelism & interconnect specification decoupled from chip microarchitecture."""

    dp_size: int = Field(default=1, ge=1)
    tp_size: int = Field(default=8, ge=1)
    pp_size: int = Field(default=1, ge=1)
    ep_size: int = Field(default=1, ge=1)
    numa_nodes: int = Field(default=2, ge=1)
    interconnect: str = "pcie_pxb_dual_numa"
    decode_pipeline_1f1b: bool = False
    prefill_island: IslandTopologySpec | None = None
    decode_island: IslandTopologySpec | None = None
    kv_transfer_transport: str = "colocated"  # "colocated" | "rdma_rc" | "pcie_p2p" | "host_dram_ring"
    kv_transfer_gbps: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_disaggregated_pair(self) -> TopologySpec:
        if (self.prefill_island is None) != (self.decode_island is None):
            raise ValueError(
                "Disaggregated TopologySpec requires both `prefill_island` and `decode_island` to be set together"
            )
        if self.prefill_island is not None and self.kv_transfer_transport == "colocated":
            raise ValueError(
                "Disaggregated TopologySpec must specify a non-'colocated' `kv_transfer_transport`"
            )
        return self

    @property
    def is_disaggregated(self) -> bool:
        return self.prefill_island is not None and self.decode_island is not None

    @property
    def world_size(self) -> int:
        return self.dp_size * self.tp_size * self.pp_size

    @property
    def total_devices(self) -> int:
        if self.is_disaggregated:
            assert self.prefill_island is not None and self.decode_island is not None
            return self.prefill_island.world_size + self.decode_island.world_size
        return self.world_size

    def summary_tag(self) -> str:
        if self.is_disaggregated:
            assert self.prefill_island is not None and self.decode_island is not None
            p = self.prefill_island
            d = self.decode_island
            return (
                f"disagg[P:dp{p.dp_size}tp{p.tp_size}pp{p.pp_size}"
                f"+D:dp{d.dp_size}tp{d.tp_size}pp{d.pp_size}@{self.kv_transfer_transport}]"
            )
        parts: list[str] = []
        if self.dp_size > 1:
            parts.append(f"dp{self.dp_size}")
        if self.pp_size > 1:
            parts.append(f"pp{self.pp_size}")
        parts.append(f"tp{self.tp_size}")
        if self.ep_size > 1:
            parts.append(f"ep{self.ep_size}")
        return "".join(parts)


class HardwareTopologySnapshot(BaseModel):
    """Runtime-probed accelerator & interconnect facts for any GPU cluster node."""

    vendor: str = "nvidia"  # "nvidia" | "amd" | "ascend" | "other"
    arch_tag: str  # e.g. "sm120", "sm100", "sm90", "gfx942"
    device_name: str
    world_size: int = Field(default=1, ge=1)
    compute_units_per_device: int = Field( ge=1)  # SMs on NVIDIA, CUs on AMD
    l2_cache_bytes: int = Field(default=0, ge=0)
    persisting_l2_cache_max_bytes: int = Field(default=0, ge=0)
    shared_mem_per_block_optin_bytes: int = Field(default=0, ge=0)
    vram_bytes: int = Field(default=0, ge=0)
    numa_islands: tuple[tuple[int, ...], ...] = ()
    peer_p2p_matrix: tuple[tuple[bool, ...], ...] = ()
    has_dma_copy_engine: bool = True
    unified_memory: bool = False
    high_speed_fabric: bool = False  # True when NVLink / NVSwitch / xGMI is present
    green_context_supported: bool = False  # Hardware CU/SM partitioning (CUDA 13 GreenCtx / ROCm CU mask)
    min_sm_partition_size: int = Field(default=0, ge=0)
    sm_coscheduled_alignment: int = Field(default=0, ge=0)
    vmm_peer_arena_supported: bool = False  # Fixed-VA cuMemCreate/cuMemMap POSIX-FD peer arena
    vmm_granularity_bytes: int = Field(default=0, ge=0)
    toolchain_version: str = ""  # e.g. "cuda-13.0", "cuda-12.9", "rocm-6.3"

    @model_validator(mode="after")
    def _validate_matrix(self) -> HardwareTopologySnapshot:
        if self.peer_p2p_matrix:
            if len(self.peer_p2p_matrix) != self.world_size or any(
                len(row) != self.world_size for row in self.peer_p2p_matrix
            ):
                raise ValueError(
                    f"peer_p2p_matrix must have shape ({self.world_size}, {self.world_size})"
                )
        return self

    def all_to_all_p2p_supported(self) -> bool:
        if self.world_size <= 1:
            return True
        if not self.peer_p2p_matrix:
            return False
        for i in range(self.world_size):
            for j in range(self.world_size):
                if i != j and not self.peer_p2p_matrix[i][j]:
                    return False
        return True

    def p2p_connected_components(self) -> tuple[tuple[int, ...], ...]:
        """Return symmetric P2P connected components among `[0 .. world_size - 1]`."""
        if not self.peer_p2p_matrix:
            return tuple((r,) for r in range(self.world_size))
        visited: set[int] = set()
        groups: list[tuple[int, ...]] = []
        for start in range(self.world_size):
            if start in visited:
                continue
            comp: set[int] = {start}
            queue = [start]
            visited.add(start)
            while queue:
                cur = queue.pop()
                for peer in range(self.world_size):
                    if (
                        peer not in visited
                        and self.peer_p2p_matrix[cur][peer]
                        and self.peer_p2p_matrix[peer][cur]
                    ):
                        visited.add(peer)
                        comp.add(peer)
                        queue.append(peer)
            groups.append(tuple(sorted(comp)))
        return tuple(groups)

    def classify_interconnect(self) -> InterconnectTier:
        if self.world_size <= 1:
            return InterconnectTier.SINGLE_DEVICE
        if self.all_to_all_p2p_supported():
            return InterconnectTier.FULL_MESH_FABRIC
        comps = self.p2p_connected_components()
        max_comp = max(len(c) for c in comps)
        if max_comp <= 1:
            return InterconnectTier.HOST_MAPPED_ONLY
        if max_comp == 2:
            return InterconnectTier.PAIR_P2P_HOST_BRIDGED
        return InterconnectTier.ISLAND_P2P_DUAL_SOCKET

    def slow_ring_hops_mask(self) -> int:
        """Bitmask of rank-order ring hops `h -> (h + 1) % W` that cross NUMA islands."""
        if self.world_size <= 1 or len(self.numa_islands) <= 1:
            return 0
        rank_to_island: dict[int, int] = {}
        for idx, island in enumerate(self.numa_islands):
            for r in island:
                rank_to_island[r] = idx
        mask = 0
        for hop in range(self.world_size):
            nxt = (hop + 1) % self.world_size
            if rank_to_island.get(hop, -1) != rank_to_island.get(nxt, -1):
                mask |= 1 << hop
        return mask

    def collective_guidance_notes(self) -> tuple[str, ...]:
        """Derive hardware-grounded constraints & guidance for Proposer / Campaign planners."""
        notes: list[str] = []
        tier = self.classify_interconnect()
        comps = self.p2p_connected_components()
        if tier == InterconnectTier.PAIR_P2P_HOST_BRIDGED:
            notes.append(
                f"All-to-all BAR1 IPC is unavailable across {self.world_size} ranks "
                f"(P2P components={comps}); full-group CUDA IPC collectives will fail. "
                "Prefer pair-IPC + NUMA-pinned host-mapped DMA/Copy-Engine or PP across islands."
            )
        elif tier == InterconnectTier.HOST_MAPPED_ONLY:
            notes.append(
                "Zero peer BAR1 P2P detected; require host-mapped SHM / DMA Copy-Engine or PP."
            )
        elif tier == InterconnectTier.ISLAND_P2P_DUAL_SOCKET:
            notes.append(
                f"Island P2P topology ({comps}); use hierarchical two-stage island collectives "
                "to cut cross-socket traffic."
            )
        if len(self.numa_islands) >= 2:
            notes.append(
                f"Multi-NUMA islands {self.numa_islands} (slow_ring_hops_mask=0x{self.slow_ring_hops_mask():x}); "
                "two-stage island relay reduces cross-socket AG/RS traffic by up to 4x."
            )
        if self.has_dma_copy_engine and not self.high_speed_fabric and self.world_size > 1:
            notes.append(
                "Hardware DMA Copy Engine available on non-NVSwitch fabric: offload large-payload "
                "collectives to CE so SMs remain free for GEMM/TBO overlap."
            )
        if self.shared_mem_per_block_optin_bytes >= 65536:
            smem_kb = self.shared_mem_per_block_optin_bytes // 1024
            notes.append(
                f"Per-block opt-in shared memory = {smem_kb} KiB: stage intermediate decode "
                "activations on-chip across producer/consumer epilogues to avoid HBM/GDDR round-trips."
            )
        if self.persisting_l2_cache_max_bytes > 0:
            l2_p_mib = self.persisting_l2_cache_max_bytes / (1024 * 1024)
            notes.append(
                f"Persisting L2 cache window cap = {l2_p_mib:.1f} MiB: pin small high-reuse decode "
                "projections or collective ring buffers in L2 while keeping streaming loads bypass-cached."
            )
        if self.green_context_supported and self.min_sm_partition_size > 0:
            align = max(1, self.sm_coscheduled_alignment or self.min_sm_partition_size)
            notes.append(
                f"Hardware compute-unit partitioning supported (min_partition={self.min_sm_partition_size}, "
                f"coscheduled_align={align} out of {self.compute_units_per_device}): isolate TBO/async "
                "collective streams in a small partition only where empirically faster than shared scheduling."
            )
        if self.vmm_peer_arena_supported:
            gran_mib = (
                f"{self.vmm_granularity_bytes / (1024 * 1024):.1f} MiB"
                if self.vmm_granularity_bytes > 0
                else "driver-default"
            )
            notes.append(
                f"VMM POSIX-FD peer arena supported (granularity={gran_mib}): map P2P-connected peer "
                "buffers at fixed virtual addresses via cuMemCreate/cuMemMap while preserving SHM fallback "
                "across non-P2P hops."
            )
        return tuple(notes)
