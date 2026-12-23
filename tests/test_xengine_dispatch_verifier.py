from __future__ import annotations

from pathlib import Path

import pytest

from evolith.xengine.dispatch_verifier import (
    DispatchVerificationError,
    run_dispatch_verification,
)


def test_dispatch_verifier_proves_real_upstream_xengine_selectors_and_thresholds(
    tmp_path: Path,
) -> None:
    upstream_root = Path(__file__).resolve().parents[1] / "targets/xengine/upstream"
    if not upstream_root.is_dir():
        pytest.skip("targets/xengine/upstream not cloned in test environment")

    report = run_dispatch_verification(upstream_root, tmp_path / "evidence")
    assert report.passed is True
    # 128 max_buckets * 3 out-of-range + sum(1..128)=8256 = 8640 pairs
    assert report.checked_pairs >= 8640
    assert "worker/xengine_worker/shm_bridge.py:select_decode_bucket" in report.verified_selectors
    assert report.verified_thresholds["DEFAULT_MEGA_GATE_MIN_TOKENS"] in (1, 32)
    assert report.verified_thresholds["DEFAULT_ONE_SHOT_MAX_VECS"] == 4096
    assert (tmp_path / "evidence/dispatch-verification.json").is_file()


def test_dispatch_verifier_accepts_finer_runner_bucket_ladder(tmp_path: Path) -> None:
    dsv41 = tmp_path / "worker/xengine_worker/models/deepseek_v41_sm120.py"
    dsv41.parent.mkdir(parents=True)
    dsv41.write_text(
        """
DSV41_DECODE_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)

def _select_decode_bucket(num_seqs: int, max_bucket: int = 128) -> int:
    if num_seqs <= 0 or num_seqs > max_bucket:
        raise ValueError("out of range")
    for b in DSV41_DECODE_BUCKETS:
        if b >= num_seqs and b <= max_bucket:
            return b
    return max_bucket
""",
        encoding="utf-8",
    )

    report = run_dispatch_verification(tmp_path)
    assert report.passed is True
    assert report.checked_pairs == 8640
    assert "worker/xengine_worker/models/deepseek_v41_sm120.py:_select_decode_bucket" in report.verified_selectors


def test_dispatch_verifier_rejects_broken_bucket_selector_and_unaligned_shm_vecs(
    tmp_path: Path,
) -> None:
    dsv41 = tmp_path / "worker/xengine_worker/models/deepseek_v41_sm120.py"
    dsv41.parent.mkdir(parents=True)
    # Bug: returns bucket > max_bucket when max_bucket=20 and num_seqs=18 -> returns 32!
    dsv41.write_text(
        """
DSV41_DECODE_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)

def _select_decode_bucket(num_seqs: int, max_bucket: int = 128) -> int:
    if num_seqs <= 0 or num_seqs > max_bucket:
        raise ValueError("out of range")
    for b in DSV41_DECODE_BUCKETS:
        if b >= num_seqs:
            return b
    return max_bucket
""",
        encoding="utf-8",
    )
    shm_ar = tmp_path / "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    shm_ar.parent.mkdir(parents=True)
    shm_ar.write_text("DEFAULT_ONE_SHOT_MAX_VECS = 4099\n", encoding="utf-8")

    with pytest.raises(DispatchVerificationError) as exc_info:
        run_dispatch_verification(tmp_path, tmp_path / "ev-fail")

    msg = str(exc_info.value)
    assert "violates bounds" in msg
    assert "divisible by 8" in msg


def test_dispatch_verifier_blocks_dunder_escape_and_imports_in_selector(
    tmp_path: Path,
) -> None:
    dsv41 = tmp_path / "worker/xengine_worker/models/deepseek_v41_sm120.py"
    dsv41.parent.mkdir(parents=True)
    dsv41.write_text(
        """
DSV41_DECODE_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)

def _select_decode_bucket(num_seqs: int, max_bucket: int = 128) -> int:
    _ = ().__class__.__bases__
    return max_bucket
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="crashed"):
        run_dispatch_verification(tmp_path)


def test_dispatch_verifier_validates_modular_sm120_config_mega_gate_min_tokens(
    tmp_path: Path,
) -> None:
    sm120_cfg = tmp_path / "worker/xengine_worker/sm120_config.py"
    sm120_cfg.parent.mkdir(parents=True)
    sm120_cfg.write_text(
        """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=environ)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    env_cfg = tmp_path / "worker/xengine_worker/env_config.py"
    env_cfg.write_text(
        """
class WorkerRuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        sm120 = Sm120RuntimeConfig.from_env(environ)
        return cls(mega_gate_min_tokens=sm120.mega_gate_min_tokens)
""",
        encoding="utf-8",
    )

    report = run_dispatch_verification(tmp_path)
    assert report.passed is True
    assert report.verified_thresholds["DEFAULT_MEGA_GATE_MIN_TOKENS"] == 1
    assert report.verified_thresholds["sm120_config.py:mega_gate_min_tokens"] == 1
    assert report.verified_thresholds["sm120_config.py:from_env.mega_gate_min_tokens"] == 1
    assert report.verified_thresholds["env_config.py:mega_gate_min_tokens"] == 1
    assert report.verified_thresholds["env_config.py:from_env.mega_gate_min_tokens"] == 1

    # Out-of-bounds class field default in Sm120RuntimeConfig must fail closed.
    sm120_cfg.write_text(
        "class Sm120RuntimeConfig:\n    mega_gate_min_tokens: int = 0\n",
        encoding="utf-8",
    )
    with pytest.raises(
        DispatchVerificationError, match="sm120_config.py: mega_gate_min_tokens=0 outside valid"
    ):
        run_dispatch_verification(tmp_path)


def test_dispatch_verifier_rejects_from_env_runtime_default_override_and_drift(
    tmp_path: Path,
) -> None:
    """PR #210 P1 #1: out-of-range or drifted from_env() default must fail closed."""
    sm120_cfg = tmp_path / "worker/xengine_worker/sm120_config.py"
    sm120_cfg.parent.mkdir(parents=True)
    sm120_cfg.write_text(
        """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 4097, environ=environ)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    ev_dir = tmp_path / "ev-from-env-4097"
    with pytest.raises(DispatchVerificationError, match="4097 outside valid"):
        run_dispatch_verification(tmp_path, ev_dir)

    import json

    receipt = json.loads((ev_dir / "dispatch-verification.json").read_text(encoding="utf-8"))
    assert receipt["passed"] is False
    assert receipt["verified_thresholds"]["DEFAULT_MEGA_GATE_MIN_TOKENS"] == 4097
    assert receipt["verified_thresholds"]["sm120_config.py:from_env.mega_gate_min_tokens"] == 4097

    # Also reject silent class-vs-from_env drift even when both are in-range (1 vs 8).
    sm120_cfg.write_text(
        """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 8, environ=environ)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="diverges from from_env"):
        run_dispatch_verification(tmp_path)

    # Also reject direct **kwargs unpacking or non-constructor return in from_env().
    sm120_cfg.write_text(
        """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        return cls(**{"mega_gate_min_tokens": 4097})
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="unpacks \\*\\*kwargs"):
        run_dispatch_verification(tmp_path)


def test_dispatch_verifier_rejects_non_literal_threshold_expressions(
    tmp_path: Path,
) -> None:
    """PR #210 P1 #2: non-literal target fields (e.g. `4096 + 1`) must fail closed."""
    sm120_cfg = tmp_path / "worker/xengine_worker/sm120_config.py"
    sm120_cfg.parent.mkdir(parents=True)
    sm120_cfg.write_text(
        "class Sm120RuntimeConfig:\n    mega_gate_min_tokens: int = 4096 + 1\n",
        encoding="utf-8",
    )
    with pytest.raises(
        DispatchVerificationError,
        match="sm120_config.py: mega_gate_min_tokens uses non-literal expression",
    ):
        run_dispatch_verification(tmp_path)

    # Non-literal default inside from_env() must also fail closed.
    sm120_cfg.write_text(
        """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 4096 + 1, environ=environ)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(
        DispatchVerificationError,
        match="from_env\\(\\) default for XENGINE_MEGA_GATE_MIN_TOKENS is not a static literal",
    ):
        run_dispatch_verification(tmp_path)

    # Non-literal module-level threshold in shm_allreduce.py must also fail closed.
    sm120_cfg.unlink()
    shm_ar = tmp_path / "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    shm_ar.parent.mkdir(parents=True)
    shm_ar.write_text("DEFAULT_ONE_SHOT_MAX_VECS = 4096 + 8\n", encoding="utf-8")
    with pytest.raises(
        DispatchVerificationError,
        match="shm_allreduce.py: DEFAULT_ONE_SHOT_MAX_VECS uses non-literal expression",
    ):
        run_dispatch_verification(tmp_path)
