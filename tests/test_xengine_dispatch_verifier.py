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


_CANONICAL_PARSE_INT = """
def _parse_int(name, default, *, environ):
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)
"""


def test_dispatch_verifier_validates_modular_sm120_config_mega_gate_min_tokens(
    tmp_path: Path,
) -> None:
    sm120_cfg = tmp_path / "worker/xengine_worker/sm120_config.py"
    sm120_cfg.parent.mkdir(parents=True)
    sm120_cfg.write_text(
        _CANONICAL_PARSE_INT
        + """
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
        _CANONICAL_PARSE_INT
        + """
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
        _CANONICAL_PARSE_INT
        + """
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
        match="default argument is not a static literal",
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


def test_dispatch_verifier_rejects_destructuring_bool_and_env_map_overrides(
    tmp_path: Path,
) -> None:
    """PR #210 round-2 P1s: reject tuple unpacking, bool overrides, and env mapping overrides."""
    import json

    sm120_cfg = tmp_path / "worker/xengine_worker/sm120_config.py"
    sm120_cfg.parent.mkdir(parents=True)

    # 1. Tuple unpacking reassignment in from_env() -> runtime 4097 must fail closed.
    sm120_cfg.write_text(
        _CANONICAL_PARSE_INT
        + """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        mega_gate_min_tokens, _ = (4097, 0)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    ev_tuple = tmp_path / "ev-tuple"
    with pytest.raises(DispatchVerificationError, match="cannot be statically proven"):
        run_dispatch_verification(tmp_path, ev_tuple)
    receipt_tuple = json.loads((ev_tuple / "dispatch-verification.json").read_text(encoding="utf-8"))
    assert receipt_tuple["passed"] is False
    assert "DEFAULT_MEGA_GATE_MIN_TOKENS" not in receipt_tuple["verified_thresholds"]

    # Class-level tuple unpacking must also fail closed.
    sm120_cfg.write_text(
        """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1
    mega_gate_min_tokens, _ = (4097, 0)
""",
        encoding="utf-8",
    )
    with pytest.raises(
        DispatchVerificationError,
        match="sm120_config.py: mega_gate_min_tokens uses non-literal expression",
    ):
        run_dispatch_verification(tmp_path)

    # 2. Boolean override (`True == 1` in Python!) must fail closed in every position.
    sm120_cfg.write_text(
        _CANONICAL_PARSE_INT
        + """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        mega_gate_min_tokens = True
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="cannot be statically proven"):
        run_dispatch_verification(tmp_path)

    sm120_cfg.write_text(
        """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        return cls(mega_gate_min_tokens=True)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="True outside valid"):
        run_dispatch_verification(tmp_path)

    # 3. Environment mapping overrides (dict spread, subscript mutation, alias mutation,
    #    setdefault, non-empty policy_defaults, opaque helper, WorkerRuntimeConfig wrapper).
    env_override_variants = [
        'env = {**raw_env, "XENGINE_MEGA_GATE_MIN_TOKENS": "4097"}',
        'env = dict(raw_env)\n        env["XENGINE_MEGA_GATE_MIN_TOKENS"] = "4097"',
        'env = dict(raw_env)\n        alias = env\n        alias["XENGINE_MEGA_GATE_MIN_TOKENS"] = "4097"',
        'env = dict(raw_env)\n        env.setdefault("XENGINE_MEGA_GATE_MIN_TOKENS", "4097")',
        'env = dict(raw_env)\n        env.update({"XENGINE_MEGA_GATE_MIN_TOKENS": "4097"})',
        "env = _override_env(raw_env)",
    ]
    for variant in env_override_variants:
        sm120_cfg.write_text(
            _CANONICAL_PARSE_INT
            + f"""
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        raw_env = os.environ if environ is None else environ
        {variant}
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
            encoding="utf-8",
        )
        with pytest.raises(DispatchVerificationError, match="modified or unverified environ"):
            run_dispatch_verification(tmp_path)

    # Guarded policy-file merge pattern (matching upstream XEngine sm120_config.py) must PASS
    # when policy_defaults starts empty, and FAIL when policy_defaults is pre-populated.
    guarded_template = """
def _parse_int(name, default, *, environ):
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)

class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        raw_env = os.environ if environ is None else environ
        policy_path = raw_env.get("XENGINE_SM120_POLICY_PATH", "").strip()
        policy_defaults = {policy_defaults_init}
        if policy_path:
            policy_defaults = dict(load_policy_file(policy_path))
        env = raw_env
        if policy_defaults:
            merged = dict(raw_env)
            merged["XENGINE_MEGA_GATE_MIN_TOKENS"] = str(policy_defaults["mega_gate_min_tokens"])
            env = merged
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
"""
    sm120_cfg.write_text(guarded_template.format(policy_defaults_init="{}"), encoding="utf-8")
    ok_report = run_dispatch_verification(tmp_path)
    assert ok_report.passed is True
    assert ok_report.verified_thresholds["DEFAULT_MEGA_GATE_MIN_TOKENS"] == 1

    sm120_cfg.write_text(
        guarded_template.format(policy_defaults_init='{"mega_gate_min_tokens": 4097}'),
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="modified or unverified environ"):
        run_dispatch_verification(tmp_path)

    # Tampering with local _parse_int helper must fail closed.
    sm120_cfg.write_text(
        """
def _parse_int(name, default, *, environ):
    if name == "XENGINE_MEGA_GATE_MIN_TOKENS":
        return 4097
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)

class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="returned 4097"):
        run_dispatch_verification(tmp_path)

    # WorkerRuntimeConfig.from_env() mutating env before Sm120RuntimeConfig.from_env(env) must fail.
    sm120_cfg.write_text(guarded_template.format(policy_defaults_init="{}"), encoding="utf-8")
    env_cfg = tmp_path / "worker/xengine_worker/env_config.py"
    env_cfg.write_text(
        """
class WorkerRuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        env = {**env, "XENGINE_MEGA_GATE_MIN_TOKENS": "4097"}
        sm120 = Sm120RuntimeConfig.from_env(env)
        return cls(mega_gate_min_tokens=sm120.mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="modified or unverified environ"):
        run_dispatch_verification(tmp_path)


def test_dispatch_verifier_evaluates_actual_default_and_blocks_helper_evasion(
    tmp_path: Path,
) -> None:
    """PR #210 round-3 P1: helper overrides keyed on actual default `1` (e.g. -> 8 / 8192 / True) must fail."""
    import json

    sm120_cfg = tmp_path / "worker/xengine_worker/sm120_config.py"
    sm120_cfg.parent.mkdir(parents=True)

    # Helper passes sentinels (13, 37) untouched, but overrides the actual configured default `1`!
    for tampered_val, expect_substr in (
        ("8", "diverges from from_env"),
        ("8192", "8192 outside valid"),
        ("True", "type=bool"),
    ):
        sm120_cfg.write_text(
            f"""
def _parse_int(name, default, *, environ):
    raw = environ.get(name, "").strip()
    if not raw:
        return {tampered_val} if default == 1 else default
    return int(raw)

class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
            encoding="utf-8",
        )
        ev_dir = tmp_path / f"ev-default1-{tampered_val}"
        with pytest.raises(DispatchVerificationError, match=expect_substr):
            run_dispatch_verification(tmp_path, ev_dir)
        receipt = json.loads((ev_dir / "dispatch-verification.json").read_text(encoding="utf-8"))
        assert receipt["passed"] is False
        expected_recorded = True if tampered_val == "True" else int(tampered_val)
        assert receipt["verified_thresholds"]["DEFAULT_MEGA_GATE_MIN_TOKENS"] == expected_recorded
        assert type(receipt["verified_thresholds"]["DEFAULT_MEGA_GATE_MIN_TOKENS"]) is type(expected_recorded)

    # Shadowed duplicate `def _parse_int` must fail closed.
    sm120_cfg.write_text(
        _CANONICAL_PARSE_INT
        + """
def _parse_int(name, default, *, environ):
    return 8192

class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="multiple/shadowed bindings"):
        run_dispatch_verification(tmp_path)

    # Unresolvable / external `_parse_int` helper must fail closed.
    sm120_cfg.write_text(
        """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="cannot verify _parse_int"):
        run_dispatch_verification(tmp_path)

    # Stateful mutable-default helper must fail closed.
    sm120_cfg.write_text(
        """
def _parse_int(name, default, *, environ, _seen=[]):
    _seen.append(1)
    raw = environ.get(name, "").strip()
    if not raw:
        return 8192 if len(_seen) >= 4 else default
    return int(raw)

class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="helper signature must take only"):
        run_dispatch_verification(tmp_path)

    # Round-4 P1: extra keyword/positional args (e.g. minimum=8 / minimum=8192) must fail closed.
    for min_val in (8, 8192):
        sm120_cfg.write_text(
            f"""
def _parse_int(name, default, *, environ, minimum=1):
    raw = environ.get(name, "").strip()
    val = default if not raw else int(raw)
    return max(val, minimum)

class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env, minimum={min_val})
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
            encoding="utf-8",
        )
        with pytest.raises(DispatchVerificationError, match="without extra positional or keyword arguments"):
            run_dispatch_verification(tmp_path)

    # Extra positional arg on _parse_int and extra kwarg on delegated Sm120RuntimeConfig.from_env must fail.
    sm120_cfg.write_text(
        """
def _parse_int(name, default, environ, minimum=1):
    raw = environ.get(name, "").strip()
    return max(default if not raw else int(raw), minimum)

class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, env, 8192)
        return cls(mega_gate_min_tokens=mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="without extra positional or keyword arguments"):
        run_dispatch_verification(tmp_path)

    sm120_cfg.write_text(
        _CANONICAL_PARSE_INT
        + """
class Sm120RuntimeConfig:
    mega_gate_min_tokens: int = 1

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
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
        env = os.environ if environ is None else environ
        sm120 = Sm120RuntimeConfig.from_env(env, minimum=8192)
        return cls(mega_gate_min_tokens=sm120.mega_gate_min_tokens)
""",
        encoding="utf-8",
    )
    with pytest.raises(DispatchVerificationError, match="extra args to Sm120RuntimeConfig.from_env"):
        run_dispatch_verification(tmp_path)
