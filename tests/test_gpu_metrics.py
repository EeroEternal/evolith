import importlib.util
from pathlib import Path

import pytest


def load_gpu_metrics():
    path = Path(__file__).resolve().parents[1] / "deploy/agentic/gpu_metrics.py"
    spec = importlib.util.spec_from_file_location("agentic_gpu_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_render_metrics_maps_gpu_to_model():
    gpu_metrics = load_gpu_metrics()
    rendered = gpu_metrics.render_metrics(
        "0, 82, 22000, 24576, 65\n1, 12, 1000, 24576, 40\n", "chat"
    )
    assert (
        'nebula_node_gpu_engine_info{gpu_index="0",model_uid="chat",replica_id="0"} 1' in rendered
    )
    assert 'nebula_node_gpu_utilization{gpu_index="0"} 82' in rendered
    assert 'nebula_node_gpu_memory_used_mb{gpu_index="1"} 1000' in rendered
    assert 'nebula_node_gpu_temperature{gpu_index="1"} 40' in rendered


def test_render_metrics_rejects_invalid_uid():
    gpu_metrics = load_gpu_metrics()
    with pytest.raises(ValueError):
        gpu_metrics.render_metrics("0, 1, 1, 1, 1\n", "Bad/UID")
