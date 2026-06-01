"""Tests for production validator."""

import tempfile
from pathlib import Path

import pytest

try:
    import torch
    from torch import nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from turboquant import (
    CompressionValidation,
    InferenceMetrics,
    ProductionReport,
)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
class TestProductionValidator:
    """Test production validator components."""

    def test_inference_metrics(self):
        """Test InferenceMetrics dataclass."""
        metrics = InferenceMetrics(
            latency_ms=100.5,
            memory_mb=512.0,
            tokens_per_second=10.0,
            output_length=50,
            quality_score=0.95,
        )

        assert metrics.latency_ms == 100.5
        assert metrics.quality_score == 0.95

    def test_compression_validation(self):
        """Test CompressionValidation dataclass."""
        validation = CompressionValidation(
            original_size_gb=14.5,
            compressed_size_gb=1.8,
            compression_ratio=8.06,
            load_time_original_s=145.0,
            load_time_compressed_s=18.0,
            load_time_speedup=8.06,
            memory_reduction_percent=87.6,
        )

        assert validation.compression_ratio == 8.06
        assert validation.memory_reduction_percent == 87.6

    def test_production_report(self):
        """Test ProductionReport dataclass."""
        compression = CompressionValidation(
            original_size_gb=14.5,
            compressed_size_gb=1.8,
            compression_ratio=8.06,
            load_time_original_s=145.0,
            load_time_compressed_s=18.0,
            load_time_speedup=8.06,
            memory_reduction_percent=87.6,
        )

        metrics = [
            InferenceMetrics(
                latency_ms=100.0,
                memory_mb=512.0,
                tokens_per_second=10.0,
                output_length=50,
                quality_score=0.95,
            )
        ]

        report = ProductionReport(
            model_name="test-model",
            bits=2,
            compression=compression,
            inference_metrics=metrics,
            quality_metrics={"similarity": 0.95},
            stress_test_results={"iterations": 10, "successful": 10},
            timestamp="2024-01-01 00:00:00",
            status="PASS",
            issues=[],
        )

        assert report.status == "PASS"
        assert len(report.issues) == 0

    def test_production_report_save_load(self):
        """Test saving and loading production report."""
        compression = CompressionValidation(
            original_size_gb=14.5,
            compressed_size_gb=1.8,
            compression_ratio=8.06,
            load_time_original_s=145.0,
            load_time_compressed_s=18.0,
            load_time_speedup=8.06,
            memory_reduction_percent=87.6,
        )

        report = ProductionReport(
            model_name="test-model",
            bits=2,
            compression=compression,
            inference_metrics=[],
            quality_metrics={},
            stress_test_results={},
            timestamp="2024-01-01 00:00:00",
            status="PASS",
            issues=[],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.json"
            report.save(path)

            assert path.exists()
            # Verify JSON is valid
            import json
            with open(path) as f:
                data = json.load(f)
            assert data["model_name"] == "test-model"
            assert data["status"] == "PASS"

    def test_production_report_with_issues(self):
        """Test production report with issues."""
        compression = CompressionValidation(
            original_size_gb=14.5,
            compressed_size_gb=1.8,
            compression_ratio=8.06,
            load_time_original_s=145.0,
            load_time_compressed_s=18.0,
            load_time_speedup=8.06,
            memory_reduction_percent=87.6,
        )

        report = ProductionReport(
            model_name="test-model",
            bits=2,
            compression=compression,
            inference_metrics=[],
            quality_metrics={},
            stress_test_results={},
            timestamp="2024-01-01 00:00:00",
            status="FAIL",
            issues=["Quality too low", "Latency too high"],
        )

        assert report.status == "FAIL"
        assert len(report.issues) == 2
        assert "Quality too low" in report.issues
