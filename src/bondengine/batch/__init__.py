"""High-throughput batch pricing and streaming I/O package."""

from __future__ import annotations

from bondengine.batch.runner import (
    BatchItem,
    BatchMode,
    BatchSummaryItem,
    run_batch,
    run_batch_decimal,
    summarize_decimal_vs_vectorized_diff,
)
from bondengine.batch.streaming import stream_price_ndjson
from bondengine.batch.vectorized import VectorizedBatchResult, price_bonds_vectorized

__all__ = [
    "BatchItem",
    "BatchMode",
    "BatchSummaryItem",
    "VectorizedBatchResult",
    "price_bonds_vectorized",
    "run_batch",
    "run_batch_decimal",
    "stream_price_ndjson",
    "summarize_decimal_vs_vectorized_diff",
]
