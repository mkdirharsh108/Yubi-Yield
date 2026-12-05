"""Streaming NDJSON batch I/O path for 1M+ bonds with bounded memory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

from bondengine.batch.runner import BatchItem, BatchMode, run_batch
from bondengine.models.market_data import MarketData
from bondengine.models.term_sheet import BondTermSheet

if TYPE_CHECKING:
    from collections.abc import Iterator


class _StreamRow(BaseModel):
    term_sheet: BondTermSheet
    market_data: MarketData


def _iter_ndjson_chunks(path: Path, chunk_size: int) -> Iterator[list[BatchItem]]:
    buf: list[BatchItem] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            parsed = _StreamRow.model_validate_json(stripped)
            buf.append(BatchItem(term_sheet=parsed.term_sheet, market_data=parsed.market_data))
            if len(buf) >= chunk_size:
                yield buf
                buf = []
    if buf:
        yield buf


def stream_price_ndjson(
    input_path: str | Path,
    output_path: str | Path,
    mode: BatchMode = "auto",
    workers: int = 1,
    chunk_size: int = 10_000,
) -> int:
    """Stream-price NDJSON bond records to an output NDJSON file in bounded memory.

    Returns the total number of priced bonds written.
    """
    in_p = Path(input_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with out_p.open("w", encoding="utf-8", newline="\n") as out_fh:
        for chunk in _iter_ndjson_chunks(in_p, chunk_size=chunk_size):
            results = run_batch(chunk, mode=mode, workers=workers, chunk_size=chunk_size)
            for item in results:
                payload = {
                    "bond_id": item.bond_id,
                    "settlement_date": item.settlement_date.isoformat(),
                    "clean_price": str(item.clean_price),
                    "dirty_price": str(item.dirty_price),
                    "accrued_interest": str(item.accrued_interest),
                    "yield_to_maturity": str(item.yield_to_maturity),
                    "macaulay_duration": str(item.macaulay_duration),
                    "modified_duration": str(item.modified_duration),
                    "convexity": str(item.convexity),
                    "dv01": str(item.dv01),
                }
                out_fh.write(json.dumps(payload, sort_keys=True) + "\n")
                total += 1
    return total
