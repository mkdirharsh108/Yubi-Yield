"""Typer CLI for deterministic bond pricing, batch streaming, curves, and elasticity."""

from __future__ import annotations

import csv
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import typer
import uvicorn

from bondengine.batch import stream_price_ndjson
from bondengine.curves import bootstrap_zero_curve
from bondengine.daycount import DayCountConventionName
from bondengine.elasticity import find_optimal_price, fit_demand_elasticity
from bondengine.models import (
    BondTermSheet,
    CurveInstrumentQuote,
    ElasticityObservation,
    MarketData,
)
from bondengine.precision import decimal_context, round_df, round_metric, round_rate
from bondengine.pricing import price_bond

app = typer.Typer(
    name="bondengine",
    help="Deterministic Fixed-Income Bond Pricing & Demand Elasticity Engine",
    no_args_is_help=True,
)


def _write_json(data: object, out_path: Path | None) -> None:
    rendered = json.dumps(data, indent=2, sort_keys=True, default=str)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        typer.echo(rendered)


@app.command("price")
def price_cmd(
    term_sheet: Path = typer.Option(..., "--term-sheet", "-t", exists=True, readable=True),
    market_data: Path = typer.Option(..., "--market-data", "-m", exists=True, readable=True),
    out: Path | None = typer.Option(None, "--out", "-o"),
) -> None:
    """Price a single bond from JSON term sheet and market data files."""
    ts = BondTermSheet.model_validate_json(term_sheet.read_text(encoding="utf-8"))
    md = MarketData.model_validate_json(market_data.read_text(encoding="utf-8"))
    result = price_bond(ts, md)
    _write_json(result.model_dump(mode="json"), out)


@app.command("batch")
def batch_cmd(
    input_file: Path = typer.Option(..., "--input", "-i", exists=True, readable=True),
    output_file: Path = typer.Option(..., "--output", "-o"),
    mode: str = typer.Option("auto", "--mode", help="auto | decimal | vectorized"),
    workers: int = typer.Option(1, "--workers", "-w", min=1, max=32),
    chunk_size: int = typer.Option(10_000, "--chunk-size", "-c", min=1),
) -> None:
    """Stream-price an NDJSON portfolio file to an output NDJSON file."""
    if mode not in ("auto", "decimal", "vectorized"):
        raise typer.BadParameter("mode must be one of: auto, decimal, vectorized")
    total = stream_price_ndjson(
        input_path=input_file,
        output_path=output_file,
        mode=mode,  # type: ignore[arg-type]
        workers=workers,
        chunk_size=chunk_size,
    )
    typer.echo(f"Priced {total} bonds -> {output_file}")


@app.command("curve")
def curve_cmd(
    quotes: Path = typer.Option(..., "--quotes", "-q", exists=True, readable=True),
    valuation_date: str = typer.Option(..., "--valuation-date", "-v"),
    day_count: str = typer.Option("ACT/365F", "--day-count"),
    out: Path | None = typer.Option(None, "--out", "-o"),
) -> None:
    """Bootstrap a zero-coupon curve from market instrument quotes (JSON list)."""
    raw_quotes = json.loads(quotes.read_text(encoding="utf-8"))
    parsed_quotes = [CurveInstrumentQuote.model_validate(q) for q in raw_quotes]
    val_d = date.fromisoformat(valuation_date)
    dc_enum = DayCountConventionName(day_count)
    curve = bootstrap_zero_curve(val_d, parsed_quotes, curve_day_count=dc_enum)
    pillars: list[dict[str, str]] = []
    with decimal_context():
        for node in curve.nodes:
            zr = -node.log_df / node.tenor_years
            pillars.append(
                {
                    "tenor_years": str(round_metric(node.tenor_years)),
                    "discount_factor": str(round_df(node.discount_factor)),
                    "zero_rate": str(round_rate(zr)),
                }
            )
    payload = {
        "valuation_date": val_d.isoformat(),
        "day_count": dc_enum.value,
        "pillars": pillars,
    }
    _write_json(payload, out)


@app.command("elasticity")
def elasticity_cmd(
    input_file: Path = typer.Option(..., "--input", "-i", exists=True, readable=True),
    unit_cost: str | None = typer.Option(None, "--unit-cost"),
    target_fill: str | None = typer.Option(None, "--target-fill"),
    out: Path | None = typer.Option(None, "--out", "-o"),
) -> None:
    """Fit log-linear demand elasticity ln(Q) = a + e*ln(P) from CSV or JSON observations."""
    obs: list[ElasticityObservation] = []
    if input_file.suffix.lower() == ".csv":
        with input_file.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                obs.append(
                    ElasticityObservation(
                        price=Decimal(row["price"]),
                        quantity=Decimal(row["quantity"]),
                    )
                )
    else:
        raw = json.loads(input_file.read_text(encoding="utf-8"))
        obs = [ElasticityObservation.model_validate(r) for r in raw]

    fit = fit_demand_elasticity(obs)
    payload: dict[str, object] = {"fit": fit.model_dump(mode="json")}
    if unit_cost is not None or target_fill is not None:
        opt = find_optimal_price(
            fit=fit,
            unit_cost=Decimal(unit_cost) if unit_cost is not None else None,
            target_fill=Decimal(target_fill) if target_fill is not None else None,
        )
        payload["optimal"] = opt.model_dump(mode="json")
    _write_json(payload, out)


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Start the FastAPI REST server and single-page web UI."""
    uvicorn.run("bondengine.api:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
