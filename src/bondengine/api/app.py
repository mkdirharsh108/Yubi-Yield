"""FastAPI REST service and single-page UI host for the Bond Pricing Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from bondengine import __version__
from bondengine.api.schemas import (
    BatchPriceRequest,
    BatchPriceResponse,
    BatchSummarySchema,
    CurveBootstrapRequest,
    CurveBootstrapResponse,
    CurvePillarResponse,
    ElasticityRequest,
    ElasticityResponse,
    PriceRequest,
)
from bondengine.batch import BatchItem, run_batch
from bondengine.curves import bootstrap_zero_curve
from bondengine.elasticity import find_optimal_price, fit_demand_elasticity
from bondengine.errors import BondEngineError, ElasticityError
from bondengine.logging_utils import get_logger
from bondengine.models import PricingResult
from bondengine.precision import decimal_context, round_df, round_metric, round_rate
from bondengine.pricing import price_bond

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_LOGGER = get_logger("bondengine.api")


def create_app() -> FastAPI:
    """Create and configure the deterministic FastAPI application."""
    app = FastAPI(
        title="Yubi Bond Pricing & Elasticity Engine",
        version=__version__,
        description="Deterministic, Decimal-core fixed-income pricing, curve, and elasticity API.",
    )

    @app.exception_handler(BondEngineError)
    async def _domain_error_handler(_request: Request, exc: BondEngineError) -> JSONResponse:
        _LOGGER.warning("Domain error", extra={"structured": {"error": str(exc)}})
        return JSONResponse(
            status_code=422,
            content={"error_type": type(exc).__name__, "detail": str(exc)},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/", response_class=HTMLResponse)
    async def ui_index() -> HTMLResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>Bond Pricing Engine</h1><p>UI bundle missing.</p>")
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.post("/v1/price", response_model=PricingResult)
    async def price_single(req: PriceRequest) -> PricingResult:
        return price_bond(req.term_sheet, req.market_data)

    @app.post("/v1/batch", response_model=BatchPriceResponse)
    async def price_batch_endpoint(req: BatchPriceRequest) -> BatchPriceResponse:
        items = [
            BatchItem(term_sheet=entry.term_sheet, market_data=entry.market_data)
            for entry in req.items
        ]
        summaries = run_batch(items, mode=req.mode, workers=req.workers)
        return BatchPriceResponse(
            count=len(summaries),
            mode=req.mode,
            results=[
                BatchSummarySchema(
                    bond_id=s.bond_id,
                    settlement_date=s.settlement_date,
                    clean_price=s.clean_price,
                    dirty_price=s.dirty_price,
                    accrued_interest=s.accrued_interest,
                    yield_to_maturity=s.yield_to_maturity,
                    macaulay_duration=s.macaulay_duration,
                    modified_duration=s.modified_duration,
                    convexity=s.convexity,
                    dv01=s.dv01,
                )
                for s in summaries
            ],
        )

    @app.post("/v1/curve/bootstrap", response_model=CurveBootstrapResponse)
    async def bootstrap_curve_endpoint(req: CurveBootstrapRequest) -> CurveBootstrapResponse:
        curve = bootstrap_zero_curve(
            valuation_date=req.valuation_date,
            quotes=req.quotes,
            curve_day_count=req.curve_day_count,
        )
        pillars: list[CurvePillarResponse] = []
        with decimal_context():
            for node in curve.nodes:
                zero_rate = -node.log_df / node.tenor_years
                pillars.append(
                    CurvePillarResponse(
                        tenor_years=round_metric(node.tenor_years),
                        discount_factor=round_df(node.discount_factor),
                        zero_rate=round_rate(zero_rate),
                    )
                )
        return CurveBootstrapResponse(
            valuation_date=req.valuation_date,
            day_count=req.curve_day_count,
            pillars=pillars,
        )

    @app.post("/v1/elasticity/fit", response_model=ElasticityResponse)
    async def elasticity_endpoint(req: ElasticityRequest) -> ElasticityResponse:
        fit = fit_demand_elasticity(req.observations)
        optimal = None
        err_detail: str | None = None
        if (
            req.target_fill is not None
            or req.unit_cost is not None
            or req.min_price is not None
        ):
            try:
                optimal = find_optimal_price(
                    fit=fit,
                    target_fill=req.target_fill,
                    unit_cost=req.unit_cost,
                    min_price=req.min_price,
                    term_sheet=req.term_sheet,
                    market_data=req.market_data,
                )
            except ElasticityError as exc:
                err_detail = str(exc)
        return ElasticityResponse(fit=fit, optimal=optimal, error_detail=err_detail)

    return app


app: FastAPI = create_app()


def get_openapi_schema() -> dict[str, Any]:
    """Return deterministic OpenAPI schema dictionary."""
    return app.openapi()
