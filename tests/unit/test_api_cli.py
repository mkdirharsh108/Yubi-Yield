"""Integration tests for FastAPI REST endpoints, UI serving, and Typer CLI."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from bondengine.api import app
from bondengine.cli import app as cli_app

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


def test_api_health_ui_price_batch_curve_elasticity() -> None:
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "Yubi Bond Pricing" in ui_resp.text

        ts_payload = {
            "bond_id": "API-BOND-1",
            "notional": "1000",
            "issue_date": "2025-01-15",
            "maturity_date": "2030-01-15",
            "settlement_date": "2025-01-15",
            "coupon_rate": "0.06",
            "frequency": 2,
            "day_count": "30/360 US",
            "business_day_convention": "Unadjusted",
        }
        md_payload = {"valuation_date": "2025-01-15", "yield_to_maturity": "0.06"}

        price_resp = client.post(
            "/v1/price", json={"term_sheet": ts_payload, "market_data": md_payload}
        )
        assert price_resp.status_code == 200
        assert price_resp.json()["clean_price"] == "1000.00000000"

        # Invalid term sheet returns 422
        bad_ts = dict(ts_payload, notional="-10")
        assert (
            client.post("/v1/price", json={"term_sheet": bad_ts, "market_data": md_payload})
            .status_code
            == 422
        )

        # Batch endpoint
        batch_resp = client.post(
            "/v1/batch",
            json={
                "items": [{"term_sheet": ts_payload, "market_data": md_payload}],
                "mode": "auto",
            },
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["count"] == 1

        # Curve bootstrap endpoint
        curve_resp = client.post(
            "/v1/curve/bootstrap",
            json={
                "valuation_date": "2025-01-15",
                "quotes": [
                    {"maturity_date": "2025-07-15", "rate": "0.04", "quote_type": "deposit"},
                    {"maturity_date": "2026-01-15", "rate": "0.045", "quote_type": "par_bond"},
                ],
            },
        )
        assert curve_resp.status_code == 200
        assert len(curve_resp.json()["pillars"]) == 2

        # Elasticity endpoint (inelastic e > -1 handled cleanly)
        elast_resp = client.post(
            "/v1/elasticity/fit",
            json={
                "observations": [
                    {"price": "95", "quantity": "105"},
                    {"price": "100", "quantity": "102"},
                    {"price": "105", "quantity": "99"},
                ],
                "unit_cost": "70",
            },
        )
        assert elast_resp.status_code == 200
        edata = elast_resp.json()
        assert edata["fit"]["revenue_max_defined"] is False
        assert edata["optimal"] is None
        assert edata["error_detail"] is not None


def test_cli_end_to_end(tmp_path: Path) -> None:
    ts_file = tmp_path / "ts.json"
    md_file = tmp_path / "md.json"
    out_file = tmp_path / "out.json"
    ts_file.write_text(
        json.dumps(
            {
                "bond_id": "CLI-1",
                "notional": "100",
                "issue_date": "2025-01-15",
                "maturity_date": "2027-01-15",
                "settlement_date": "2025-01-15",
                "coupon_rate": "0.05",
                "frequency": 2,
                "day_count": "30/360 US",
                "business_day_convention": "Unadjusted",
            }
        ),
        encoding="utf-8",
    )
    md_file.write_text(
        json.dumps({"valuation_date": "2025-01-15", "yield_to_maturity": "0.05"}),
        encoding="utf-8",
    )
    res = runner.invoke(
        cli_app,
        [
            "price",
            "--term-sheet",
            str(ts_file),
            "--market-data",
            str(md_file),
            "--out",
            str(out_file),
        ],
    )
    assert res.exit_code == 0, res.output
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["clean_price"] == "100.00000000"

    # Elasticity CSV CLI
    csv_file = tmp_path / "orders.csv"
    csv_file.write_text("price,quantity\n95,1500\n100,1300\n105,1120\n", encoding="utf-8")
    eres = runner.invoke(
        cli_app, ["elasticity", "--input", str(csv_file), "--unit-cost", "60"]
    )
    assert eres.exit_code == 0, eres.output
    assert "elasticity" in eres.output
