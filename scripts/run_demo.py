"""End-to-end sample pipeline runner writing deterministic outputs to ./out."""

from __future__ import annotations

import csv
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from bondengine.api import app
from bondengine.batch import stream_price_ndjson
from bondengine.curves import bootstrap_zero_curve
from bondengine.elasticity import find_optimal_price, fit_demand_elasticity
from bondengine.models import CurveInstrumentQuote, ElasticityObservation
from bondengine.precision import decimal_context, round_df, round_metric, round_rate


def main() -> None:
    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Bootstrap Zero Curve
    quotes_raw = json.loads(Path("data/sample/sample_curve_quotes.json").read_text(encoding="utf-8"))
    quotes = [CurveInstrumentQuote.model_validate(q) for q in quotes_raw]
    val_date = date(2025, 1, 15)
    curve = bootstrap_zero_curve(val_date, quotes)
    curve_out = []
    with decimal_context():
        for node in curve.nodes:
            curve_out.append(
                {
                    "tenor_years": str(round_metric(node.tenor_years)),
                    "discount_factor": str(round_df(node.discount_factor)),
                    "zero_rate": str(round_rate(-node.log_df / node.tenor_years)),
                }
            )
    (out_dir / "zero_curve.json").write_text(
        json.dumps({"valuation_date": val_date.isoformat(), "pillars": curve_out}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[1/4] Bootstrapped zero curve ({len(curve_out)} pillars) -> out/zero_curve.json")

    # 2. Price all sample bonds (streaming NDJSON path)
    n_priced = stream_price_ndjson(
        "data/sample/sample_bonds.ndjson",
        out_dir / "priced_bonds.ndjson",
        mode="decimal",
    )
    print(f"[2/4] Priced {n_priced} sample bonds -> out/priced_bonds.ndjson")
    for line in (out_dir / "priced_bonds.ndjson").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        print(
            f"  - {row['bond_id']:15s} clean={row['clean_price']} "
            f"dirty={row['dirty_price']} ytm={row['yield_to_maturity']} "
            f"modDur={row['modified_duration']} dv01={row['dv01']}"
        )

    # 3. Fit Demand Elasticity & Optimal Price
    obs: list[ElasticityObservation] = []
    with Path("data/sample/sample_demand.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            obs.append(
                ElasticityObservation(
                    price=Decimal(row["price"]), quantity=Decimal(row["quantity"])
                )
            )
    fit = fit_demand_elasticity(obs)
    opt = find_optimal_price(fit, unit_cost=Decimal("60"))
    elast_payload = {
        "fit": fit.model_dump(mode="json"),
        "optimal": opt.model_dump(mode="json"),
    }
    (out_dir / "elasticity.json").write_text(
        json.dumps(elast_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"[3/4] Elasticity e={fit.elasticity} (95% CI [{fit.ci_lower_95}, {fit.ci_upper_95}]), "
        f"optimal_price={opt.optimal_price} -> out/elasticity.json"
    )

    # 4. Demo FastAPI endpoints
    with TestClient(app) as client:
        health = client.get("/health").json()
        sample_first = json.loads(
            Path("data/sample/sample_bonds.ndjson").read_text(encoding="utf-8").splitlines()[0]
        )
        api_price = client.post("/v1/price", json=sample_first).json()
        (out_dir / "api_demo.json").write_text(
            json.dumps({"health": health, "sample_api_price": api_price}, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"[4/4] Verified API demo ({health}) -> out/api_demo.json")


if __name__ == "__main__":
    main()
