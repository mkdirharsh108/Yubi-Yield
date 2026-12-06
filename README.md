<div align="center">

<img src="assets/banner.svg" alt="Yubi-Yield: High-Precision Bond Pricing Engine" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-one%20command-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Typed](https://img.shields.io/badge/mypy-strict-1f5082?style=for-the-badge)
![Lint](https://img.shields.io/badge/ruff-clean-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)
![Tests](https://img.shields.io/badge/tests-unit%20%C2%B7%20edge%20%C2%B7%20property-success?style=for-the-badge)

**Yubi Engineering Campus Challenge · Problem 1 · High-Precision Bond Pricing Engine**

[Quick Start](#-quick-start) · [How It Works](#-how-it-works) · [API](#-api--cli) · [Invariants](#-invariants--tests) · [Benchmarks](#-benchmarks) · [Deploy](#-deployment)

</div>

---

## 📌 The Problem

Pricing a bond accurately depends on far more than discounting a few cash flows. Each instrument carries its own term-sheet conventions: day-count fractions, coupon frequency, stub periods, business-day adjustments and settlement rules. A small mistake in any one of them shifts price, accrued interest and yield, and the errors compound across thousands of instruments. The task is to build a pricing engine that treats these conventions exactly, so the same input always produces the same output.

The engine must also be fast enough for production, pricing large portfolios in high-throughput batches without losing numerical precision. Beyond clean/dirty price, yield and risk measures (duration, convexity, DV01), it models **price elasticity of demand**, showing how demand responds to price and what that means for revenue. The goal: **exact enough to trust, fast enough to scale, general enough to price bonds it has never seen.**

---

## ✨ Features

| | Capability | Details |
|---|---|---|
| 🧮 | **Exact arithmetic** | `Decimal` core, one central rounding policy (`ROUND_HALF_EVEN`), no floats for money |
| 📅 | **Day-count conventions** | 30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA |
| 🗓️ | **Schedules** | Frequencies, short/long stubs, end-of-month rule, Following / Modified Following / Preceding, pluggable holiday calendars, T+n settlement |
| 🏦 | **Instruments** | Fixed, zero-coupon, step-up, amortizing, floating (curve + spread), callable/puttable (yield-to-worst) |
| 📈 | **Pricing & risk** | Price ↔ yield, clean/dirty, accrued, Macaulay & modified duration, convexity, DV01, Z-spread |
| 🧵 | **Curves** | Bootstrapped zero curve with log-linear discount-factor interpolation |
| 📉 | **Elasticity of demand** | Log-linear demand fit with standard errors and confidence interval, revenue sensitivity to price |
| ⚡ | **High throughput** | Multiprocess batch runner and a vectorized path verified against the Decimal oracle |
| 🔁 | **Deterministic** | Byte-identical output for identical input, enforced by tests |
| 🖥️ | **Interfaces** | REST API with Swagger docs, CLI and a single-page web UI |

---

## 🚀 Quick Start

### Option A: One command (Docker, recommended)

```bash
git clone https://github.com/<your-username>/yubi-challenge-yubi-yield.git
cd yubi-challenge-yubi-yield
make run
```

`make run` builds the pinned container and runs the full demo on the bundled sample data in **under 3 minutes**: prices every sample bond, prints a results table, runs the elasticity example, and writes outputs to `./out`.

No `make`? Use Docker directly:

```bash
docker build -t yubi-yield . && docker run --rm -p 8000:8000 -v "$(pwd)/out:/app/out" yubi-yield
```

<details>
<summary><b>🪟 Windows (PowerShell) equivalent</b></summary>

```powershell
docker build -t yubi-yield .
docker run --rm -p 8000:8000 -v "${PWD}/out:/app/out" yubi-yield
```

</details>

Then open:

| URL | What you get |
|---|---|
| `http://localhost:8000/` | Web UI: enter a term sheet, see price, yield, cash-flow table and risk |
| `http://localhost:8000/docs` | Interactive Swagger API docs |
| `./out/` | Demo results (JSON/CSV) |

### Option B: Local Python environment

Requires **Python 3.12**.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.lock   # fully pinned
pip install -e .
pytest -q -m "not slow"            # fast test suite
python -m bondengine.cli --help    # explore the CLI
```

### Makefile targets

| Command | Purpose |
|---|---|
| `make run` | Build and run the end-to-end demo |
| `make test` | Fast unit, edge, property and invariant tests |
| `make test-all` | Everything, including the slow 100k-bond equivalence test |
| `make bench` | Latency and throughput benchmarks |
| `make lint` | `ruff` + `mypy --strict` |

---

## 🔬 How It Works

<div align="center">
<img src="assets/flow.svg" alt="Pricing pipeline" width="100%"/>
</div>

```mermaid
flowchart LR
    A[Term sheet<br/>+ market data] --> B[Validation<br/>pydantic]
    B --> C[Schedule generator<br/>calendars, stubs, EOM]
    C --> D[Day-count engine]
    D --> E[Projected cash flows]
    E --> F{Pricing mode}
    F -->|yield given| G[Discount at y]
    F -->|price given| H[Newton + bisection solver]
    F -->|curve given| I[Bootstrapped curve DFs]
    G & H & I --> J[Clean · Dirty · Accrued]
    J --> K[Duration · Convexity · DV01 · Z-spread]
    J --> L[Elasticity & revenue sensitivity]
```

### The math

**Dirty price** at yield $y$ with $f$ coupon periods per year and cash flow $CF_j$ at $\tau_j$ periods from settlement:

$$P_{dirty}(y)=\sum_{j} \frac{CF_j}{\left(1+\frac{y}{f}\right)^{\tau_j}}, \qquad P_{clean}=P_{dirty}-AI$$

**Accrued interest** uses the instrument's day-count fraction $DCF$:

$$AI = \text{Coupon} \times \frac{\text{days accrued}}{\text{days in period}} \quad (\text{per convention})$$

**Risk measures:**

$$D_{mod}=\frac{D_{mac}}{1+y/f}, \qquad DV01=-\frac{\partial P}{\partial y}\times 10^{-4}, \qquad C=\frac{1}{P}\frac{\partial^2 P}{\partial y^2}$$

**Yield solving.** Newton-Raphson using the analytic derivative $dP/dy$, wrapped in a bracketed bisection fallback. It raises a typed error on non-convergence and never returns silent `NaN`.

**Price elasticity of demand.** Demand is fitted as a log-linear model, where $\varepsilon$ is the elasticity:

$$\ln Q = a + \varepsilon \ln P \quad\Rightarrow\quad \frac{\Delta R}{R}\approx(1+\varepsilon)\frac{\Delta P}{P}$$

Estimated by OLS with standard error and confidence interval. If $\varepsilon<-1$ demand is elastic (lowering price raises revenue); if $\varepsilon>-1$ it is inelastic (raising price raises revenue). Because a constant-elasticity model has no interior revenue maximum, the optimum is reported inside a configurable price band, and degenerate or insufficient data is rejected explicitly.

### Design decisions & trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| `Decimal` as the source of truth | Exact, reproducible money math | Slower than floats |
| Vectorized `numpy` batch path, checked against Decimal | Throughput at scale | Two code paths to keep in parity (guarded by tests) |
| Newton with bisection fallback | Fast convergence plus guaranteed bracketing | Slightly more code than plain Newton |
| Pydantic at the boundary | Bad input never reaches the core | Small validation overhead |
| Multiprocessing chunks | Scales across cores without shared state | Serialization cost; remedied at 10× by sharding |

---

## 🌐 API & CLI

> Endpoint and flag names below reflect the implemented interface. Full schemas are always available live at `/docs`.

### REST

```bash
# Price a bond from a yield
curl -X POST http://localhost:8000/price \
  -H "Content-Type: application/json" \
  -d '{
        "issue_date": "2024-01-15",
        "maturity_date": "2034-01-15",
        "coupon_rate": "0.0725",
        "frequency": 2,
        "day_count": "30/360 US",
        "business_day_convention": "modified_following",
        "settlement_date": "2026-03-10",
        "yield": "0.0690",
        "notional": "100"
      }'
```

```jsonc
{
  "clean_price": "...",
  "dirty_price": "...",
  "accrued_interest": "...",
  "macaulay_duration": "...",
  "modified_duration": "...",
  "convexity": "...",
  "dv01": "...",
  "cash_flows": [ { "date": "...", "amount": "...", "pv": "..." } ]
}
```

| Method | Route | Purpose |
|---|---|---|
| `POST` | `/price` | Yield → price, accrued, risk, cash-flow table |
| `POST` | `/yield` | Price → yield |
| `POST` | `/batch` | Price many bonds in one request |
| `POST` | `/elasticity` | Fit demand, return ε, CI and revenue sensitivity |
| `GET` | `/health` | Liveness probe |

### CLI

```bash
python -m bondengine.cli price   data/sample/bond.json
python -m bondengine.cli batch   data/sample/portfolio.csv --out out/results.csv
python -m bondengine.cli elasticity data/sample/demand.csv
```

---

## 🖥️ User Interface

The single-page UI at `/` is built for fast, clear feedback:

1. **Enter or paste a term sheet** (issue/maturity dates, coupon, frequency, day count, business-day convention, settlement).
2. **Choose the mode:** price from yield, or yield from price.
3. **See results instantly:** clean/dirty price, accrued interest, duration, convexity and DV01 cards.
4. **Inspect the cash-flow table** with each flow's date, amount, discount factor and PV.
5. **Open the elasticity panel** to view the demand curve, ε and revenue sensitivity.

---

## 🛡️ Invariants & Tests

These are enforced by automated tests, not just claimed.

| Invariant | Test type |
|---|---|
| `price(yield(price)) == price` within tolerance (round trip) | Property-based |
| Yield equal to coupon ⇒ clean price equals par on a coupon date | Property-based |
| `dirty = clean + accrued`; sum of cash-flow PVs equals dirty price | Property-based |
| Price strictly decreases as yield rises; duration > 0 | Property-based |
| Pull-to-par at maturity; accrued resets on coupon dates | Unit |
| **Determinism:** repeated runs and separate processes give identical output hashes | Invariant |
| **Parity:** vectorized batch path matches the Decimal path | Invariant |
| Schedules strictly increase and end exactly on maturity | Unit + property |

**Edge cases covered:** leap years and Feb 29, end-of-month rolls, holidays crossing month and year ends, odd first/last coupons, settlement on a coupon date, ex-coupon periods, zero-coupon bonds, single remaining cash flow, negative yields, 50-year-plus maturities, extreme yields, and rejected invalid input (zero notional, maturity before settlement, unknown conventions).

```bash
make test        # fast suite
make test-all    # includes the slow 100k-bond parity test
```

Golden tests are hand-verified against published convention examples, with sources cited in `tests/golden/`.

---

## ⚡ Benchmarks

Run `make bench` to reproduce. Figures below were measured on the environment listed.

| Metric | Result |
|---|---|
| Latency per bond (p50 / p95 / p99) | `XX µs` / `XX µs` / `XX µs` |
| Throughput, 1,000 bonds | `XX bonds/s` |
| Throughput, 100,000 bonds | `XX bonds/s` |
| Multiprocess speedup vs single process | `XX×` |
| Peak memory at 100k bonds | `XX MB` |

**Environment:** `CPU model · cores · RAM · OS · Python 3.12.x · dependency lockfile hash`

---

## 📈 Scaling to 10×

| Bottleneck at 10× | Remediation |
|---|---|
| Per-bond Decimal yield solves dominate CPU | Move the hot kernel to a vectorized/compiled implementation (numba or Rust), keeping Decimal as the verification oracle |
| Repeated schedule generation | Cache schedules keyed by convention and dates |
| Single-node memory and process fan-out | Shard portfolios across workers behind a queue; stream results instead of materializing them |
| JSON serialization of large batches | Switch bulk endpoints to Arrow/Parquet |

---

## 🗂️ Repository Structure

```text
yubi-challenge-yubi-yield/
├── README.md              # this file
├── SUBMISSION.md          # technical write-up (≤ 800 words)
├── Dockerfile             # pinned, reproducible container
├── Makefile               # run · test · bench · lint
├── pyproject.toml
├── requirements.lock      # exact pinned dependencies
├── assets/                # README visuals
├── data/sample/           # sample bonds, curve, demand data
├── src/bondengine/
│   ├── models/            # term sheet, market data, results (pydantic)
│   ├── daycount/          # one class per convention
│   ├── calendars/         # holidays + business-day adjustment
│   ├── schedule/          # cash-flow schedule generator
│   ├── curves/            # bootstrapping + interpolation
│   ├── pricing/           # price, yield solver, accrued, risk, spread
│   ├── elasticity/        # demand fit + revenue sensitivity
│   ├── batch/             # high-throughput runner
│   ├── api/               # FastAPI app + web UI
│   └── cli.py
├── tests/                 # unit · edge · invariants · property · golden
└── benchmarks/
```

---

## ☁️ Deployment

The assignment only needs the GitHub repo and `make run`. Optionally, host the live demo with Docker on a free-tier platform such as **Render** or **Hugging Face Spaces**.

<details>
<summary><b>Deploy on Render (Docker)</b></summary>

1. Push the repo to GitHub.
2. In Render, choose **New → Web Service** and connect the repo.
3. Set **Runtime: Docker**. Render builds from the `Dockerfile`.
4. The Dockerfile starts Uvicorn on `$PORT`, defaulting to `8000`.
5. Set the health check path to `/health` and deploy.

To verify locally, run `docker build -t yubi-yield .`, then
`docker run --rm -e PORT=10000 -p 10000:10000 yubi-yield`. Open
`http://localhost:10000/` for the UI or `http://localhost:10000/health` for the health check.

Free instances may sleep when idle, so the first request can be slow.

</details>

<details>
<summary><b>Deploy on Hugging Face Spaces (Docker)</b></summary>

1. Create a new Space with the **Docker** SDK.
2. Push the repo and set `app_port: 8000` in the Space README metadata.
3. The Space builds from the `Dockerfile` and serves the UI.

</details>

---

## 🧰 Troubleshooting

| Problem | Fix |
|---|---|
| `docker: command not found` / daemon not running | Install and start Docker Desktop, then retry |
| Port `8000` already in use | Run with `-p 8080:8000` and open `localhost:8080` |
| Tests feel slow | Use `pytest -q -m "not slow"`; the 100k-bond test is opt-in via `make test-all` |
| Windows multiprocessing errors | Run through Docker, or ensure scripts are launched via the CLI entry point |
| Stray `.coverage.*` files | Safe to delete; they are git-ignored |

---

## 🤖 AI Assistance

AI development tools were used during construction, and every generated component was verified by tests and review. The full audit log, including a documented case where AI-generated logic was flawed and how it was diagnosed and fixed, is in [`SUBMISSION.md`](SUBMISSION.md#8-ai-assistance-audit-log).

---

<div align="center">

**Built for the Yubi Engineering Campus Challenge**

`<Your Full Name>` · `<College Name | Roll Number>` · [GitHub](https://github.com/<your-username>)

*Every cash flow, to the last basis point.*

</div>
