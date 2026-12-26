# Futu WebAPI US Options Paper-Trading Bot

A cloud-ready, container-friendly Python 3.12 paper-trading bot targeting **US ETF defined-risk option strategies** (`US.SPY`, `US.QQQ`, `US.IWM`) via **Futu WebAPI** (`https://webapi.futunn.com`).

> **Paper-Only Safety Lock:** `BotSettings.trading_env` strictly accepts `"MOCK"` or `"SIMULATE"` only. Setting `"REAL"` or `"LIVE"` fails validation at startup, and `FutuWebAPIBroker` exclusively permits `/api/v1.0/server-time`, `/api/v1.0/quote/*`, and `/api/v1.0/sim-trade/*` endpoints.

---

## Architecture

```text
  US Market Session Clock (America/New_York, DST + NYSE Holidays)
                                |
                                v
  Broker Adapter --------> Market Regime & ----------> Strategy Engine ------> Pre-Trade Risk Gate
  (FutuWebAPIBroker        Strategy Recommender        (BullPut / BearCall       (MOCK/SIMULATE lock,
   OR Black-Scholes         (IV/HV, RSI14, SMA,         IronCondor, BullCall /    defined-risk only,
   MockBroker)              FOMC event checks)          BearPut Debit; auto)      liquidity, kill switch)
        ^                                                                                  |
        |                                                                                  v
        +---------------------------- Execution Manager <----------------------------------+
                                      (Protective BUY legs first,
                                       mid-price LIMIT + re-price,
                                       auto-unwind, timeout reconcile)
                                              |
                                              v
                                      SQLite WAL Ledger  ---> FastAPI Health Server
                                      (spreads, orders,       (/healthz, /status, /spreads,
                                       NAV, recommendations)   /orders, /recommendations)
```

---

## Quickstart (`uv` + Zero Credentials Needed)

This repository is managed with **[`uv`](https://docs.astral.sh/uv/)** (`pyproject.toml` + `uv.lock`, `uv_build` backend) and linted/formatted with **[Ruff](https://docs.astral.sh/ruff/)**.

```bash
cd futu_us_options_bot

# 1. Create .venv and install locked runtime + dev (Ruff) dependencies
uv sync

# 2. Lint & verify formatting with Ruff
uv run ruff check .
uv run ruff format --check .

# 3. Run the full unit & integration test suite (stdlib unittest)
uv run python -m unittest discover -s tests -v

# 4. Run the end-to-end offline Black-Scholes demo (TP, SL, Risk Gate, Auto-Router)
uv run futu-bot demo

# 5. Get strategy recommendations from the verified Dec 24, 2026 US market snapshot
uv run futu-bot recommend --preset dec2026

# 6. Run a single scan cycle in MOCK mode with automatic regime routing
uv run futu-bot run-once --ignore-clock --strategy auto
```

Supported strategies (`active_strategy` in `config/settings.json` or `--strategy`):
- `auto`: routes each underlying dynamically using `MarketRecommender` (skips `stand_aside`)
- `bull_put_credit_spread`: High-IV bullish defined-risk credit spread
- `bear_call_credit_spread`: High-IV bearish / overbought defined-risk credit spread
- `iron_condor`: High-IV sideways neutral credit spread
- `bull_call_debit_spread`: Low/normal-IV bullish defined-risk debit spread
- `bear_put_debit_spread`: Low/normal-IV bearish or overbought hedge debit spread

---

## Connecting to Futu WebAPI Paper Trading (`SIMULATE`)

### Option A: AppKey + Ed25519 Signing (Recommended for Headless Cloud Containers)
1. Generate a keypair:
   ```bash
   uv run futu-bot gen-key --out-dir secrets
   ```
2. Log in to the Futu OpenAPI Dashboard (`https://open.futunn.com/dashboard`), create an **AppKey**, choose **Ed25519**, upload `secrets/futu_public_key.pem`, and grant `quote:read`, `trade:read`, and `trade:write` (only for paper trading).
3. Copy `.env.example` to `.env` and set:
   - `FUTU_TRADING_ENV=SIMULATE`
   - `FUTU_AUTH_METHOD=appkey`
   - `FUTU_APP_KEY=<your-app-key>`
   - `FUTU_PRIVATE_KEY_PATH=/run/secrets/futu_private_key.pem` (or `FUTU_PRIVATE_KEY_PEM`)
4. Make sure your container clock stays NTP-synced (< 5s drift vs `/api/v1.0/server-time`).

### Option B: OAuth 2.1 + PKCE
1. Register a client at `POST https://webapi.futunn.com/oauth2/register` and generate an auth URL:
   ```bash
   uv run futu-bot oauth-init --client-id <your-client-id>
   ```
2. Complete browser consent, exchange the returned `code` for tokens, and configure `FUTU_AUTH_METHOD=oauth`, `FUTU_OAUTH_CLIENT_ID`, `FUTU_OAUTH_ACCESS_TOKEN`, and `FUTU_OAUTH_REFRESH_TOKEN`.

---

## Docker & Cloud Container Deployment

```bash
# Build & run locally with Docker Compose (uses locked `uv sync --frozen`)
cp .env.example .env
docker compose up --build -d
curl http://localhost:8080/healthz
curl http://localhost:8080/status
curl http://localhost:8080/recommendations
```

### Deploying to Cloud Run / Fly.io
- Build from `Dockerfile` (uses `ghcr.io/astral-sh/uv:0.13` with locked `uv.lock`, non-root `botuser`, built-in `HEALTHCHECK` on `/healthz`, entrypoint `futu-bot run`).
- Inject `FUTU_APP_KEY` and `FUTU_PRIVATE_KEY_PEM` via your platform's Secret Manager (never commit `.env` or `secrets/`).
- Set `--min-instances=1` (or Fly.io always-on machine) so the scheduler stays live during US market hours (`09:35–15:55 ET`).
- Attach a persistent volume at `/app/data` (or swap SQLite for Postgres if running across restarts on ephemeral disks).

---

## Safety Checklist Before Using `SIMULATE`
- Confirm your Futu paper account has a **US Margin Account** (`market_id=100`, `account_type=1`).
- Confirm OPRA real-time US option quote permissions (delayed quotes distort mid-price pricing).
- Monitor `slippage_vs_mid` in `/orders` — paper fills are cleaner than live markets.
- Remember: **US index options (`SPX`, `NDX`) are not supported** in Futu paper trading; stick to liquid ETFs (`US.SPY`, `US.QQQ`, `US.IWM`).

---

## Git Feature Workflow

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full guide. Run once after cloning:

```bash
./scripts/setup-git-workflow.sh
git feature my-strategy          # creates feat/my-strategy from main
git wt-add parallel-experiment   # optional parallel worktree in ../wt-parallel-experiment
git commit -m "feat(strategy): add my-strategy"
git finish                       # merges --no-ff into main and deletes the feature branch
```

Version-controlled hooks in `.githooks/` protect `main`, block secrets/DBs, enforce Conventional Commits, check `uv.lock`, and run Ruff + unit tests automatically.

