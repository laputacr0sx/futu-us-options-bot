## Summary
<!-- Describe what this change does and why. -->

## Change Type
- [ ] `feat`: New feature or strategy
- [ ] `fix`: Bug fix
- [ ] `refactor` / `perf`: Internal improvement without behavior change
- [ ] `test` / `docs` / `ci` / `chore`

## Paper-Trading Safety Checklist
- [ ] `BotSettings.trading_env` remains strictly `MOCK` or `SIMULATE`
- [ ] No live Futu trading routes (`/api/v1.0/accounts/*`) were added
- [ ] All option strategies remain defined-risk (every short leg has a protective long leg)

## Verification
- [ ] `uv lock --check`
- [ ] `uv run ruff check .`
- [ ] `uv run ruff format --check .`
- [ ] `uv run python -m unittest discover -s tests -v`
