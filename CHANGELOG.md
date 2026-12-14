# Changelog

## 1.0.0 (unreleased: tagged after the Voyager checks)

### Added
- `GET /usage` behind an admin key (`HAILIQ_ADMIN_KEY`, made with `hailiq-new-key --admin`):
  requests, errors, tokens and spend per app and per model, busy or out-of-quota models, and
  this month's spend against the cap. App keys get 403. Metadata only.
- `/health` reports whether the request log can be written (503 if not) and how many models
  and providers are cooling down.
- `hailiq-backup`: nightly online backup of the request log, checked, newest 14 kept;
  `--restore` puts a checked backup back.
- `hailiq-alert`: alerts through ntfy when HailIQ is down, the log can't be written, or paid
  spend reaches 80% of the cap; `--always` sends a weekly all-good summary.
- `hailiq-watch-models`: weekly model report. Probes the free models in `models.yaml`, finds
  models the providers no longer list and new ones, suggests replacements (always
  `data: may-train`), and never edits `models.yaml`.
- `deploy/`: crontab for Voyager, a launchd job that copies backups to the Mac, and a runbook.
- CI: ruff and pytest on every push.
- MIT license.

### Changed
- Mistral removed (its free plan was never turned on).
- Key-shaped strings in provider error messages are redacted before they are logged or put in a probe report.

## 0.2.0 (Dec 2026)

Phase 2 and 2b, deployed on Voyager: aliases, fallback with per-model cooldowns, cost modes
with a monthly cap, privacy levels, streaming, the request log, SIGHUP reload, tool calling
(`tools: true` tags, the `agent` alias, `hailiq-check-models --tools`) and the private
`hailiq-apps` network.
