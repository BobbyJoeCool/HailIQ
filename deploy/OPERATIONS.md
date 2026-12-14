# Running HailIQ on Voyager

How to set up the scheduled jobs, and what to do when one of them alerts. Everything here
runs inside the HailIQ image, so the host needs only Docker and cron.

## One-time setup

1. **Admin key** (for `/usage` and the spend alert):
   ```bash
   docker compose exec hailiq hailiq-new-key --admin
   ```
   Put the printed key in `.env` as `HAILIQ_ADMIN_KEY=...`, then `docker compose up -d`.
   It is shown once and stored nowhere else.

2. **Alerts.** Pick an ntfy topic with a long random name (or a protected topic and a token),
   subscribe to it in the ntfy phone app, and set `HAILIQ_NTFY_URL` (and `HAILIQ_NTFY_TOKEN`)
   in `.env`. Test it:
   ```bash
   docker compose run --rm --no-deps -T hailiq hailiq-alert --url http://hailiq:8080 --always
   ```

3. **Schedules.** `crontab -e` and paste the lines from [`crontab.example`](crontab.example):
   nightly backup, an hourly down/spend check, and Monday's summary and model report.

4. **Off-machine backups.** On the Mac, install [`com.hailiq.pull-backups.plist`](com.hailiq.pull-backups.plist)
   (instructions inside). It copies `data/backups/` to `~/Backups/HailIQ/` every morning.

## The jobs

| Command | Schedule | What it does |
| --- | --- | --- |
| `hailiq-backup` | nightly | Copies `data/hailiq.db` to `data/backups/hailiq-<date>.db` with SQLite's online backup, checks the copy, keeps the newest 14. Alerts if it fails. |
| `hailiq-alert` | hourly | Calls `/health` and `/usage`. Alerts if HailIQ is down, the log can't be written, chat can't work (no enabled app, or no alias with a usable model), a reply is malformed, the admin key is missing (unless `--no-spend-check`), or paid spend is at 80% of the cap. `--always` also sends an all-good summary (Mondays). Exit 0 fine, 1 problem found, 2 the alert couldn't be delivered. |
| `hailiq-watch-models` | Mondays | Probes every free model in `models.yaml`, compares each provider's model list with `models.yaml` and with last week's, and writes `data/reports/models-<date>.md`. New models are probed only when the provider's own list proves them free (OpenRouter `:free` with every price zero); the rest are leads to check by hand. A replacement is offered as YAML only if it passed what the old model needed (a tool call too, for `tools: true`). Never edits `models.yaml`. |

## When an alert arrives

- **HailIQ is not answering.** `docker compose ps` and `docker compose logs --tail 100 hailiq`.
  Restart with `docker compose restart hailiq` (`up -d` leaves a running but unhealthy
  container alone). Log lines carry `request=<id>`, matching the `X-HailIQ-Request-Id` header.
- **Up but can't serve chat.** No enabled app, or every alias's models lack keys or are
  cooling down. Check `.env` keys, `config/apps.yaml`, and `docker compose logs hailiq`.
- **The log can't be written** (`db not_writable`). Check free disk space (`df -h`) and that
  `data/` is still owned by the container user (uid 10001).
- **Spend at 80% of the cap.** `curl -H "Authorization: Bearer $HAILIQ_ADMIN_KEY" http://<voyager>:8080/usage`
  shows which app and model spent it. At 100% HailIQ refuses paid calls (402) by itself.
- **Models need attention.** Read the report in `data/reports/`. For a gone model, try the
  suggested replacement, run `hailiq-check-models --alias <alias>` (and `--tools`), check the
  provider's data terms, then edit `config/models.yaml` in git, pull on Voyager and
  `docker compose kill -s HUP hailiq`.
- **Backup failed.** Run `docker compose run --rm --no-deps hailiq hailiq-backup` by hand to
  see the error.
- **Alert exit code 2 in the cron log.** ntfy refused or couldn't be reached: check
  `HAILIQ_NTFY_URL` and the topic. Until fixed, problems only reach `~/hailiq-cron.log`.

## Restore from a backup

```bash
docker compose stop hailiq
docker compose run --rm --no-deps hailiq hailiq-backup --restore data/backups/hailiq-2026-12-12.db
docker compose start hailiq
curl http://<voyager>:8080/health
```

The restore checks the backup (integrity, and the tables and columns HailIQ needs), stages it
next to the log and checks it again, and saves the current log as
`data/backups/pre-restore-<time>.db` before replacing it. Spend recorded after the backup is
then no longer counted against the cap: check the providers' billing pages for the month.
To restore on a new machine, copy a file from `~/Backups/HailIQ/` on the Mac into that
machine's `data/backups/` first.

## Trust boundaries

- `/usage` and `/v1` share one listener. The admin key is separate and checked in constant
  time, but anything that can reach port 8080 (the tailnet, and containers on `hailiq-apps`)
  can try it. Keep the tailnet ACLs to your own devices, and only put app containers you
  trust on `hailiq-apps`.
- The scheduled jobs run from the same image with the same `.env` (provider keys included).
  They only need the admin key and the ntfy settings; that wider access is accepted for a
  single-owner server. Traffic on the compose networks is plain HTTP inside Docker's bridge.
- Whoever can run `docker` on Voyager can read every key: treat the `docker` group as root.
