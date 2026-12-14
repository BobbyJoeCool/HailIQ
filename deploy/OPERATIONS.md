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
| `hailiq-alert` | hourly | Calls `/health` and `/usage`. Alerts if HailIQ is down, the log can't be written, or paid spend is at 80% of the cap. `--always` also sends an all-good summary (Mondays). |
| `hailiq-watch-models` | Mondays | Probes every free model in `models.yaml`, compares each provider's model list with `models.yaml` and with last week's, and writes `data/reports/models-<date>.md` with a suggested `models.yaml` change. Never probes paid models; never edits `models.yaml`. |

## When an alert arrives

- **HailIQ is not answering.** `docker compose ps` and `docker compose logs --tail 100 hailiq`.
  Restart with `docker compose up -d`.
- **The log can't be written** (`db not_writable`). Check free disk space (`df -h`) and that
  `data/` is still owned by the container user (uid 10001).
- **Spend at 80% of the cap.** `curl -H "Authorization: Bearer $HAILIQ_ADMIN_KEY" http://<voyager>:8080/usage`
  shows which app and model spent it. At 100% HailIQ refuses paid calls (402) by itself.
- **Models need attention.** Read the report in `data/reports/`. For a gone model, try the
  suggested replacement, run `hailiq-check-models --alias <alias>` (and `--tools`), check the
  provider's data terms, then edit `config/models.yaml` in git, pull on Voyager and
  `docker compose kill -s HUP hailiq`.
- **Backup failed.** Run `docker compose exec hailiq hailiq-backup` by hand to see the error.

## Restore from a backup

```bash
docker compose stop hailiq
docker compose run --rm --no-deps hailiq hailiq-backup --restore data/backups/hailiq-2026-12-12.db
docker compose start hailiq
curl http://<voyager>:8080/health
```

The restore checks the backup before using it and refuses a damaged one. To restore on a new
machine, copy a file from `~/Backups/HailIQ/` on the Mac into that machine's `data/backups/` first.
