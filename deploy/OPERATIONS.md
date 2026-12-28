# Running HailIQ on Voyager

How to set up the scheduled jobs, and what to do when one of them alerts. Everything here
runs inside the HailIQ image, so the host needs only Docker and cron.

## One-time setup

1. **Admin key** (for `/usage`, the dashboard and the spend alert):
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

## The dashboard (v1.1)

Open `http://<Voyager's Tailscale IP>:8080/admin` from a device on the tailnet and sign in
with the admin key. It manages provider keys and apps and shows usage; the README lists what
each page does.

**Upgrading from 1.0.** The first start of 1.1 copies the provider keys from `.env` into
`data/provider-keys.json` (mode 600, owned by uid 10001) and logs which providers it copied:

```bash
docker compose up -d --build && docker compose logs hailiq | grep -i "provider key"
```

From then on the file is the only source. A key still in `.env` that differs from the file is
ignored and named in a warning at start, so delete the provider keys from `.env` once you've
checked the dashboard shows them as set. To change a key by hand instead of on the dashboard,
edit the file as uid 10001 and `docker compose kill -s HUP hailiq`; a malformed file is refused
and the running keys are kept.

**Not backed up.** `hailiq-backup` copies only the request log and `models.yaml`, so provider keys never leave
Voyager. If the disk is lost, paste the keys again from each provider's console.

**Locked out?** Five failed sign-ins from one address lock it out for 15 minutes (20 from
anywhere lock everyone out). Wait, or `docker compose restart hailiq`, which also signs out
every session. The audit log on the overview page shows each sign-in and change.

**Going back to an older version.** Version 1.1.0 reads fewer keys and keeps two files in other
places. Before checking it out:

1. On the Provider keys page, remove every key 1.1.0 doesn't know, or it won't start: Azure,
   Cloudflare, Deepgram, DeepInfra, Speechify, Venice, and the separate paid keys for OpenRouter
   and Gemini.
2. Stop HailIQ: `docker compose stop hailiq`.
3. Copy `config/models.yaml` somewhere outside the checkout, and keep it private. Checking out
   `v1.1.0` replaces it with the copy that version had in git.
4. Copy the app registry back to where 1.1.0 looks for it. An older `config/apps.yaml` can hold
   replaced keys or apps you have since turned off:
   `sudo install -m 0600 -o 10001 data/apps/apps.yaml config/apps.yaml`

Version 1.1.0 ignores app budgets, key limits and the Free checkbox, so all spending counts toward
the one overall cap.

## App registry

Compose keeps the model catalog in the read-only `config/` mount and puts the app registry
in the writable `data/apps/` directory. On the first start after this change, HailIQ copies an
existing `config/apps.yaml` to `data/apps/apps.yaml` (mode 600) and logs that it did. The
original stays in place; delete it once the dashboard shows the expected apps. If the copy
fails (for example, `data/` isn't writable by uid 10001), the container exits with a message
pointing here. Then copy it by hand:

```bash
docker compose stop hailiq
sudo install -d -m 0700 -o 10001 data data/apps
sudo install -m 0600 -o 10001 config/apps.yaml data/apps/apps.yaml
docker compose up -d --build
```

For a new install, create the directories and start Compose. The dashboard or
`docker compose exec hailiq hailiq-new-key <app>` creates the registry on the first write.
An external deployment may set `HAILIQ_APPS_PATH` to its own path. The registry directory
must allow creation of a lock and a same-directory temporary file so writes can replace
the registry atomically.

## Model catalog

`config/models.yaml` isn't in git. Edit it on your own machine and run `deploy/push-models.sh`,
which checks it, copies it to Voyager over SSH, keeps the replaced one as
`config/models.yaml.previous` and reloads HailIQ. If HailIQ never confirmed the one being
replaced, `.previous` stays as it was, so it is always one that worked. A new install starts from
`config/models.example.yaml`.

**Upgrading a checkout from when it was in git.** The pull that stops tracking the file also
deletes it, so save it first and put it back before anything reloads or restarts:

```bash
cd ~/hailiq &&
  cp -p config/models.yaml ~/models.yaml.keep &&
  git pull --ff-only &&
  cp -p ~/models.yaml.keep config/models.yaml &&
  docker compose up -d --build
```

Each step runs only if the one before it worked. If it stops, fix the cause and make sure
`config/models.yaml` is back (the copy is `~/models.yaml.keep`) before you go on.

HailIQ keeps running on the catalog it has loaded in the meantime. Do the same on any other
checkout that has your catalog.

**Backups.** `hailiq-backup` copies it to `data/backups/models-<date>.yaml` every night with the
log, so whatever copies that folder off the machine takes it too. To go back to one, copy it to
your own `config/models.yaml` and run `deploy/push-models.sh`. That also works when HailIQ is
down, which it is when `models.yaml` is missing; then `docker compose up -d` on Voyager.

## Verifying free credentials

Before enabling a free profile in `config/models.yaml`, verify in the provider's console
and terms that the exact account or project, key and listed endpoints have a hard zero-overage
limit. A free allowance, spend alert or credit display alone does not establish this.
Use the paid tier for endpoints that can bill after credits run out. A paid transcription,
speech or image model also needs a `price` in `models.yaml` (see the comments in
`config/models.example.yaml`).

Record it by ticking **Free** on the key's card on the Provider keys page. That covers every free
model that uses the key, takes effect at once, and makes HailIQ refuse paid calls with that key.
It also covers every ready-made voice the provider lists (`GET /v1/audio/voices`), whether or not
`models.yaml` names it, so tick it only for a key that can't be charged for those either. A
confirmation from before HailIQ listed voices doesn't cover them until you save the card again.
Unticking it turns those free models off. The command does the same for one profile:

```bash
docker compose exec hailiq hailiq-check-models --confirm-zero-overage groq_free
docker compose kill -s HUP hailiq
docker compose exec hailiq hailiq-check-models --alias fast
```

Verification is stored with the private credential and expires after 30 days. A free
profile with a key but no current verification is reported in the startup log, on the
dashboard's keys page and by `hailiq-alert`, which also warns 7 days before expiry. Repeat it
after rotation, adding endpoints, or a change to the provider's terms or billing settings.
Remove the affected route or key before allowing a project to bill for overage. Profiles
can use the dashboard-managed provider slot, or a separate slot such as `groq__free_project`
in `data/provider-keys.json` for a different account. Set that profile's `secret_ref` to
the named slot and manage its credential in the mode-600 file on Voyager. Keep provider-side
hard spend limits on paid accounts where the provider supports them.

## Spending limits

Each key on the Provider keys page can have a monthly limit in dollars. HailIQ counts the most a
call could cost before sending it, and refuses it if that doesn't fit under the key's limit or under
`monthly_paid_cap_usd`, which covers all paid use. Months are UTC. A limit counts only what HailIQ
spends with that key, from the version that added limits on; it doesn't change the provider's own
limit. Going back to an older HailIQ version drops these limits.

Each app on the Apps page can also have a monthly budget, checked the same way. By default an app's
spend counts toward the overall total and stops at `monthly_paid_cap_usd` as well. Set "Counts toward
the overall total" to no to keep it separate: the app then ignores that cap, even a cap of 0, and
stops only at its own budget (which it must have) and at the limit of the key it uses. Changing the
setting affects new requests; spend already logged stays where it was counted. An app's budget counts
all its spend this month, from the version that added budgets on. An older HailIQ version ignores
these settings and counts everything toward the total.

A paid model needs a known price. LiteLLM lists many, but not all, and some at $0, which HailIQ
refuses. Give those a `price` in `models.yaml`, in dollars per million tokens. Every paid OpenRouter
model needs one, because it is also the most HailIQ lets a host charge; without it the model is
skipped as `no_price`.

## The jobs

| Command | Schedule | What it does |
| --- | --- | --- |
| `hailiq-backup` | nightly | Copies `data/hailiq.db` to `data/backups/hailiq-<date>.db` with SQLite's online backup, checks the copy, keeps the newest 14. Alerts if it fails. |
| `hailiq-alert` | hourly | Calls `/health` and `/usage`. Alerts if HailIQ is down, the log can't be written, no enabled app has an eligible chat route under its defaults, a reply is malformed, the admin key is missing (unless `--no-spend-check`), or committed paid spend is at 80% of the cap or of an app's own budget. `--always` also sends an all-good summary (Mondays). Exit 0 fine, 1 problem found, 2 the alert couldn't be delivered. |
| `hailiq-watch-models` | Mondays | Probes eligible configured free routes, compares provider listings with the catalog and last week's listings, and writes `data/reports/models-<date>.md`, plus a `.json` of the results that the dashboard shows on Overview and Models as soon as the run ends. "Run model check now" on the Models page runs the same job inside the HailIQ container, with its output in the container log instead of `~/hailiq-cron.log`. A rate limit, a provider-side error or a timeout is listed as temporarily unavailable and doesn't set "needs attention" unless it happens on three check days in a row; any other failure does. A missing listing plus a model-not-found probe establishes retirement. Other probe failures leave the absence unconfirmed. Newly discovered routes are leads until a credential and exact endpoint are verified. |

## When an alert arrives

- **HailIQ is not answering.** `docker compose ps` and `docker compose logs --tail 100 hailiq`.
  Restart with `docker compose restart hailiq` (`up -d` leaves a running but unhealthy
  container alone). Log lines carry `request=<id>`, matching the `X-HailIQ-Request-Id` header.
- **Up but can't serve chat.** Check enabled apps' defaults, provider keys and free billing
  verification, cooldowns, and remaining paid budget. The Docker healthcheck uses database liveness.
- **The log can't be written** (`db not_writable`). Check free disk space (`df -h`) and that
  `data/` is still owned by the container user (uid 10001).
- **Spend at 80% of the cap.** `curl -H "Authorization: Bearer $HAILIQ_ADMIN_KEY" http://<voyager>:8080/usage`
  shows recorded charges and unsettled reservations. At the cap, HailIQ refuses new paid
  attempts with HTTP 402. Unsettled attempts from a crash or failed log write retain their
  reservations for that UTC billing period.
- **Models need attention.** Read the report on the dashboard (`/admin/models`) or in
  `data/reports/`. For a gone model, try the
  suggested replacement, run `hailiq-check-models --alias <alias>` (and `--tools`), check the
  provider's data terms, then edit `config/models.yaml` and run
  `deploy/push-models.sh`.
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
`data/backups/pre-restore-<time>.db` before replacing it. A restore blocks paid dispatch
until the next UTC billing month, since the backup may omit charges and reservations.
Free routes and historical usage remain available. To restore on a new machine, copy a file
from `~/Backups/HailIQ/` on the Mac into that machine's `data/backups/` first.

## Trust boundaries

- `/usage`, `/admin` and `/v1` share one listener. The admin key is separate and checked in constant
  time, but anything that can reach port 8080 (the tailnet, and containers on `hailiq-apps`)
  can try it. Keep the tailnet ACLs to your own devices, and only put app containers you
  trust on `hailiq-apps`. Sign-in is throttled, and a signed-in session can change provider
  keys and apps, so sign out on shared devices.
- The scheduled jobs run from the same image with the same `.env` (provider keys included).
  They only need the admin key and the ntfy settings; that wider access is accepted for a
  single-owner server. Traffic on the compose networks is plain HTTP inside Docker's bridge.
- Whoever can run `docker` on Voyager can read every key: treat the `docker` group as root.
