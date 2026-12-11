# Step 8: nurse dashboard

One page at the nurse station (or on any phone on the same Wi-Fi) that answers:
*who needs someone right now, is every camera alive, how fast do we respond, and
how often do we get false alarms?* It is served by the step 7 alert service, so
there is nothing extra to start.

```bat
cd /d D:\privacy-preserving-foundation-model-project
.venv\Scripts\activate
python scripts\alert_service.py
:: the log prints:  dashboard: http://192.168.1.10:8000/   -> open it on the laptop or a phone
```

Optional password: put `DASHBOARD_PASSWORD=...` in `.env` (the browser asks for it;
any user name). Without it anyone on the same Wi-Fi can open the page. The signed
"I'm going" links in WhatsApp / e-mail keep working without the password.

![Live tab (sample data)](img/dashboard_live_sample.png)

## Tabs

| Tab | What it shows |
|---|---|
| **Live** | today's tiles (alerts, waiting now, median response, false alarms, escalations); every open incident with snapshot, severity, how long it has waited, ladder level and reminders, and buttons **I'm going / Can't, pass on / False alarm / Resolved** (choose "I am ..." once, top right); one card per camera with the latest privacy-filtered frame, people in view, fps, privacy mode, alarm / warning, online or offline, and its fall-risk score (step 6) |
| **History** | 7 / 14 / 30 days: alerts, falls, bed exits, false-alarm rate, median and 90th-percentile time to "I'm going", escalations; alerts per day (real / false / cancelled), median response per day, alerts by hour of day; the full incident list with snapshots; CSV download |
| **Daily report** | one day: tiles, per room, per staff member (how many accepted, median and slowest response), and a printable handover report (`/report/<day>`, Print -> Save as PDF) |
| **False alarms** | last 30 days of alerts a nurse marked false, per room and most common hour, with snapshots: where to tighten thresholds or add hard negatives |

![History tab (sample data)](img/dashboard_history_sample.png)

*The screenshots use simulated incidents to show the layout; they are not results.*

## Definitions (use the same ones in the report)

* **Response time** = time from the alert to the first "I'm going".
* **False-alarm rate** = false alarms / (resolved + false alarms). Alerts cancelled by the
  voice check + camera never reached anyone as an alert to attend and are counted separately.
* **Escalated** = the alert reached level 1 or higher (nobody on the first level accepted in time,
  everyone passed, or it was RED).

## Without the dashboard

```bat
python scripts\daily_report.py                      :: today, printed + runs\reports\<day>.html
python scripts\daily_report.py --day 2026-12-11 --days 14 --json results\alerts_14d.json
```

The JSON has the day, the 14-day trend and the period totals, ready for the evaluation chapter
(response time and false alarms per day).

## How it works

* `scripts/demo_live.py` writes `runs/status/<camera>.json` and `.jpg` once a second
  (`--no-status` turns it off). The picture is the privacy-filtered frame from the demo window.
* The alert service keeps `runs/alerts/incidents.json` up to date; the page polls
  `/api/live` every 2 s. Buttons post to `/api/act`, which goes through the same
  escalation ladder as Telegram and the links.
* Python standard library server, plain HTML / JS, no extra packages and no internet
  needed (works on a hospital LAN).
* If the alert service restarts, open incidents are restored from `incidents.json` and
  their reminders start again.

## Limits

* One alert service per ward laptop; several laptops would need a shared database.
* HTTP on the local network, not HTTPS: fine for a demo on a private Wi-Fi, not for the internet.
