# Step 7: alerts and the "I'm going" escalation ladder

A fall that nobody hears about is worth nothing. In a ward or an old-age home the
real failure is not a missed detection but **an alert that everyone assumes
someone else is handling**. So every alert here waits for one named person to
say *"I'm going"*, and keeps escalating until someone does.

```
demo_live.py  --writes-->  runs/events.jsonl  --followed by-->  alert_service.py
 (camera, fall model,       alert / update / cancelled           escalation ladder
  severity, bed exit)       warning (bed_exit, unsteady, ...)     Telegram / WhatsApp / e-mail
  + privacy-filtered         + room, time, severity, snapshot     room alarm sound
    snapshot (runs/snapshots)                                     runs/alerts/{log,incidents,feedback}
```

## What staff receive

```
🚨 FALL - Room 1 (Ward A) at 10:42:13  (#7)
🔴 Severity 82/100 RED: lying still, no answer for 40 s
person 3, zone floor, confident fall, no answer
Tap "I'm going" if you will attend, or pass it on.
[✅ I'm going]  [↪️ Can't, pass on]  [🚫 False alarm]
```

With the privacy-filtered snapshot (blurred face or skeleton only, exactly what the
screen shows; raw frames are never saved). Set `image: false` for a contact (family
outside the hospital) to send text only.

## The ladder (configs/alerts.yaml)

| Situation | What happens |
|---|---|
| fall alert / bed exit | level 0 (ward nurses) get it with buttons; room alarm beeps at the nurse station |
| nobody answers | reminder every `repeat_s` (60 s) to everyone notified |
| still nobody after `wait_s` | next level is added (charge nurse, then doctor / family) |
| "Can't, pass on" | that person gets no more reminders; if the whole level passed, the next level is added at once |
| "I'm going" | reminders and alarm stop, everyone else is told "Ravi is going (after 42 s)" |
| accepted but not resolved in `going_timeout_s` (10 min) | ladder restarts one level up |
| "Resolved" | closed; the responder is asked how serious it was (minor / moderate / serious) |
| "False alarm" | closed and saved to `runs/alerts/feedback.jsonl` |
| severity RED | starts at `red_start_level` (nurses and charge nurse at once); a case turning RED while unanswered jumps there |
| voice check / camera cancels | everyone notified gets "Cancelled, no need to go" |
| sit-up in bed, unsteady | one message (`notify`), no reminders |
| everyone on every level passed | reminders keep going to everyone: a fall is never dropped |

## Learning from staff

`runs/alerts/feedback.jsonl` holds every false alarm and every severity rating with the
original event (severity features included). Use it to:

```powershell
# fine-tune the severity score on the nurses' ratings (step 5)
python scripts\train_severity.py --init configs\severity_model.json --feedback runs\alerts\feedback.jsonl
```

and to count false alarms per room and hour (step 8 dashboard), pick a stricter
threshold, or add those time spans as hard negatives if you saved the video.

## Windows setup (repo at D:\privacy-preserving-foundation-model-project)

```powershell
cd D:\privacy-preserving-foundation-model-project
git pull
pip install -r requirements.txt

# 1) try it with no accounts: everything is printed, a fake fall is injected
python scripts\alert_service.py --dry-run --test fall
#    then type:  list    pass 1 asha    go 1 ravi    done 1 ravi    rate 1 red    (Ctrl+C to stop)
```

### Telegram bot (free, real buttons, about 5 minutes)

1. In Telegram search for **@BotFather** (blue tick), press Start, send `/newbot`.
2. Give it a name (e.g. `Ward A Fall Alerts`) and a username ending in `bot` (e.g. `warda_fall_bot`).
3. BotFather replies with a token like `123456789:AAH...`. Keep it secret.
4. Create your `.env` and paste the token:
   ```powershell
   copy .env.example .env
   notepad .env
   ```
   `TELEGRAM_BOT_TOKEN=123456789:AAH...`
5. Every staff phone opens the bot (`t.me/warda_fall_bot`) and presses **Start**.
6. Get their chat ids:
   ```powershell
   python scripts\alert_service.py --telegram-ids
   ```
   It prints lines like `Asha: telegram: "987654321"`.
7. Put them in your contact list:
   ```powershell
   copy configs\contacts.example.yaml configs\contacts.yaml
   notepad configs\contacts.yaml
   ```
8. Test: `python scripts\alert_service.py --test fall` and press the buttons on the phone.

A group works too: add the bot to a group, send `/start` in it, and use the group's
(negative) chat id for a contact called e.g. `ward_group`.

### E-mail (Gmail)

1. Turn on 2-step verification for the Google account.
2. Create an App Password at <https://myaccount.google.com/apppasswords>.
3. In `.env`: `SMTP_USER=you@gmail.com`, `SMTP_PASSWORD=<16-letter app password>` (host and port are already set).
4. Add `email:` to the contacts.

### WhatsApp

* **CallMeBot** (`backend: callmebot`, free, text + links, no image): each person adds
  the CallMeBot number and sends it the activation message from
  <https://www.callmebot.com/blog/free-api-whatsapp-messages/>, gets a personal API
  key back, and you put `whatsapp: "+91..."` and `callmebot_key:` in their contact.
* **Meta WhatsApp Cloud API** (`backend: cloud`, sends the image): create an app at
  developers.facebook.com, add WhatsApp, copy the temporary token and phone number id
  into `.env` (`WHATSAPP_TOKEN`, `WHATSAPP_PHONE_ID`) and add up to 5 test numbers.
  Meta only delivers free-form messages within 24 h after the recipient last wrote to
  the business number, so have each person send "hi" first on demo day.

WhatsApp and e-mail have no buttons, so they get links. To make the links work,
set `web.base_url` to the laptop's Wi-Fi address: run `ipconfig`, take the
"IPv4 Address" of the Wi-Fi adapter, e.g. `base_url: "http://192.168.1.10:8000"`.
Phones must be on the same Wi-Fi; allow Python through Windows Firewall when asked
(Private networks). Opening a link shows one button; only pressing it counts, so a
chat app's link preview can never accept an alert by itself. Links are signed per
person, so one nurse cannot answer for another.

### Running with the camera

```powershell
# one window: camera + alerts
python scripts\demo_live.py --source ipwebcam:192.168.1.5 --fall-model runs\hardneg_student\student_best.pt --zones configs\zones\room1.json --alerts

# or two terminals (the alert service keeps running if the camera demo restarts)
python scripts\demo_live.py --source ipwebcam:192.168.1.5 --fall-model runs\hardneg_student\student_best.pt --zones configs\zones\room1.json
python scripts\alert_service.py
```

The `camera` name in the zones file is mapped to a room name under `rooms:` in
`configs/alerts.yaml`.

## Files

| File | Content |
|---|---|
| `runs/events.jsonl` | what the camera decided (now with `camera`, `run`, `image`) |
| `runs/snapshots/*.jpg` | privacy-filtered picture of each alert / warning |
| `runs/alerts/log.jsonl` | every step of every incident (sent, reminder, level, accepted, ...) with times |
| `runs/alerts/incidents.json` | current state of each incident: responder, response time, rating |
| `runs/alerts/feedback.jsonl` | false alarms and severity ratings for learning |
| `.env`, `configs/contacts.yaml` | secrets and people: git-ignored, never committed |

## Limits

* If the alert service is restarted, open and accepted incidents are taken back from `runs/alerts/incidents.json` and reminders start again at once. Ladders running inside `demo_live.py --alerts` stop with the demo, so use the separate `scripts/alert_service.py` for anything longer than a demo.
* The service runs on one laptop; in a real deployment it would run on an always-on
  mini PC with a UPS, and the WhatsApp Cloud API would need approved templates.
* The alarm sound plays on the laptop running the service (the nurse station), not in the patient's room.
