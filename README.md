# Camera Attendance System

Face-recognition attendance for a USB webcam (tested layout: Logitech on macOS), with a
web dashboard and NVIDIA NIM integration.

## How it works

| Part | Where it runs | What it does |
|---|---|---|
| Face detection + matching | Locally (OpenCV YuNet + SFace) | Finds faces in the live feed and matches them to enrolled people in real time |
| Anti-spoofing check | NVIDIA NIM vision model | Before a check-in is recorded, a snapshot is sent to NIM to reject photos and phone screens |
| Attendance assistant | NVIDIA NIM chat model | Answers questions about the last 30 days of records |
| Storage | Local SQLite (`data/attendance.db`) | People, face embeddings, records, activity log, settings |

## Setup

```bash
uv venv --python 3.11 .venv
```
```bash
uv pip install --python .venv/bin/python -r requirements.txt
```
```bash
.venv/bin/python scripts/download_models.py
```

Put your NVIDIA key in `.env` (`NVIDIA_API_KEY=nvapi-...`). Get one at https://build.nvidia.com.

## Run

```bash
.venv/bin/python run.py
```

Open http://127.0.0.1:8000. The first time, macOS asks for camera access for the app
you launched it from (Terminal, iTerm, …). Allow it, then start `run.py` again.

## Using it

1. **People → Add person**, then **Enrol face**: the person looks at the camera while 5 samples are taken (or upload a photo).
2. **Live**: recognised people are checked in automatically. A sighting at least 30 minutes after check-in is recorded as check-out (the latest sighting wins).
3. **Records**: daily roster with absentees, manual corrections, 14-day chart, CSV export.
4. **Assistant**: ask questions in plain language.
5. **Settings**: late cut-off, match threshold, anti-spoofing options, camera selection, NIM connection test.

If the built-in camera opens instead of the Logitech, pick the other device in
**Settings → Camera** (or set `CAMERA_INDEX` in `.env`).

## Things to know

- **Models**: NIM model IDs are set in `.env` (`NIM_VISION_MODEL`, `NIM_CHAT_MODEL`). The catalogue changes; **Settings → Test connection** shows whether each one is available to your key.
- **Anti-spoofing is a deterrent, not a guarantee.** A general vision model catches obvious photo and phone-screen attempts, but it is not certified liveness detection.
- **Privacy**: face embeddings and snapshots stay in `data/`. With anti-spoofing on, one snapshot per check-in is sent to NVIDIA. The assistant sends names and attendance records. Turn either off if that is not acceptable, and tell the people you enrol.
- **Access**: the dashboard has no login and listens on `127.0.0.1` only. Do not change `HOST` to expose it on a network without adding authentication.
- **Accuracy**: raise the match threshold in Settings if people are confused with each other; lower it if enrolled people show as Unknown. Good, even lighting matters most.

## My services

I'm **Mubashir Hussain**, a forward deployed engineer in Lahore, working remotely with businesses worldwide. I build:

- **AI agents and chatbots** that answer customers, quote jobs and book appointments from your real data, with a person approving anything sensitive
- **WhatsApp Business API** setups: shared inbox, approved templates and an AI assistant
- **MCP servers and connectors**, so Claude, ChatGPT and other assistants can use your data safely
- **API and CRM/ERP integrations**, so data moves between your systems by itself
- **AI workflow automation** for documents, follow-ups and lead routing
- **Custom web apps**: booking systems, dashboards, customer portals and business websites

[Book a free call](https://mubashirhussain.com/book) · [Services and prices](https://mubashirhussain.com/services) · [Work](https://mubashirhussain.com/projects) · [hello@mubashirhussain.com](mailto:hello@mubashirhussain.com)
