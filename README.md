# Codex Scout

A small Python system that will discover policy documents, extract structured
records from them, store those records in a local database, and let a human
review them in a Streamlit app.

This repository currently contains **Stage 0** — the foundations only. No
discovery, fetching, LLM calls, or review app exist yet. What is here now is:

- A configuration loader that reads `config/*.yaml` and `.env`.
- A logging setup that writes to both the screen and `data/scout.log`.
- A thin database layer with numbered migrations and a starter schema.
- A placeholder `config/schema.yaml` you will replace later.

## What you need before you start

- Python 3.11 or newer, already installed.
- A terminal (Terminal on macOS/Linux, PowerShell or Command Prompt on Windows).

## Setup steps (for a non-technical user)

Run these commands from the folder that contains this README.

**1. Create and activate a virtual environment**

macOS / Linux:
```
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**2. Install the dependencies**

```
pip install -r requirements.txt
```

**3. Create your `.env` file**

macOS / Linux:
```
cp .env.example .env
```

Windows:
```
copy .env.example .env
```

Open `.env` in any text editor and paste your DeepSeek API key after
`DEEPSEEK_API_KEY=`. You do not need the key yet at Stage 0, but it is good
to set up now.

**4. Create the database**

```
python tools/init_db.py
```

You should see a friendly list of tables printed to the screen. The database
file lives at `data/codex.db`.

**5. Run the tests**

```
python -m pytest
```

All tests should pass. If any test fails, re-read the error — the messages
are written in plain English on purpose.

## Project layout

- `config/` — YAML files (schema, rubrics, validation rules, policy words).
- `scout/` — application code. `config.py`, `log.py`, and `db.py` exist today.
- `tools/` — helper scripts such as `init_db.py`.
- `tests/` — automated tests.
- `data/` — local database, logs, and downloaded texts (all ignored by git).

## Replacing the schema later

`config/schema.yaml` is a placeholder containing only the 16 column names you
expect in the final spreadsheet. When you replace it with the real schema, the
database's `events` table will pick up the new column names **only for new
databases**. If you already have a `data/codex.db` file, delete it and re-run
`python tools/init_db.py` to rebuild it with the new columns.