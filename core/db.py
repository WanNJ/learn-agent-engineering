# core/db.py
import sqlite3
import datetime as dt
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "calls.sqlite"

# USD per million tokens: (input, output, cache_write_5m, cache_read)
PRICING = {
    "claude-haiku-4-5-20251001": (1.00, 5.00, 1.25, 0.10),
    "claude-sonnet-4-6": (3.00, 15.00, 3.75, 0.30),
    "claude-opus-4-8": (5.00, 25.00, 6.25, 0.50),
}


def cost_usd(model: str, usage) -> float:
    inp, out, cw, cr = PRICING[model]
    it = getattr(usage, "input_tokens", 0) or 0
    ot = getattr(usage, "output_tokens", 0) or 0
    cwt = getattr(usage, "cache_creation_input_tokens", 0) or 0
    crt = getattr(usage, "cache_read_input_tokens", 0) or 0
    return (it * inp + ot * out + cwt * cw + crt * cr) / 1_000_000


class CallDB:
    def __init__(self, db_path=DB_PATH):
        self.db_path = Path(db_path)
        self._init()

    def _init(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as c:
            c.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY,
                ts TEXT NOT NULL, project TEXT, model TEXT NOT NULL,
                input_tokens INT, output_tokens INT,
                cache_read_tokens INT, cache_write_tokens INT,
                latency_ms INT, cost_usd REAL,
                stream INT, ok INT, error TEXT)""")

    def log(self, *, project, model, usage=None, latency_ms, streamed, ok, error=None):
        usd = cost_usd(model, usage) if usage else 0.0
        with sqlite3.connect(self.db_path) as c:
            c.execute(
                """INSERT INTO calls
                (ts,project,model,input_tokens,output_tokens,
                 cache_read_tokens,cache_write_tokens,latency_ms,
                 cost_usd,stream,ok,error)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    dt.datetime.now(dt.timezone.utc).isoformat(),
                    project,
                    model,
                    getattr(usage, "input_tokens", 0) if usage else 0,
                    getattr(usage, "output_tokens", 0) if usage else 0,
                    getattr(usage, "cache_read_input_tokens", 0) if usage else 0,
                    getattr(usage, "cache_creation_input_tokens", 0) if usage else 0,
                    latency_ms,
                    usd,
                    int(streamed),
                    int(ok),
                    error,
                ),
            )
        return usd
