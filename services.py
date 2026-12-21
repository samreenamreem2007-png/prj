"""Translations, speech and SQLite history."""
import io
import sqlite3
from contextlib import closing

from gtts import gTTS

from core import ROOT

LANGUAGES = {"English": "en", "Hindi": "hi", "Telugu": "te"}
PHRASES = {
    "HELLO": {"en": "hello", "hi": "नमस्ते", "te": "నమస్తే"},
    "YES": {"en": "yes", "hi": "हाँ", "te": "అవును"},
    "NO": {"en": "no", "hi": "नहीं", "te": "కాదు"},
    "HELP": {"en": "help", "hi": "मदद", "te": "సహాయం"},
    "WATER": {"en": "water", "hi": "पानी", "te": "నీరు"},
}


def to_sentence(words, code):
    """Joins recognised words. This is not grammatical ISL translation."""
    return " ".join(PHRASES.get(w, {}).get(code, w.lower()) for w in words)


def speak(text, code, slow=False):
    buffer = io.BytesIO()
    gTTS(text=text, lang=code, slow=slow).write_to_fp(buffer)
    return buffer.getvalue()


def query(sql, args=()):
    with closing(sqlite3.connect(ROOT / "history.db")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS history"
                   "(time TEXT DEFAULT (datetime('now','localtime')), language TEXT, text TEXT)")
        return db.execute(sql, args).fetchall()
