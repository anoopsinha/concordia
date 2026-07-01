"""SQLite-backed accounts, per-user digital twins, and global forum settings.

Pure persistence/auth helpers for the social-network web app: no Flask app
object here, just functions plus a `login_required` decorator. All state lives
under ``<app dir>/data/`` (gitignored): ``app.db`` (accounts + global forum
settings + app secret). The persisted post log lives alongside it as
``posts_log.jsonl`` (path exported here, written by app.py).
"""

import contextlib
import functools
import json
import os
import secrets
import sqlite3

import flask
from werkzeug.security import check_password_hash
from werkzeug.security import generate_password_hash


_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
_DB_PATH = os.path.join(_DATA_DIR, 'app.db')
POSTS_LOG_PATH = os.path.join(_DATA_DIR, 'posts_log.jsonl')

_DEFAULT_TWIN_MODEL = 'gemini-2.5-flash'


def data_dir():
  """Return the data directory, creating it if needed."""
  os.makedirs(_DATA_DIR, exist_ok=True)
  return _DATA_DIR


@contextlib.contextmanager
def _db():
  """Yield a row-dict SQLite connection; commit on success, always close."""
  data_dir()
  conn = sqlite3.connect(_DB_PATH)
  conn.row_factory = sqlite3.Row
  try:
    yield conn
    conn.commit()
  finally:
    conn.close()


def init_db(default_forum_settings):
  """Create tables (if needed) and seed global forum settings + app secret."""
  with _db() as conn:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          username TEXT UNIQUE NOT NULL,
          password_hash TEXT NOT NULL,
          twin_enabled INTEGER NOT NULL DEFAULT 1,
          twin_prompt TEXT NOT NULL DEFAULT '',
          twin_model TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS forum_settings (
          id INTEGER PRIMARY KEY CHECK (id = 1),
          forum_name TEXT NOT NULL,
          premise TEXT NOT NULL,
          gm_model TEXT NOT NULL,
          actors_json TEXT NOT NULL,
          question TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS app_meta (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );
        """
    )
    # Migrate older DBs that predate the question column.
    cols = [r[1] for r in conn.execute('PRAGMA table_info(forum_settings)')]
    if 'question' not in cols:
      conn.execute(
          "ALTER TABLE forum_settings ADD COLUMN question TEXT NOT NULL"
          " DEFAULT ''"
      )
    seeded = conn.execute('SELECT id FROM forum_settings WHERE id = 1').fetchone()
    if seeded is None:
      conn.execute(
          'INSERT INTO forum_settings'
          ' (id, forum_name, premise, gm_model, actors_json, question)'
          ' VALUES (1, ?, ?, ?, ?, ?)',
          (
              default_forum_settings['forum_name'],
              default_forum_settings['premise'],
              default_forum_settings['gm_model'],
              json.dumps(default_forum_settings['actors']),
              default_forum_settings.get('question', ''),
          ),
      )


def get_secret_key():
  """Return a stable Flask secret key (from APP_SECRET env or DB-stored)."""
  with _db() as conn:
    row = conn.execute(
        "SELECT value FROM app_meta WHERE key = 'secret'"
    ).fetchone()
    if row:
      return row['value']
    secret = os.environ.get('APP_SECRET') or secrets.token_hex(32)
    conn.execute(
        "INSERT INTO app_meta (key, value) VALUES ('secret', ?)", (secret,)
    )
    return secret


# --- users -----------------------------------------------------------------


def create_user(username, password, twin_model=_DEFAULT_TWIN_MODEL):
  """Create a user; raise ValueError if invalid or the name is taken."""
  username = (username or '').strip()
  if not username or not password:
    raise ValueError('Username and password are required.')
  if ' (twin)' in username:
    raise ValueError('Username may not contain "(twin)".')
  with _db() as conn:
    exists = conn.execute(
        'SELECT 1 FROM users WHERE username = ?', (username,)
    ).fetchone()
    if exists:
      raise ValueError('That username is already taken.')
    cur = conn.execute(
        'INSERT INTO users'
        ' (username, password_hash, twin_enabled, twin_prompt, twin_model)'
        ' VALUES (?, ?, 1, ?, ?)',
        (username, generate_password_hash(password), '', twin_model),
    )
    return cur.lastrowid


def verify_login(username, password):
  """Return the user row (dict) if credentials are valid, else None."""
  with _db() as conn:
    row = conn.execute(
        'SELECT * FROM users WHERE username = ?', ((username or '').strip(),)
    ).fetchone()
  if row and check_password_hash(row['password_hash'], password or ''):
    return dict(row)
  return None


def get_user(user_id):
  with _db() as conn:
    row = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
  return dict(row) if row else None


def update_twin(user_id, enabled, prompt, model):
  """Update the logged-in user's digital-twin config."""
  with _db() as conn:
    conn.execute(
        'UPDATE users SET twin_enabled = ?, twin_prompt = ?, twin_model = ?'
        ' WHERE id = ?',
        (1 if enabled else 0, prompt or '', model or _DEFAULT_TWIN_MODEL,
         user_id),
    )


def twin_actors():
  """Actor dicts for every twin-enabled user: name '<username> (twin)'."""
  with _db() as conn:
    rows = conn.execute(
        'SELECT username, twin_prompt, twin_model FROM users'
        ' WHERE twin_enabled = 1 ORDER BY id'
    ).fetchall()
  return [
      {
          'name': f"{r['username']} (twin)",
          'personality': (
              r['twin_prompt'] or f"{r['username']} is a forum member."
          ),
          'model': r['twin_model'] or _DEFAULT_TWIN_MODEL,
      }
      for r in rows
  ]


# --- global forum settings -------------------------------------------------


def get_forum_settings():
  with _db() as conn:
    row = conn.execute(
        'SELECT * FROM forum_settings WHERE id = 1'
    ).fetchone()
  return {
      'forum_name': row['forum_name'],
      'premise': row['premise'],
      'gm_model': row['gm_model'],
      'question': row['question'] if 'question' in row.keys() else '',
      'actors': json.loads(row['actors_json']),
  }


def save_forum_settings(settings):
  with _db() as conn:
    conn.execute(
        'UPDATE forum_settings SET forum_name = ?, premise = ?, gm_model = ?,'
        ' actors_json = ?, question = ? WHERE id = 1',
        (
            settings['forum_name'],
            settings['premise'],
            settings['gm_model'],
            json.dumps(settings['actors']),
            settings.get('question', ''),
        ),
    )


# --- auth gate -------------------------------------------------------------


def login_required(view):
  @functools.wraps(view)
  def wrapped(*args, **kwargs):
    if not flask.session.get('user_id'):
      return flask.redirect(flask.url_for('login'))
    return view(*args, **kwargs)

  return wrapped


def current_user():
  user_id = flask.session.get('user_id')
  return get_user(user_id) if user_id else None
