"""Interactive multi-user social-network web app backed by a Concordia sim.

Run it (with POE_API_KEY in the environment / loaded from .env):

    ./venv/bin/python examples/social_network_app/app.py

Then open http://127.0.0.1:5000 and sign up / log in. All users share one
forum: each user's digital twin (configured on their account) joins the cast,
and users post as themselves. Posts are persisted to a JSONL log so the feed
survives restarts. The simulation runs in a background thread, paused, and is
advanced a few steps each time the reader clicks "Load more posts".
"""

import datetime
import json
import os
import pathlib
import sys
import threading

# Ensure this script's directory is importable (some environments enable
# PYTHONSAFEPATH, which stops Python from auto-adding the script directory).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import auth  # noqa: E402  (local module, after sys.path fix)
import social_network_sim as sim_lib  # noqa: E402

from concordia.environment import step_controller as step_controller_lib  # noqa: E402
import flask  # noqa: E402


def _load_dotenv():
  """Load KEY=VALUE pairs from the repo-root .env if not already set."""
  env_path = pathlib.Path(__file__).resolve().parents[2] / '.env'
  if not env_path.exists():
    return
  for line in env_path.read_text().splitlines():
    line = line.strip()
    if line and not line.startswith('#') and '=' in line:
      key, value = line.split('=', 1)
      os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def _default_forum_settings():
  """Global forum defaults (forum-level only; twins are per-account)."""
  base = sim_lib.default_settings()
  return {
      'forum_name': base['forum_name'],
      'premise': base['premise'],
      'gm_model': base['gm_model'],
      'actors': base['actors'],
  }


_STEPS_PER_BATCH = 5
_MAX_STEPS_PER_BATCH = 30
_TOTAL_MAX_STEPS = 100_000

# If SIGNUP_INVITE_CODE is set (recommended before exposing the app publicly),
# new signups must supply it. Empty => open signup (fine for local-only use).
_SIGNUP_INVITE = os.environ.get('SIGNUP_INVITE_CODE', '').strip()
_INVITE_REQUIRED = bool(_SIGNUP_INVITE)

# Daily caps on /more (the only endpoint that spends LLM/API credits). Each
# /more advances a batch of steps. Counters are in-memory and reset at UTC
# midnight (and on server restart). Tune via env vars.
_MORE_PER_USER_DAILY = int(os.environ.get('MORE_DAILY_LIMIT_PER_USER', '50'))
_MORE_GLOBAL_DAILY = int(os.environ.get('MORE_DAILY_LIMIT_GLOBAL', '200'))
_rate_lock = threading.Lock()
_rate = {'day': None, 'global': 0, 'users': {}}


def _more_allowed(user_id):
  """Return (allowed, message). Counts one /more against the daily caps."""
  today = datetime.date.today().isoformat()
  with _rate_lock:
    if _rate['day'] != today:
      _rate['day'] = today
      _rate['global'] = 0
      _rate['users'] = {}
    if _rate['global'] >= _MORE_GLOBAL_DAILY:
      return False, (
          f'Daily forum-wide limit reached ({_MORE_GLOBAL_DAILY} loads). '
          'Try again tomorrow.'
      )
    used = _rate['users'].get(user_id, 0)
    if used >= _MORE_PER_USER_DAILY:
      return False, (
          f'You have hit your daily limit ({_MORE_PER_USER_DAILY} loads). '
          'Try again tomorrow.'
      )
    _rate['global'] += 1
    _rate['users'][user_id] = used + 1
    return True, None

app = flask.Flask(__name__)
auth.init_db(_default_forum_settings())


def _sync_question_from_code():
  """Make the code's FOCUS_QUESTION the source of truth on each launch.

  The forum question is persisted in the DB (and editable in the UI), so a
  later edit to sim_lib.FOCUS_QUESTION would otherwise be ignored for an
  already-seeded DB. Re-sync it here so restarting the app picks up code edits.
  """
  forum = auth.get_forum_settings()
  if forum.get('question') != sim_lib.FOCUS_QUESTION:
    forum['question'] = sim_lib.FOCUS_QUESTION
    auth.save_forum_settings(forum)


_sync_question_from_code()
app.secret_key = auth.get_secret_key()

# Shared simulation state. _cond guards step accounting; _request_lock
# serializes /more, /all, /post and /configure so we never step or rebuild
# concurrently. The forum is shared across all logged-in users.
_state = {
    'sim': None,
    'controller': None,
    'thread': None,
    'settings': None,
    'embedder': None,
    'seen': sim_lib.new_seen(),
    'steps_done': 0,
    'started': False,
    'finished': False,
    'gen': 0,
}
_cond = threading.Condition()
_request_lock = threading.Lock()


def _current_settings():
  """Combine global forum settings with all users' twins into one roster."""
  forum = auth.get_forum_settings()
  return {
      'forum_name': forum['forum_name'],
      'premise': forum['premise'],
      'question': forum.get('question') or sim_lib.FOCUS_QUESTION,
      'gm_model': forum['gm_model'],
      # Twins are folded into the actor roster; effective_actors() then returns
      # this list as-is (no per-settings twin to add).
      'actors': list(forum['actors']) + auth.twin_actors(),
      'twin': {'enabled': False},
  }


def _author_models():
  """Map actor name -> model name for the current roster (for badges)."""
  settings = _state['settings'] or {}
  return {a['name']: a['model'] for a in settings.get('actors', [])}


def _build_and_start(settings):
  """(Re)build the shared simulation from settings; start its bg thread."""
  gm_model, agent_models = sim_lib.build_model_clients(settings)
  if _state['embedder'] is None:
    _state['embedder'] = sim_lib.build_embedder()
  gen = _state['gen'] + 1
  sim = sim_lib.build_simulation(
      settings, gm_model, agent_models, _state['embedder']
  )
  controller = step_controller_lib.StepController(start_paused=True)
  with _cond:
    _state.update(
        gen=gen, settings=settings, sim=sim, controller=controller,
        seen=sim_lib.new_seen(), steps_done=0, finished=False, started=True,
    )

  def on_step(_step_data):
    with _cond:
      if _state['gen'] == gen:
        _state['steps_done'] += 1
        _cond.notify_all()

  def run():
    try:
      sim.play(
          max_steps=_TOTAL_MAX_STEPS,
          step_controller=controller,
          step_callback=on_step,
      )
    finally:
      with _cond:
        if _state['gen'] == gen:
          _state['finished'] = True
        _cond.notify_all()

  thread = threading.Thread(target=run, daemon=True)
  _state['thread'] = thread
  thread.start()


def _ensure_started():
  if _state['started']:
    return
  _build_and_start(_current_settings())


def _reconfigure():
  """Stop the running simulation and rebuild from current DB settings+twins."""
  if _state['controller'] is not None:
    _state['controller'].stop()
  thread = _state['thread']
  if thread is not None:
    thread.join(timeout=10)
  _build_and_start(_current_settings())


def _advance_one_step(timeout=180):
  with _cond:
    if _state['finished']:
      return False
    before = _state['steps_done']
  _state['controller'].step()
  with _cond:
    while _state['steps_done'] <= before and not _state['finished']:
      _cond.wait(timeout=timeout)
    return not _state['finished'] or _state['steps_done'] > before


def _next_events():
  events = []
  steps = 0
  while steps < _MAX_STEPS_PER_BATCH:
    if not _advance_one_step():
      break
    steps += 1
    if steps >= _STEPS_PER_BATCH:
      with _cond:
        events = sim_lib.collect_new_events(
            _state['sim'], _state['seen'], _author_models()
        )
      if events:
        break
  if not events:
    with _cond:
      events = sim_lib.collect_new_events(
          _state['sim'], _state['seen'], _author_models()
      )
  with _cond:
    finished = _state['finished']
  return events, finished


# --- persistence (durable JSONL post log) ----------------------------------


def _append_events(events):
  """Append events to the post log (without the per-viewer 'mine' flag)."""
  if not events:
    return
  auth.data_dir()
  with open(auth.POSTS_LOG_PATH, 'a') as f:
    for event in events:
      clean = {k: v for k, v in event.items() if k != 'mine'}
      f.write(json.dumps(clean) + '\n')


def _read_log():
  """Return all persisted events (the cumulative feed history)."""
  path = auth.POSTS_LOG_PATH
  if not os.path.exists(path):
    return []
  events = []
  with open(path) as f:
    for line in f:
      line = line.strip()
      if line:
        try:
          events.append(json.loads(line))
        except json.JSONDecodeError:
          pass
  return events


# --- auth pages ------------------------------------------------------------


@app.route('/signup', methods=['GET', 'POST'])
def signup():
  if flask.request.method == 'POST':
    if _INVITE_REQUIRED and (
        flask.request.form.get('invite', '').strip() != _SIGNUP_INVITE):
      return flask.render_template_string(
          _AUTH_PAGE, mode='signup', error='Invalid invite code.',
          invite_required=_INVITE_REQUIRED,
      )
    username = flask.request.form.get('username', '')
    password = flask.request.form.get('password', '')
    try:
      user_id = auth.create_user(username, password)
    except ValueError as exc:
      return flask.render_template_string(
          _AUTH_PAGE, mode='signup', error=str(exc),
          invite_required=_INVITE_REQUIRED,
      )
    flask.session['user_id'] = user_id
    flask.session['username'] = username.strip()
    return flask.redirect(flask.url_for('index'))
  return flask.render_template_string(
      _AUTH_PAGE, mode='signup', error=None, invite_required=_INVITE_REQUIRED
  )


@app.route('/login', methods=['GET', 'POST'])
def login():
  if flask.request.method == 'POST':
    username = flask.request.form.get('username', '')
    password = flask.request.form.get('password', '')
    user = auth.verify_login(username, password)
    if not user:
      return flask.render_template_string(
          _AUTH_PAGE, mode='login', error='Invalid username or password.',
          invite_required=False,
      )
    flask.session['user_id'] = user['id']
    flask.session['username'] = user['username']
    return flask.redirect(flask.url_for('index'))
  return flask.render_template_string(
      _AUTH_PAGE, mode='login', error=None, invite_required=False
  )


@app.route('/logout', methods=['POST'])
def logout():
  flask.session.clear()
  return flask.redirect(flask.url_for('login'))


# --- feed endpoints (all gated) --------------------------------------------


# The feed is delivered from the persisted log via a per-client cursor (the
# number of log events the client has already rendered). This keeps multiple
# browsers in sync: every client sees every post, regardless of who triggered
# it, because the log is the single shared source of truth.


def _feed_response(after, finished):
  """Return the log slice after the client's cursor + the new cursor."""
  log = _read_log()
  return flask.jsonify({
      'events': log[after:],
      'cursor': len(log),
      'finished': finished,
      'forum_name': (_state['settings'] or {}).get('forum_name', ''),
      'question': (_state['settings'] or {}).get('question', ''),
  })


@app.route('/more')
@auth.login_required
def more():
  after = flask.request.args.get('after', 0, type=int)
  allowed, message = _more_allowed(flask.session.get('user_id'))
  if not allowed:
    return flask.jsonify({'error': message, 'limited': True})
  with _request_lock:
    try:
      _ensure_started()
      new_events, finished = _next_events()
      _append_events(new_events)
      return _feed_response(after, finished)
    except Exception as exc:  # pylint: disable=broad-except
      return flask.jsonify({'error': str(exc)}), 500


@app.route('/all')
@auth.login_required
def all_posts():
  """Return the full persisted feed history (survives restarts/rebuilds)."""
  with _request_lock:
    try:
      _ensure_started()
      with _cond:
        finished = _state['finished']
      return _feed_response(0, finished)
    except Exception as exc:  # pylint: disable=broad-except
      return flask.jsonify({'error': str(exc)}), 500


@app.route('/feed')
@auth.login_required
def feed():
  """Lightweight poll: return log events past the client's cursor (no stepping)."""
  after = flask.request.args.get('after', 0, type=int)
  with _cond:
    finished = _state['finished']
  return _feed_response(after, finished)


@app.route('/post', methods=['POST'])
@auth.login_required
def post():
  data = flask.request.get_json(silent=True) or {}
  content = (data.get('content') or '').strip()
  title = (data.get('title') or '').strip()
  after = flask.request.args.get('after', 0, type=int)
  if not content:
    return flask.jsonify({'error': 'Post content is required.'}), 400
  username = flask.session.get('username') or 'You'
  with _request_lock:
    try:
      _ensure_started()
      result = sim_lib.post_as_human(
          _state['sim'], content, title=title, author=username
      )
      if result is None:
        return flask.jsonify({'error': 'Forum is not ready yet.'}), 503
      with _cond:
        post_id = result['post_id']
        _state['seen']['posts'].add(post_id)
        _state['seen']['replies'][post_id] = 0
      _append_events([result['event']])
      with _cond:
        finished = _state['finished']
      return _feed_response(after, finished)
    except Exception as exc:  # pylint: disable=broad-except
      return flask.jsonify({'error': str(exc)}), 500


# --- settings: per-account twin + global forum -----------------------------


@app.route('/settings')
@auth.login_required
def get_settings():
  user = auth.current_user() or {}
  forum = auth.get_forum_settings()
  return flask.jsonify({
      'username': user.get('username', ''),
      'twin': {
          'enabled': bool(user.get('twin_enabled', 1)),
          'prompt': user.get('twin_prompt', ''),
          'model': user.get('twin_model', '') or 'gemini-2.5-flash',
      },
      'forum': forum,
      'known_models': sim_lib.KNOWN_MODELS,
  })


@app.route('/twin', methods=['POST'])
@auth.login_required
def save_twin():
  """Save the logged-in user's twin. Joins the forum on the next rebuild."""
  data = flask.request.get_json(silent=True) or {}
  user_id = flask.session.get('user_id')
  auth.update_twin(
      user_id,
      enabled=bool(data.get('enabled')),
      prompt=(data.get('prompt') or '').strip(),
      model=(data.get('model') or '').strip(),
  )
  return flask.jsonify({'ok': True})


def _validate_forum_settings(data):
  seen = set()
  actors = []
  for a in data.get('actors') or []:
    name = (a.get('name') or '').strip()
    if not name:
      continue
    if ' (twin)' in name:
      raise ValueError(f'Actor name "{name}" may not contain "(twin)".')
    if name in seen:
      raise ValueError(f'Duplicate actor name: {name}')
    seen.add(name)
    model = (a.get('model') or '').strip()
    if not model:
      raise ValueError(f'Actor "{name}" needs a model.')
    actors.append({
        'name': name,
        'model': model,
        'personality': (a.get('personality') or '').strip(),
    })
  gm_model = (data.get('gm_model') or '').strip()
  if not gm_model:
    raise ValueError('A game master model is required.')
  return {
      'forum_name': (data.get('forum_name') or '').strip() or 'Forum',
      'premise': (data.get('premise') or '').strip() or 'Members chat.',
      'question': (
          (data.get('question') or '').strip() or sim_lib.FOCUS_QUESTION
      ),
      'gm_model': gm_model,
      'actors': actors,
  }


@app.route('/configure', methods=['POST'])
@auth.login_required
def configure():
  """Save shared forum settings and rebuild the forum (brings in all twins)."""
  data = flask.request.get_json(silent=True) or {}
  try:
    forum = _validate_forum_settings(data)
  except ValueError as exc:
    return flask.jsonify({'error': str(exc)}), 400
  with _request_lock:
    try:
      auth.save_forum_settings(forum)
      if not _current_settings()['actors']:
        return flask.jsonify(
            {'error': 'Add at least one actor or enable a twin.'}
        ), 400
      _reconfigure()
    except Exception as exc:  # pylint: disable=broad-except
      return flask.jsonify({'error': str(exc)}), 500
  return flask.jsonify({'ok': True, 'forum_name': forum['forum_name']})


@app.route('/clear', methods=['POST'])
@auth.login_required
def clear_forum():
  """Delete the persisted post history and rebuild a fresh forum.

  Accounts and forum settings are kept; only the feed/posts are wiped.
  """
  with _request_lock:
    try:
      if os.path.exists(auth.POSTS_LOG_PATH):
        os.remove(auth.POSTS_LOG_PATH)
      _reconfigure()
    except Exception as exc:  # pylint: disable=broad-except
      return flask.jsonify({'error': str(exc)}), 500
  return flask.jsonify({'ok': True})


@app.route('/')
@auth.login_required
def index():
  return flask.render_template_string(
      _PAGE, username=flask.session.get('username', '')
  )


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

_AUTH_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ 'Sign up' if mode == 'signup' else 'Log in' }}</title>
<style>
  body { margin: 0; background: #f5f8fa; font-family: -apple-system, "Segoe UI",
         Roboto, sans-serif; display: flex; justify-content: center; }
  .card { background: #fff; border: 1px solid #e1e8ed; border-radius: 14px;
          padding: 28px; margin-top: 12vh; width: 320px; box-shadow: 0 2px 10px
          rgba(0,0,0,0.05); }
  h1 { font-size: 22px; margin: 0 0 4px; }
  p.sub { color: #536471; margin: 0 0 18px; font-size: 14px; }
  label { display: block; font-size: 13px; font-weight: 600; color: #536471;
          margin: 12px 0 4px; }
  input { width: 100%; box-sizing: border-box; padding: 9px 11px; font-size: 15px;
          border: 1px solid #cfd9de; border-radius: 9px; }
  button { width: 100%; margin-top: 18px; padding: 11px; font-size: 15px;
           font-weight: 700; color: #fff; background: #1d9bf0; border: none;
           border-radius: 999px; cursor: pointer; }
  .err { color: #e0245e; font-size: 13px; margin-top: 12px; }
  .alt { text-align: center; margin-top: 16px; font-size: 14px; }
  a { color: #1d9bf0; text-decoration: none; }
</style></head><body>
<form class="card" method="post"
      action="{{ '/signup' if mode == 'signup' else '/login' }}">
  <h1>{{ 'Create account' if mode == 'signup' else 'Welcome back' }}</h1>
  <p class="sub">The Bay Area Futurists Forum</p>
  <label>Username</label>
  <input name="username" autocomplete="username" autofocus required>
  <label>Password</label>
  <input name="password" type="password"
         autocomplete="{{ 'new-password' if mode == 'signup' else 'current-password' }}"
         required>
  {% if mode == 'signup' and invite_required %}
  <label>Invite code</label>
  <input name="invite" autocomplete="off" required>
  {% endif %}
  {% if error %}<div class="err">{{ error }}</div>{% endif %}
  <button type="submit">{{ 'Sign up' if mode == 'signup' else 'Log in' }}</button>
  <div class="alt">
    {% if mode == 'signup' %}
      Already have an account? <a href="/login">Log in</a>
    {% else %}
      New here? <a href="/signup">Sign up</a>
    {% endif %}
  </div>
</form>
</body></html>
"""

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forum</title>
<style>
  body { margin: 0; background: #f5f8fa;
         font-family: -apple-system, "Segoe UI", Roboto, sans-serif; }
  .feed { max-width: 620px; margin: 0 auto; padding: 16px 12px 60px; }
  .feed-title { font-size: 22px; font-weight: 800; color: #0f1419;
                position: sticky; top: 0; background: #f5f8fa;
                padding: 14px 4px 14px 44px; border-bottom: 1px solid #e1e8ed; }
  .feed-question { font-size: 16px; font-weight: 700; color: #0f1419;
                   background: #eef6ff; border: 1px solid #cfe4fb;
                   border-radius: 12px; padding: 12px 14px; margin: 10px 0 4px; }
  .feed-question:empty { display: none; }
  .feed-question .q-label { display: block; font-size: 11px; font-weight: 700;
                   letter-spacing: .04em; text-transform: uppercase;
                   color: #1d6fd0; margin-bottom: 3px; }
  .post { display: flex; gap: 12px; padding: 14px 8px; background: #fff;
          border: 1px solid #e1e8ed; border-radius: 12px; margin-top: 10px; }
  .reply { margin-left: 36px; background: #fbfcfe; }
  .avatar { flex: 0 0 44px; height: 44px; border-radius: 50%; color: #fff;
            display: flex; align-items: center; justify-content: center;
            font-weight: 700; font-size: 15px; }
  .body { flex: 1; min-width: 0; }
  .reply-to { font-size: 12px; color: #8899a6; margin-bottom: 3px; }
  .ptitle { font-weight: 700; font-size: 15px; color: #0f1419;
            margin-bottom: 2px; }
  .head { font-size: 14px; margin-bottom: 2px; }
  .author { font-weight: 700; color: #0f1419; }
  .meta { color: #536471; font-weight: 400; }
  .model { display: inline-block; font-size: 11px; font-weight: 600;
           color: #1d9bf0; background: #e8f5fe; border: 1px solid #b6e0fb;
           border-radius: 999px; padding: 1px 8px; margin-left: 4px;
           vertical-align: middle; }
  .text { font-size: 15px; color: #0f1419; white-space: pre-wrap;
          word-wrap: break-word; line-height: 1.4; }
  #status { text-align: center; color: #536471; padding: 14px; font-size: 14px; }
  .more-btn { display: block; width: 100%; padding: 14px; margin-top: 12px;
              font-size: 15px; font-weight: 700; color: #fff; background: #1d9bf0;
              border: none; border-radius: 999px; cursor: pointer; }
  .more-btn:hover:not(:disabled) { background: #1a8cd8; }
  .more-btn:disabled { background: #8ecdf5; cursor: default; }
  .post.mine { background: #e8f5fe; border-color: #b6e0fb; }
  .composer { position: sticky; bottom: 0; background: #f5f8fa;
              border-top: 1px solid #e1e8ed; padding: 12px 4px 16px;
              margin-top: 10px; }
  .composer textarea { width: 100%; box-sizing: border-box; resize: vertical;
              min-height: 56px; padding: 10px; font: inherit; font-size: 15px;
              border: 1px solid #cfd9de; border-radius: 12px; }
  .composer-row { display: flex; justify-content: flex-end; margin-top: 8px; }
  .post-btn { padding: 8px 20px; font-size: 15px; font-weight: 700; color: #fff;
              background: #1d9bf0; border: none; border-radius: 999px;
              cursor: pointer; }
  .post-btn:hover:not(:disabled) { background: #1a8cd8; }
  .post-btn:disabled { background: #8ecdf5; cursor: default; }
  .spinner { display: inline-block; width: 18px; height: 18px;
             border: 3px solid #cfd9de; border-top-color: #1d9bf0;
             border-radius: 50%; animation: spin 0.8s linear infinite;
             vertical-align: middle; margin-right: 8px; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .menu-btn { position: fixed; top: 12px; left: 12px; z-index: 50;
              width: 40px; height: 40px; border-radius: 50%;
              border: 1px solid #e1e8ed; background: #fff; font-size: 18px;
              line-height: 1; cursor: pointer;
              box-shadow: 0 1px 4px rgba(0,0,0,0.08); }
  .drawer-backdrop { position: fixed; inset: 0; background: rgba(0,0,0,0.35);
              opacity: 0; pointer-events: none; transition: opacity .2s;
              z-index: 60; }
  .drawer-backdrop.open { opacity: 1; pointer-events: auto; }
  .drawer { position: fixed; top: 0; left: 0; height: 100%; width: 360px;
            max-width: 86vw; background: #fff; box-sizing: border-box;
            box-shadow: 2px 0 14px rgba(0,0,0,0.18); overflow-y: auto;
            transform: translateX(-100%); transition: transform .2s; z-index: 70; }
  .drawer.open { transform: translateX(0); }
  .drawer-head { display: flex; justify-content: space-between; align-items: center;
            position: sticky; top: 0; background: #fff; padding: 14px 16px;
            border-bottom: 1px solid #e1e8ed; font-weight: 800; font-size: 16px; }
  .drawer-close { background: none; border: none; font-size: 24px; line-height: 1;
            color: #536471; cursor: pointer; }
  .drawer-body { padding: 8px 16px 24px; }
  .drawer label { display: block; font-size: 13px; font-weight: 600;
                  color: #536471; margin: 10px 0 3px; }
  .drawer input, .drawer textarea { width: 100%; box-sizing: border-box;
              padding: 7px 9px; font: inherit; font-size: 14px;
              border: 1px solid #cfd9de; border-radius: 8px; }
  .drawer textarea { resize: vertical; min-height: 110px; line-height: 1.35; }
  .actor-row { border: 1px solid #e1e8ed; border-radius: 10px; padding: 8px 10px;
               margin-top: 8px; }
  .actor-row .row2 { display: flex; gap: 8px; }
  .actor-row .a-name { flex: 2; } .actor-row .a-model { flex: 1; }
  .a-remove { margin-top: 6px; font-size: 12px; color: #e0245e;
              background: none; border: none; cursor: pointer; padding: 0; }
  .btn-row { display: flex; gap: 8px; margin: 12px 0 4px; flex-wrap: wrap; }
  .ghost-btn { padding: 7px 14px; font-size: 14px; font-weight: 600;
               color: #1d9bf0; background: #fff; border: 1px solid #1d9bf0;
               border-radius: 999px; cursor: pointer; }
  .apply-btn { padding: 8px 18px; font-size: 14px; font-weight: 700; color: #fff;
               background: #0f1419; border: none; border-radius: 999px;
               cursor: pointer; }
  .apply-btn:disabled { background: #8a939b; cursor: default; }
  .danger-btn { padding: 8px 18px; font-size: 14px; font-weight: 700;
                color: #e0245e; background: #fff; border: 1px solid #e0245e;
                border-radius: 999px; cursor: pointer; }
  .danger-btn:hover:not(:disabled) { background: #fdecf1; }
  .danger-btn:disabled { color: #f0a8bf; border-color: #f0a8bf; cursor: default; }
  .settings-hint { font-size: 12px; color: #8899a6; margin-top: 6px; }
  .section-title { font-weight: 800; color: #0f1419; font-size: 15px;
                   margin: 18px 0 2px; padding-top: 12px;
                   border-top: 1px solid #eef2f4; }
  .check-label { display: flex; align-items: center; gap: 8px;
                 font-weight: 600; color: #0f1419; margin: 10px 0 3px; }
  .check-label input { width: auto; }
  .copy-link { font-size: 12px; font-weight: 600; color: #1d9bf0;
               text-decoration: none; cursor: pointer; white-space: nowrap; }
  .copy-link:hover { text-decoration: underline; }
  .logout { margin-top: 22px; padding-top: 14px; border-top: 1px solid #eef2f4; }
  .logout button { background: none; border: none; color: #e0245e;
                   font-weight: 600; cursor: pointer; padding: 0; font-size: 14px; }
</style>
</head>
<body>
<datalist id="model-options"></datalist>
<button id="menu-btn" class="menu-btn" aria-label="Configure" title="Configure">&#9776;</button>
<div id="drawer-backdrop" class="drawer-backdrop"></div>
<aside id="drawer" class="drawer">
  <div class="drawer-head">
    <span>Configure</span>
    <button id="drawer-close" class="drawer-close" aria-label="Close">&times;</button>
  </div>
  <div class="drawer-body">
    <div class="section-title">My digital twin</div>
    <div class="settings-hint">Posting as <b id="who"></b>. Your twin is an actor
      named <b id="twin-name"></b>.</div>
    <label class="check-label">
      <input id="set-twin-enabled" type="checkbox">
      Include my digital twin in the forum
    </label>
    <label>Digital twin prompt</label>
    <div class="settings-hint">
      (1) Go to your daily AI chatbot tool.<br>
      (2) Prompt it to: &quot;Create a prompt about myself that can be used to
      train my digital twin&quot;
      <a href="#" id="copy-twin-prompt" class="copy-link"
         data-copy="Create a prompt about myself that can be used to train my digital twin">copy</a>.<br>
      (3) Paste the result here.
    </div>
    <textarea id="set-twin-prompt"
      placeholder="Paste your digital twin prompt here…"></textarea>
    <label>Digital twin model</label>
    <input id="set-twin-model" type="text" list="model-options">
    <div class="btn-row">
      <button id="save-twin-btn" type="button" class="apply-btn">Save my twin</button>
    </div>
    <div class="settings-hint">Your twin joins the forum the next time it is
      rebuilt (Apply &amp; rebuild, below).</div>

    <div class="section-title">Forum settings (shared)</div>
    <label>Forum name</label>
    <input id="set-forum" type="text">
    <label>Focus question (the one question the whole forum answers)</label>
    <input id="set-question" type="text">
    <div class="settings-hint">Every actor stays strictly on this question and
      pushes toward an answer, so the forum is one focused thread.</div>
    <label>Premise / background (optional)</label>
    <textarea id="set-premise"></textarea>
    <label>Game master model</label>
    <input id="set-gm" type="text" list="model-options">
    <label>AI actors</label>
    <div id="actors"></div>
    <div class="btn-row">
      <button id="add-actor" type="button" class="ghost-btn">+ Add actor</button>
      <button id="apply-btn" type="button" class="apply-btn">Apply &amp; rebuild forum</button>
    </div>
    <div class="settings-hint">Rebuilding brings in all members' twins and starts
      a fresh forum. The post log (history) is kept.</div>

    <div class="section-title">Danger zone</div>
    <div class="btn-row">
      <button id="clear-btn" type="button" class="danger-btn">Clear forum &amp; start over</button>
    </div>
    <div class="settings-hint">Deletes all posts (the whole history log) and
      restarts the forum from scratch. Accounts are kept.</div>

    <div class="logout">
      <form method="post" action="/logout">
        <button type="submit">Log out ({{ username }})</button>
      </form>
    </div>
  </div>
</aside>
<div class="feed">
  <div class="feed-title" id="feed-title">Forum</div>
  <div class="feed-question" id="feed-question"></div>
  <div id="posts"></div>
  <div id="status"></div>
  <button id="more-btn" class="more-btn">Load more posts</button>
  <div class="composer">
    <textarea id="compose" placeholder="Join the conversation…"></textarea>
    <div class="composer-row">
      <button id="post-btn" class="post-btn">Post</button>
    </div>
  </div>
</div>
<script>
let humanName = {{ username | tojson }};
const postsEl = document.getElementById('posts');
const statusEl = document.getElementById('status');
const moreBtn = document.getElementById('more-btn');
const composeEl = document.getElementById('compose');
const postBtn = document.getElementById('post-btn');
const feedTitleEl = document.getElementById('feed-title');
const feedQuestionEl = document.getElementById('feed-question');
const modelOptionsEl = document.getElementById('model-options');
const menuBtn = document.getElementById('menu-btn');
const drawerEl = document.getElementById('drawer');
const drawerBackdropEl = document.getElementById('drawer-backdrop');
const drawerCloseEl = document.getElementById('drawer-close');
const setForumEl = document.getElementById('set-forum');
const setQuestionEl = document.getElementById('set-question');
const setPremiseEl = document.getElementById('set-premise');
const setGmEl = document.getElementById('set-gm');
const actorsEl = document.getElementById('actors');
const addActorBtn = document.getElementById('add-actor');
const applyBtn = document.getElementById('apply-btn');
const clearBtn = document.getElementById('clear-btn');
const whoEl = document.getElementById('who');
const twinNameEl = document.getElementById('twin-name');
const twinEnabledEl = document.getElementById('set-twin-enabled');
const twinPromptEl = document.getElementById('set-twin-prompt');
const twinModelEl = document.getElementById('set-twin-model');
const saveTwinBtn = document.getElementById('save-twin-btn');
let finished = false, busy = false, cursor = 0;

function escapeHtml(s) {
  const d = document.createElement('div');
  d.textContent = s == null ? '' : s;
  return d.innerHTML;
}
function initials(name) {
  const parts = (name || '').split(/\\s+/).filter(Boolean);
  if (!parts.length) return '?';
  return (parts[0][0] + (parts.length > 1 ? parts[parts.length - 1][0] : ''))
      .toUpperCase();
}
function color(name) {
  let h = 0;
  for (let i = 0; i < (name || '').length; i++) h = (h * 31 + name.charCodeAt(i)) | 0;
  return 'hsl(' + (Math.abs(h) % 360) + ', 55%, 45%)';
}
function baseName(name) {
  // A user's twin ("Anoop (twin)") shares the user's avatar identity.
  return (name || '').replace(/ \\(twin\\)$/, '');
}
function localTime(raw, fallback) {
  if (raw) {
    const d = new Date(raw);
    if (!isNaN(d.getTime())) {
      return d.toLocaleString(undefined, {
        month: 'short', day: 'numeric', year: 'numeric',
        hour: 'numeric', minute: '2-digit',
      });
    }
  }
  return fallback || '';
}
function renderEvent(e) {
  const div = document.createElement('div');
  div.className = 'post' + (e.kind === 'reply' ? ' reply' : '')
      + (e.mine || e.author === humanName ? ' mine' : '');
  const meta = [localTime(e.raw_timestamp, e.timestamp), '\\u25B2 ' + (e.votes || 0)]
      .filter(Boolean).join(' \\u00B7 ');
  const parentLabel = e.parent_title || e.parent_author;
  const replyTo = e.kind === 'reply' && parentLabel
      ? '<div class="reply-to">\\u21B3 replying to: ' + escapeHtml(parentLabel)
        + '</div>' : '';
  const title = e.title
      ? '<div class="ptitle">' + escapeHtml(e.title) + '</div>' : '';
  const modelBadge = e.model
      ? ' <span class="model">' + escapeHtml(e.model) + '</span>' : '';
  div.innerHTML =
      '<div class="avatar" style="background:' + color(baseName(e.author)) + '">'
      + escapeHtml(initials(baseName(e.author))) + '</div>'
      + '<div class="body">' + replyTo + title
      + '<div class="head"><span class="author">' + escapeHtml(e.author)
      + '</span>' + modelBadge + ' <span class="meta">\\u00B7 '
      + escapeHtml(meta) + '</span></div>'
      + '<div class="text">' + escapeHtml(e.content) + '</div></div>';
  return div;
}

function renderList(events) {
  (events || []).forEach(e => postsEl.appendChild(renderEvent(e)));
}
function applyFinished(isFinished) {
  finished = !!isFinished;
  if (finished) {
    statusEl.textContent = 'The simulation has ended.';
    moreBtn.style.display = 'none';
  }
}

async function loadMore() {
  if (busy || finished) return;
  busy = true;
  moreBtn.disabled = true;
  statusEl.innerHTML = '<span class="spinner"></span>running the simulation\\u2026';
  try {
    const resp = await fetch('/more?after=' + cursor);
    const data = await resp.json();
    if (data.limited) {  // daily cap reached -> not a fatal error
      statusEl.textContent = data.error;
      moreBtn.disabled = false;
      return;
    }
    if (data.error) {
      statusEl.textContent = 'Error: ' + data.error;
      finished = true; moreBtn.style.display = 'none';
      return;
    }
    renderList(data.events);
    cursor = data.cursor;
    applyFinished(data.finished);
    if (!finished) { statusEl.textContent = ''; moreBtn.disabled = false; }
  } catch (err) {
    statusEl.textContent = 'Network error: ' + err;
    moreBtn.disabled = false;
  } finally {
    busy = false;
  }
}

async function submitPost() {
  const content = composeEl.value.trim();
  if (!content || busy) return;
  busy = true;
  postBtn.disabled = true;
  try {
    const resp = await fetch('/post?after=' + cursor, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({content: content}),
    });
    const data = await resp.json();
    if (data.error) { alert('Could not post: ' + data.error); return; }
    renderList(data.events);
    cursor = data.cursor;
    composeEl.value = '';
    if (postsEl.lastChild) {
      postsEl.lastChild.scrollIntoView({behavior: 'smooth', block: 'end'});
    }
  } catch (err) {
    alert('Network error: ' + err);
  } finally {
    busy = false;
    postBtn.disabled = false;
  }
}

async function loadAll() {
  if (busy) return;
  busy = true;
  moreBtn.disabled = true;
  statusEl.innerHTML = '<span class="spinner"></span>loading the forum\\u2026';
  try {
    const resp = await fetch('/all');
    const data = await resp.json();
    if (data.error) {
      statusEl.textContent = 'Error: ' + data.error;
      finished = true; moreBtn.style.display = 'none';
      return;
    }
    postsEl.innerHTML = '';
    renderList(data.events);
    cursor = data.cursor;
    setTitle(data.forum_name);
    setQuestion(data.question);
    applyFinished(data.finished);
    if (!finished) { statusEl.textContent = ''; moreBtn.disabled = false; }
  } catch (err) {
    statusEl.textContent = 'Network error: ' + err;
    moreBtn.disabled = false;
  } finally {
    busy = false;
    if (!finished && postsEl.children.length === 0) loadMore();
  }
}

async function pollFeed() {
  // Background sync: pick up other users' posts without a manual refresh.
  if (busy) return;
  try {
    const resp = await fetch('/feed?after=' + cursor);
    const data = await resp.json();
    if (data.error) return;
    if (data.cursor < cursor) {  // the forum was cleared/reset -> resync
      cursor = 0;
      loadAll();
      return;
    }
    if (data.events && data.events.length) {
      renderList(data.events);
      cursor = data.cursor;
    }
    if (data.finished && !finished) applyFinished(true);
  } catch (err) { /* ignore transient poll errors */ }
}

function addActorRow(actor) {
  actor = actor || {name: '', model: '', personality: ''};
  const row = document.createElement('div');
  row.className = 'actor-row';
  row.innerHTML =
      '<div class="row2">'
      + '<input class="a-name" placeholder="Name">'
      + '<input class="a-model" list="model-options" placeholder="Model">'
      + '</div>'
      + '<textarea class="a-persona" placeholder="Personality / bio'
      + ' (one trait per line)"></textarea>'
      + '<button type="button" class="a-remove">remove</button>';
  row.querySelector('.a-name').value = actor.name || '';
  row.querySelector('.a-model').value = actor.model || '';
  row.querySelector('.a-persona').value = actor.personality || '';
  row.querySelector('.a-remove').addEventListener('click', () => row.remove());
  actorsEl.appendChild(row);
}

function gatherForumSettings() {
  const actors = [];
  actorsEl.querySelectorAll('.actor-row').forEach(r => {
    actors.push({
      name: r.querySelector('.a-name').value.trim(),
      model: r.querySelector('.a-model').value.trim(),
      personality: r.querySelector('.a-persona').value,
    });
  });
  return {
    forum_name: setForumEl.value.trim(),
    question: setQuestionEl.value.trim(),
    premise: setPremiseEl.value.trim(),
    gm_model: setGmEl.value.trim(),
    actors: actors,
  };
}

function setTitle(name) {
  if (name) { feedTitleEl.textContent = name; document.title = name; }
}
function setQuestion(q) {
  if (q) {
    feedQuestionEl.innerHTML = '<span class="q-label">Focus question</span>'
        + escapeHtml(q);
  } else {
    feedQuestionEl.textContent = '';
  }
}
function applyHumanName(name) {
  humanName = name || 'You';
  composeEl.placeholder = 'Join the conversation as ' + humanName + '\\u2026';
  whoEl.textContent = humanName;
  twinNameEl.textContent = humanName + ' (twin)';
}

async function loadSettings() {
  try {
    const resp = await fetch('/settings');
    const data = await resp.json();
    modelOptionsEl.innerHTML = (data.known_models || [])
        .map(m => '<option value="' + escapeHtml(m) + '">').join('');
    applyHumanName(data.username);
    const twin = data.twin || {};
    twinEnabledEl.checked = !!twin.enabled;
    twinPromptEl.value = twin.prompt || '';
    twinModelEl.value = twin.model || '';
    const f = data.forum || {};
    setForumEl.value = f.forum_name || '';
    setQuestionEl.value = f.question || '';
    setPremiseEl.value = f.premise || '';
    setGmEl.value = f.gm_model || '';
    actorsEl.innerHTML = '';
    (f.actors || []).forEach(addActorRow);
    setTitle(f.forum_name);
    setQuestion(f.question);
  } catch (err) { /* keep defaults */ }
}

async function saveTwin() {
  saveTwinBtn.disabled = true;
  const prev = saveTwinBtn.textContent;
  saveTwinBtn.textContent = 'Saving\\u2026';
  try {
    const resp = await fetch('/twin', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        enabled: twinEnabledEl.checked,
        prompt: twinPromptEl.value,
        model: twinModelEl.value.trim(),
      }),
    });
    const data = await resp.json();
    if (data.error) { alert(data.error); return; }
    saveTwinBtn.textContent = 'Saved \\u2713';
    setTimeout(() => { saveTwinBtn.textContent = prev; }, 1400);
  } catch (err) {
    alert('Network error: ' + err);
  } finally {
    saveTwinBtn.disabled = false;
  }
}

async function applySettings() {
  const settings = gatherForumSettings();
  applyBtn.disabled = true;
  const prev = applyBtn.textContent;
  applyBtn.textContent = 'Rebuilding\\u2026';
  statusEl.innerHTML = '<span class="spinner"></span>rebuilding the forum\\u2026';
  try {
    const resp = await fetch('/configure', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(settings),
    });
    const data = await resp.json();
    if (data.error) { alert('Could not apply: ' + data.error); return; }
    setTitle(data.forum_name);
    finished = false;
    moreBtn.style.display = '';
    closeDrawer();
    loadAll();
  } catch (err) {
    alert('Network error: ' + err);
  } finally {
    applyBtn.disabled = false;
    applyBtn.textContent = prev;
  }
}

async function clearForum() {
  if (!confirm('Delete ALL posts and restart the forum from scratch? '
      + 'Accounts are kept. This cannot be undone.')) return;
  clearBtn.disabled = true;
  const prev = clearBtn.textContent;
  clearBtn.textContent = 'Clearing\\u2026';
  statusEl.innerHTML = '<span class="spinner"></span>clearing & rebuilding\\u2026';
  try {
    const resp = await fetch('/clear', {method: 'POST'});
    const data = await resp.json();
    if (data.error) { alert('Could not clear: ' + data.error); return; }
    finished = false;
    moreBtn.style.display = '';
    postsEl.innerHTML = '';
    closeDrawer();
    loadAll();  // empty now -> auto-generates a fresh first batch
  } catch (err) {
    alert('Network error: ' + err);
  } finally {
    clearBtn.disabled = false;
    clearBtn.textContent = prev;
  }
}

function openDrawer() {
  drawerEl.classList.add('open');
  drawerBackdropEl.classList.add('open');
}
function closeDrawer() {
  drawerEl.classList.remove('open');
  drawerBackdropEl.classList.remove('open');
}

const copyLink = document.getElementById('copy-twin-prompt');
copyLink.addEventListener('click', async (e) => {
  e.preventDefault();
  const text = copyLink.dataset.copy;
  try {
    await navigator.clipboard.writeText(text);
  } catch (err) {
    const ta = document.createElement('textarea');
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (e2) { /* ignore */ }
    ta.remove();
  }
  const prev = copyLink.textContent;
  copyLink.textContent = 'copied!';
  setTimeout(() => { copyLink.textContent = prev; }, 1200);
});

menuBtn.addEventListener('click', openDrawer);
drawerCloseEl.addEventListener('click', closeDrawer);
drawerBackdropEl.addEventListener('click', closeDrawer);
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawer(); });
addActorBtn.addEventListener('click', () => addActorRow());
applyBtn.addEventListener('click', applySettings);
clearBtn.addEventListener('click', clearForum);
saveTwinBtn.addEventListener('click', saveTwin);
moreBtn.addEventListener('click', loadMore);
postBtn.addEventListener('click', submitPost);
loadSettings();
loadAll();
setInterval(pollFeed, 4000);  // keep multiple browsers in sync
</script>
</body>
</html>
"""


if __name__ == '__main__':
  host = os.environ.get('HOST', '0.0.0.0')
  port = int(os.environ.get('PORT', '5000'))
  app.run(host=host, port=port, threaded=True)
