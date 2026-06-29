"""Interactive social-network web app backed by a Concordia simulation.

Run it (with GEMINI_API_KEY in the environment / loaded from .env):

    ./venv/bin/python examples/social_network_app/app.py

Then open http://127.0.0.1:5000 . The simulation runs in a background thread,
paused, and is advanced ~5 steps each time the reader scrolls to the bottom of
the page -- appending the new posts and replies to the feed. It is one
persistent forum, so the conversation keeps building (agents remember earlier
posts).
"""

import os
import pathlib
import sys
import threading

# Ensure this script's directory is importable. Some environments enable
# PYTHONSAFEPATH (sys.flags.safe_path), which stops Python from auto-adding the
# script directory to sys.path, so the sibling import below would fail when the
# app is launched by path (e.g. `python examples/social_network_app/app.py`).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import social_network_sim as sim_lib  # noqa: E402  (after sys.path fix)

from concordia.environment import step_controller as step_controller_lib
import flask


def _load_dotenv():
  """Load KEY=VALUE pairs from the repo-root .env if not already in the env.

  The VSCode notebook kernel does this automatically; a plain terminal does
  not, so we replicate it here for convenience.
  """
  env_path = pathlib.Path(__file__).resolve().parents[2] / '.env'
  if not env_path.exists():
    return
  for line in env_path.read_text().splitlines():
    line = line.strip()
    if line and not line.startswith('#') and '=' in line:
      key, value = line.split('=', 1)
      os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


# How many simulation steps to advance per scroll-to-bottom. Each step is one
# agent action and makes live LLM calls. If a batch lands entirely on
# initialization/bookkeeping and yields no posts, we keep stepping up to
# _MAX_STEPS_PER_BATCH so the reader always sees something new.
_STEPS_PER_BATCH = 5
_MAX_STEPS_PER_BATCH = 30
# Effectively unbounded; the StepController gates actual progress.
_TOTAL_MAX_STEPS = 100_000

app = flask.Flask(__name__)

# All shared state guarded by _cond (for step accounting) / _request_lock (to
# serialize /more, /all and /configure so we never step or rebuild concurrently).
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
    'gen': 0,  # generation counter: guards against a torn-down sim's callbacks
}
_cond = threading.Condition()
_request_lock = threading.Lock()


def _author_models():
  """Map of actor name -> model name for the current settings (for badges)."""
  settings = _state['settings'] or {}
  return {a['name']: a['model'] for a in sim_lib.effective_actors(settings)}


def _build_and_start(settings):
  """(Re)build the simulation from settings and start its background thread."""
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
  """Launch the (paused) background sim with default settings once."""
  if _state['started']:
    return
  _build_and_start(sim_lib.default_settings())


def _reconfigure(settings):
  """Stop the running simulation and rebuild it from new settings."""
  if _state['controller'] is not None:
    _state['controller'].stop()  # let the current play() exit at a step boundary
  thread = _state['thread']
  if thread is not None:
    thread.join(timeout=10)  # best-effort; the gen guard protects new state
  _build_and_start(settings)


def _advance_one_step(timeout=180):
  """Advance the simulation by exactly one step; return False if it ended."""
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
  """Advance the sim a batch and return the new feed events."""
  events = []
  steps = 0
  # Step until we have new content (posts/replies) or hit the cap.
  while steps < _MAX_STEPS_PER_BATCH:
    if not _advance_one_step():
      break
    steps += 1
    if steps >= _STEPS_PER_BATCH:
      with _cond:
        events = sim_lib.collect_new_events(_state['sim'], _state['seen'], _author_models())
      if events:
        break
  if not events:
    with _cond:
      events = sim_lib.collect_new_events(_state['sim'], _state['seen'], _author_models())
  with _cond:
    finished = _state['finished']
  return events, finished


@app.route('/more')
def more():
  """Advance the simulation and return newly created posts/replies as JSON."""
  with _request_lock:
    try:
      _ensure_started()
      events, finished = _next_events()
    except Exception as exc:  # pylint: disable=broad-except
      return flask.jsonify({'error': str(exc)}), 500
  return flask.jsonify({
      'events': events,
      'finished': finished,
      'forum_name': (_state['settings'] or {}).get('forum_name', sim_lib.FORUM_NAME),
  })


@app.route('/all')
def all_posts():
  """Return the FULL current forum (all posts + replies), without advancing.

  Used on page load so the view always reflects everything on the server, even
  after a browser reload (the incremental /more would otherwise skip anything
  already marked seen). This resets the seen tracker to the current state, so
  subsequent /more calls return only newer activity.
  """
  with _request_lock:
    try:
      _ensure_started()
      with _cond:
        _state['seen'] = sim_lib.new_seen()  # re-emit everything, then re-sync
        events = sim_lib.collect_new_events(_state['sim'], _state['seen'], _author_models())
        finished = _state['finished']
    except Exception as exc:  # pylint: disable=broad-except
      return flask.jsonify({'error': str(exc)}), 500
  return flask.jsonify({
      'events': events,
      'finished': finished,
      'forum_name': (_state['settings'] or {}).get('forum_name', sim_lib.FORUM_NAME),
  })


@app.route('/post', methods=['POST'])
def post():
  """Inject a human-authored post into the forum and return it for rendering."""
  data = flask.request.get_json(silent=True) or {}
  content = (data.get('content') or '').strip()
  title = (data.get('title') or '').strip()
  if not content:
    return flask.jsonify({'error': 'Post content is required.'}), 400
  with _request_lock:
    try:
      _ensure_started()
      human_name = (_state['settings'] or {}).get('human_name') or sim_lib.HUMAN_NAME
      result = sim_lib.post_as_human(
          _state['sim'], content, title=title, author=human_name
      )
      if result is None:
        return flask.jsonify({'error': 'Forum is not ready yet.'}), 503
      # Mark as already-seen so the next /more does not re-render it.
      with _cond:
        post_id = result['post_id']
        _state['seen']['posts'].add(post_id)
        _state['seen']['replies'][post_id] = 0
    except Exception as exc:  # pylint: disable=broad-except
      return flask.jsonify({'error': str(exc)}), 500
  return flask.jsonify({'event': result['event']})


def _validate_settings(data):
  """Validate and normalize incoming settings from the configure form."""
  human_name = (data.get('human_name') or '').strip() or sim_lib.HUMAN_NAME

  twin_in = data.get('twin') or {}
  twin = {
      'enabled': bool(twin_in.get('enabled')),
      'model': (twin_in.get('model') or '').strip() or sim_lib.DEFAULT_MODEL,
      'prompt': (twin_in.get('prompt') or '').strip(),
  }
  twin_name = f'{human_name} (twin)' if twin['enabled'] else None

  seen_names = set()
  actors = []
  for a in data.get('actors') or []:
    name = (a.get('name') or '').strip()
    if not name:
      continue
    if name == human_name:
      raise ValueError(f'Actor name "{name}" clashes with your name.')
    if name == twin_name:
      raise ValueError(f'Actor name "{name}" clashes with your twin.')
    if name in seen_names:
      raise ValueError(f'Duplicate actor name: {name}')
    seen_names.add(name)
    model = (a.get('model') or '').strip()
    if not model:
      raise ValueError(f'Actor "{name}" needs a model.')
    actors.append({
        'name': name,
        'model': model,
        'personality': (a.get('personality') or '').strip(),
    })
  if not actors and not twin['enabled']:
    raise ValueError('Add at least one actor (or enable your digital twin).')
  gm_model = (data.get('gm_model') or '').strip()
  if not gm_model:
    raise ValueError('A game master model is required.')
  return {
      'forum_name': (data.get('forum_name') or '').strip() or sim_lib.FORUM_NAME,
      'premise': (data.get('premise') or '').strip() or sim_lib.PREMISE,
      'gm_model': gm_model,
      'human_name': human_name,
      'twin': twin,
      'actors': actors,
  }


@app.route('/settings')
def get_settings():
  """Return the current settings plus the suggested model list for the form."""
  with _request_lock:
    settings = _state['settings'] or sim_lib.default_settings()
  return flask.jsonify({
      'settings': settings,
      'known_models': sim_lib.KNOWN_MODELS,
      'human_name': sim_lib.HUMAN_NAME,
  })


@app.route('/configure', methods=['POST'])
def configure():
  """Rebuild the simulation from new settings (resets the forum)."""
  data = flask.request.get_json(silent=True) or {}
  try:
    settings = _validate_settings(data)
  except ValueError as exc:
    return flask.jsonify({'error': str(exc)}), 400
  with _request_lock:
    try:
      _reconfigure(settings)
    except Exception as exc:  # pylint: disable=broad-except
      return flask.jsonify({'error': str(exc)}), 500
  return flask.jsonify({'ok': True, 'forum_name': settings['forum_name']})


@app.route('/identity', methods=['POST'])
def identity():
  """Update just the human's display name live, without rebuilding the forum."""
  data = flask.request.get_json(silent=True) or {}
  name = (data.get('human_name') or '').strip() or sim_lib.HUMAN_NAME
  with _request_lock:
    _ensure_started()
    with _cond:
      _state['settings'] = {**(_state['settings'] or {}), 'human_name': name}
  return flask.jsonify({'ok': True, 'human_name': name})


@app.route('/')
def index():
  return flask.render_template_string(
      _PAGE, forum_name=sim_lib.FORUM_NAME, human_name=sim_lib.HUMAN_NAME
  )


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ forum_name }}</title>
<style>
  body { margin: 0; background: #f5f8fa;
         font-family: -apple-system, "Segoe UI", Roboto, sans-serif; }
  .feed { max-width: 620px; margin: 0 auto; padding: 16px 12px 60px; }
  .feed-title { font-size: 22px; font-weight: 800; color: #0f1419;
                position: sticky; top: 0; background: #f5f8fa;
                padding: 14px 4px; border-bottom: 1px solid #e1e8ed; }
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
  .settings-hint { font-size: 12px; color: #8899a6; margin-top: 6px; }
  .copy-link { font-size: 12px; font-weight: 600; color: #1d9bf0;
               text-decoration: none; cursor: pointer; white-space: nowrap; }
  .copy-link:hover { text-decoration: underline; }
  .section-title { font-weight: 800; color: #0f1419; font-size: 15px;
                   margin: 18px 0 2px; padding-top: 12px;
                   border-top: 1px solid #eef2f4; }
  .check-label { display: flex; align-items: center; gap: 8px;
                 font-weight: 600; color: #0f1419; margin: 10px 0 3px; }
  .check-label input { width: auto; }
  .feed-title { padding-left: 44px; }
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
    <label>Forum name</label>
    <input id="set-forum" type="text">
    <label>Premise / topic</label>
    <textarea id="set-premise"></textarea>
    <label>Game master model</label>
    <input id="set-gm" type="text" list="model-options">

    <div class="section-title">Digital twin agent</div>
    <label>Your name (used for your own posts instead of &quot;You&quot;)</label>
    <div class="row2">
      <input id="set-human" type="text" style="flex:1">
      <button id="set-human-btn" type="button" class="ghost-btn">Set</button>
    </div>
    <div class="settings-hint">&quot;Set&quot; applies your name right away. (A
      full Apply also renames your twin.)</div>
    <label class="check-label">
      <input id="set-twin-enabled" type="checkbox">
      Add a digital twin agent of me (an actor named &quot;Name (twin)&quot;)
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

    <div class="section-title">Actors</div>
    <div id="actors"></div>
    <div class="btn-row">
      <button id="add-actor" type="button" class="ghost-btn">+ Add actor</button>
      <button id="apply-btn" type="button" class="apply-btn">Apply &amp; restart forum</button>
    </div>
    <div class="settings-hint">Applying rebuilds the simulation and starts a
      fresh, empty forum.</div>
  </div>
</aside>
<div class="feed">
  <div class="feed-title" id="feed-title">{{ forum_name }}</div>
  <div id="posts"></div>
  <div id="status"></div>
  <button id="more-btn" class="more-btn">Load more posts</button>
  <div class="composer">
    <textarea id="compose" placeholder="Join the conversation as {{ human_name }}…"></textarea>
    <div class="composer-row">
      <button id="post-btn" class="post-btn">Post</button>
    </div>
  </div>
</div>
<script>
let humanName = {{ human_name | tojson }};
const postsEl = document.getElementById('posts');
const statusEl = document.getElementById('status');
const moreBtn = document.getElementById('more-btn');
const composeEl = document.getElementById('compose');
const postBtn = document.getElementById('post-btn');
const feedTitleEl = document.getElementById('feed-title');
const modelOptionsEl = document.getElementById('model-options');
const menuBtn = document.getElementById('menu-btn');
const drawerEl = document.getElementById('drawer');
const drawerBackdropEl = document.getElementById('drawer-backdrop');
const drawerCloseEl = document.getElementById('drawer-close');
const setForumEl = document.getElementById('set-forum');
const setPremiseEl = document.getElementById('set-premise');
const setGmEl = document.getElementById('set-gm');
const actorsEl = document.getElementById('actors');
const addActorBtn = document.getElementById('add-actor');
const applyBtn = document.getElementById('apply-btn');
const setHumanEl = document.getElementById('set-human');
const setHumanBtn = document.getElementById('set-human-btn');
const twinEnabledEl = document.getElementById('set-twin-enabled');
const twinPromptEl = document.getElementById('set-twin-prompt');
const twinModelEl = document.getElementById('set-twin-model');
let loading = false, finished = false, posting = false;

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
function localTime(raw, fallback) {
  // Render an absolute timestamp in the viewer's own local timezone.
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
      '<div class="avatar" style="background:' + color(e.author) + '">'
      + escapeHtml(initials(e.author)) + '</div>'
      + '<div class="body">' + replyTo + title
      + '<div class="head"><span class="author">' + escapeHtml(e.author)
      + '</span>' + modelBadge + ' <span class="meta">\\u00B7 '
      + escapeHtml(meta) + '</span></div>'
      + '<div class="text">' + escapeHtml(e.content) + '</div></div>';
  return div;
}

async function loadMore() {
  if (loading || finished) return;
  loading = true;
  moreBtn.disabled = true;
  statusEl.innerHTML = '<span class="spinner"></span>running the simulation\\u2026';
  try {
    const resp = await fetch('/more');
    const data = await resp.json();
    if (data.error) {
      statusEl.textContent = 'Error: ' + data.error;
      finished = true;
      moreBtn.style.display = 'none';
      return;
    }
    (data.events || []).forEach(e => postsEl.appendChild(renderEvent(e)));
    if (data.finished) {
      finished = true;
      statusEl.textContent = 'The simulation has ended.';
      moreBtn.style.display = 'none';
    } else {
      statusEl.textContent = '';
      moreBtn.disabled = false;
    }
  } catch (err) {
    statusEl.textContent = 'Network error: ' + err;
    moreBtn.disabled = false;
  } finally {
    loading = false;
  }
}

async function submitPost() {
  const content = composeEl.value.trim();
  if (!content || posting) return;
  posting = true;
  postBtn.disabled = true;
  try {
    const resp = await fetch('/post', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({content: content}),
    });
    const data = await resp.json();
    if (data.error) {
      alert('Could not post: ' + data.error);
      return;
    }
    postsEl.appendChild(renderEvent(data.event));
    composeEl.value = '';
    postsEl.lastChild.scrollIntoView({behavior: 'smooth', block: 'end'});
  } catch (err) {
    alert('Network error: ' + err);
  } finally {
    posting = false;
    postBtn.disabled = false;
  }
}

async function loadAll() {
  // Full snapshot of everything currently on the server (used on page load so
  // a reload still shows all posts, not just newly-generated ones).
  if (loading) return;
  loading = true;
  moreBtn.disabled = true;
  statusEl.innerHTML = '<span class="spinner"></span>loading the forum\\u2026';
  try {
    const resp = await fetch('/all');
    const data = await resp.json();
    if (data.error) {
      statusEl.textContent = 'Error: ' + data.error;
      finished = true;
      moreBtn.style.display = 'none';
      return;
    }
    postsEl.innerHTML = '';  // full refresh
    (data.events || []).forEach(e => postsEl.appendChild(renderEvent(e)));
    finished = !!data.finished;
    if (finished) {
      statusEl.textContent = 'The simulation has ended.';
      moreBtn.style.display = 'none';
    } else {
      statusEl.textContent = '';
      moreBtn.disabled = false;
    }
  } catch (err) {
    statusEl.textContent = 'Network error: ' + err;
    moreBtn.disabled = false;
  } finally {
    loading = false;
    // If the forum is still empty, generate an initial batch.
    if (!finished && postsEl.children.length === 0) loadMore();
  }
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

function gatherSettings() {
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
    premise: setPremiseEl.value.trim(),
    gm_model: setGmEl.value.trim(),
    human_name: setHumanEl.value.trim(),
    twin: {
      enabled: twinEnabledEl.checked,
      prompt: twinPromptEl.value,
      model: twinModelEl.value.trim(),
    },
    actors: actors,
  };
}

function applyHumanName(name) {
  humanName = name || 'You';
  composeEl.placeholder = 'Join the conversation as ' + humanName + '\\u2026';
}

function setTitle(name) {
  if (name) { feedTitleEl.textContent = name; document.title = name; }
}

async function loadSettings() {
  try {
    const resp = await fetch('/settings');
    const data = await resp.json();
    modelOptionsEl.innerHTML = (data.known_models || [])
        .map(m => '<option value="' + escapeHtml(m) + '">').join('');
    const s = data.settings || {};
    setForumEl.value = s.forum_name || '';
    setPremiseEl.value = s.premise || '';
    setGmEl.value = s.gm_model || '';
    setHumanEl.value = s.human_name || '';
    const twin = s.twin || {};
    twinEnabledEl.checked = !!twin.enabled;
    twinPromptEl.value = twin.prompt || '';
    twinModelEl.value = twin.model || '';
    actorsEl.innerHTML = '';
    (s.actors || []).forEach(addActorRow);
    setTitle(s.forum_name);
    applyHumanName(s.human_name);
  } catch (err) { /* keep form defaults */ }
}

async function applySettings() {
  const settings = gatherSettings();
  if (!settings.actors.length) { alert('Add at least one actor.'); return; }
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
    applyHumanName(settings.human_name);
    finished = false;
    moreBtn.style.display = '';
    postsEl.innerHTML = '';
    closeDrawer();
    loadAll();  // fresh forum -> empty, then auto-generates a first batch
  } catch (err) {
    alert('Network error: ' + err);
  } finally {
    applyBtn.disabled = false;
    applyBtn.textContent = prev;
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

async function saveIdentity() {
  const name = setHumanEl.value.trim() || 'You';
  setHumanBtn.disabled = true;
  try {
    const resp = await fetch('/identity', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({human_name: name}),
    });
    const data = await resp.json();
    if (data.error) { alert(data.error); return; }
    applyHumanName(data.human_name);
    const prev = setHumanBtn.textContent;
    setHumanBtn.textContent = 'Set \\u2713';
    setTimeout(() => { setHumanBtn.textContent = prev; }, 1200);
  } catch (err) {
    alert('Network error: ' + err);
  } finally {
    setHumanBtn.disabled = false;
  }
}
setHumanBtn.addEventListener('click', saveIdentity);
setHumanEl.addEventListener('keydown', e => {
  if (e.key === 'Enter') { e.preventDefault(); saveIdentity(); }
});

menuBtn.addEventListener('click', openDrawer);
drawerCloseEl.addEventListener('click', closeDrawer);
drawerBackdropEl.addEventListener('click', closeDrawer);
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawer(); });
addActorBtn.addEventListener('click', () => addActorRow());
applyBtn.addEventListener('click', applySettings);
moreBtn.addEventListener('click', loadMore);
postBtn.addEventListener('click', submitPost);
loadSettings();  // populate the settings form
loadAll();  // show the full current forum on load
</script>
</body>
</html>
"""


if __name__ == '__main__':
  # Bind to 0.0.0.0 so the server is reachable through the dev container's
  # forwarded port (binding to 127.0.0.1 only listens on the container's
  # loopback and is often not reachable from the host browser). Override with
  # the HOST / PORT env vars if needed.
  host = os.environ.get('HOST', '0.0.0.0')
  port = int(os.environ.get('PORT', '5000'))
  app.run(host=host, port=port, threaded=True)
