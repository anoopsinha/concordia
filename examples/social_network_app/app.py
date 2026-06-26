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
# serialize the /more endpoint so we never step the controller concurrently).
_state = {
    'sim': None,
    'controller': None,
    'seen': sim_lib.new_seen(),
    'steps_done': 0,
    'started': False,
    'finished': False,
}
_cond = threading.Condition()
_request_lock = threading.Lock()


def _step_callback(_step_data):
  with _cond:
    _state['steps_done'] += 1
    _cond.notify_all()


def _run_sim():
  try:
    _state['sim'].play(
        max_steps=_TOTAL_MAX_STEPS,
        step_controller=_state['controller'],
        step_callback=_step_callback,
    )
  finally:
    with _cond:
      _state['finished'] = True
      _cond.notify_all()


def _ensure_started():
  """Build the model/sim and launch the (paused) background sim thread once."""
  if _state['started']:
    return
  model, embedder = sim_lib.build_model_and_embedder()
  _state['sim'] = sim_lib.build_simulation(model, embedder)
  _state['controller'] = step_controller_lib.StepController(start_paused=True)
  _state['started'] = True
  threading.Thread(target=_run_sim, daemon=True).start()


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
        events = sim_lib.collect_new_events(_state['sim'], _state['seen'])
      if events:
        break
  if not events:
    with _cond:
      events = sim_lib.collect_new_events(_state['sim'], _state['seen'])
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
      'forum_name': sim_lib.FORUM_NAME,
  })


@app.route('/')
def index():
  return flask.render_template_string(_PAGE, forum_name=sim_lib.FORUM_NAME)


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
  .text { font-size: 15px; color: #0f1419; white-space: pre-wrap;
          word-wrap: break-word; line-height: 1.4; }
  #status { text-align: center; color: #536471; padding: 14px; font-size: 14px; }
  .more-btn { display: block; width: 100%; padding: 14px; margin-top: 12px;
              font-size: 15px; font-weight: 700; color: #fff; background: #1d9bf0;
              border: none; border-radius: 999px; cursor: pointer; }
  .more-btn:hover:not(:disabled) { background: #1a8cd8; }
  .more-btn:disabled { background: #8ecdf5; cursor: default; }
  .spinner { display: inline-block; width: 18px; height: 18px;
             border: 3px solid #cfd9de; border-top-color: #1d9bf0;
             border-radius: 50%; animation: spin 0.8s linear infinite;
             vertical-align: middle; margin-right: 8px; }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<div class="feed">
  <div class="feed-title">{{ forum_name }}</div>
  <div id="posts"></div>
  <div id="status"></div>
  <button id="more-btn" class="more-btn">Load more posts</button>
</div>
<script>
const postsEl = document.getElementById('posts');
const statusEl = document.getElementById('status');
const moreBtn = document.getElementById('more-btn');
let loading = false, finished = false;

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
function renderEvent(e) {
  const div = document.createElement('div');
  div.className = 'post' + (e.kind === 'reply' ? ' reply' : '');
  const meta = [e.timestamp, '\\u25B2 ' + (e.votes || 0)].filter(Boolean)
      .join(' \\u00B7 ');
  const replyTo = e.kind === 'reply' && e.parent_title
      ? '<div class="reply-to">\\u21B3 replying to: ' + escapeHtml(e.parent_title)
        + '</div>' : '';
  const title = e.title
      ? '<div class="ptitle">' + escapeHtml(e.title) + '</div>' : '';
  div.innerHTML =
      '<div class="avatar" style="background:' + color(e.author) + '">'
      + escapeHtml(initials(e.author)) + '</div>'
      + '<div class="body">' + replyTo + title
      + '<div class="head"><span class="author">' + escapeHtml(e.author)
      + '</span> <span class="meta">\\u00B7 ' + escapeHtml(meta) + '</span></div>'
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

moreBtn.addEventListener('click', loadMore);
loadMore();  // load the first batch automatically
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
