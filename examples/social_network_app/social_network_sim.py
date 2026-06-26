"""Shared simulation setup for the interactive social-network web app.

This mirrors ``examples/social_network.ipynb``: the same actors, the same
``async_social_media`` forum game master, and the same brevity setting. On top
of that it exposes helpers to:

  * build the language model + embedder and the simulation, and
  * pull *new* forum activity (posts and replies) since the last check as a
    flat, chronological event stream -- which is what the web app appends to
    the feed each time the reader scrolls to the bottom.
"""

import datetime
import os

from concordia.contrib import language_models as language_model_utils
from concordia.contrib.components.game_master import forum as forum_module
from concordia.environment.engines import asynchronous
import concordia.prefabs.entity as entity_prefabs
import concordia.prefabs.game_master as game_master_prefabs
from concordia.prefabs.game_master import async_social_media as social_gm
from concordia.prefabs.simulation import generic as simulation
from concordia.typing import prefab as prefab_lib
from concordia.utils import async_measurements
from concordia.utils import helper_functions
import numpy as np
import sentence_transformers


FORUM_NAME = 'The Bay Area Futurists Forum'
FORUM_GM_NAME = 'forum_rules'

# Display name for the interactive human participant.
HUMAN_NAME = 'You'

# name -> list of formative memories describing the agent.
MEMBERS = {
    'Ada Okafor': [
        'Ada Okafor is a 31-year-old machine-learning engineer in Oakland who'
        ' believes powerful AI is only a few years away and posts optimistic'
        ' takes about it.',
        'Ada loves citing recent papers and gets impatient with what she sees'
        ' as fear-mongering about AI.',
    ],
    'Marcus Reilly': [
        'Marcus Reilly is a 47-year-old high-school teacher in San Jose who is'
        ' deeply skeptical of AI hype and worries about its effect on his'
        ' students.',
        'Marcus is witty and a bit sarcastic, and enjoys poking holes in grand'
        ' claims about technology.',
    ],
    'Lena Vasquez': [
        'Lena Vasquez is a 38-year-old startup founder in San Francisco'
        ' building AI tools, pragmatic and focused on what actually ships to'
        ' customers.',
        'Lena tries to find middle ground in debates but defends entrepreneurs'
        ' against criticism.',
    ],
}

PREMISE = (
    f'It is 2026 in the San Francisco Bay Area. Members of {FORUM_NAME} are'
    ' discussing whether recent AI progress is a step toward genuine'
    ' understanding or just sophisticated pattern matching.'
)

# Keep posts short (same instruction the notebook appends to the GM prompt).
BRIEF_CALL_TO_ACTION = social_gm.DEFAULT_CALL_TO_ACTION + (
    '\nKeep "content" to at most 1-2 short sentences (under ~40 words). '
    'Be punchy and conversational, like a real social-media post -- no essays.'
)

# History-length knobs copied from the social_media example.
_OBSERVATION_HISTORY_LENGTH = 20
_SITUATION_PERCEPTION_HISTORY_LENGTH = 40
_SELF_PERCEPTION_HISTORY_LENGTH = 1_000_000
_PERSON_BY_SITUATION_HISTORY_LENGTH = 0


def build_model_and_embedder(model_name='gemini-2.5-flash'):
  """Build the Gemini model and the local sentence embedder."""
  api_key = os.environ.get('GEMINI_API_KEY', '')
  if not api_key:
    raise ValueError(
        'GEMINI_API_KEY is not set. Load it from .env before starting.'
    )
  model = language_model_utils.language_model_setup(
      api_type='gemini',
      model_name=model_name,
      api_key=api_key,
      disable_language_model=False,
  )
  st_model = sentence_transformers.SentenceTransformer(
      'sentence-transformers/all-mpnet-base-v2'
  )
  embedder = lambda x: st_model.encode(x, show_progress_bar=False)
  return model, embedder


def _build_config():
  """Build the simulation config: one agent per member + the forum GM."""
  entity_instances = [
      prefab_lib.InstanceConfig(
          prefab='basic__Entity',
          role=prefab_lib.Role.ENTITY,
          params={
              'name': name,
              'observation_history_length': _OBSERVATION_HISTORY_LENGTH,
              'situation_perception_history_length': (
                  _SITUATION_PERCEPTION_HISTORY_LENGTH
              ),
              'self_perception_history_length': _SELF_PERCEPTION_HISTORY_LENGTH,
              'person_by_situation_history_length': (
                  _PERSON_BY_SITUATION_HISTORY_LENGTH
              ),
          },
      )
      for name in MEMBERS
  ]

  game_masters = [
      prefab_lib.InstanceConfig(
          prefab='async_social_media__GameMaster',
          role=prefab_lib.Role.GAME_MASTER,
          params={
              'name': FORUM_GM_NAME,
              'forum_name': FORUM_NAME,
              'call_to_action': BRIEF_CALL_TO_ACTION,
          },
      ),
      prefab_lib.InstanceConfig(
          prefab='formative_memories_initializer__GameMaster',
          role=prefab_lib.Role.INITIALIZER,
          params={
              'name': 'initial setup',
              'next_game_master_name': FORUM_GM_NAME,
              'player_specific_context': {
                  name: '\n'.join(mem) for name, mem in MEMBERS.items()
              },
              'player_specific_memories': MEMBERS,
              'shared_memories': [
                  f'{FORUM_NAME} is an online forum where Bay Area residents'
                  ' debate the future of AI and technology.',
                  'Members post threads, reply to each other, and react to'
                  ' each other’s posts.',
                  'The culture here favors brief, punchy posts -- a sentence or'
                  ' two. Long-winded essays are frowned upon.',
              ],
          },
      ),
  ]

  return prefab_lib.Config(
      default_premise=PREMISE,
      prefabs={
          **helper_functions.get_package_classes(entity_prefabs),
          **helper_functions.get_package_classes(game_master_prefabs),
      },
      instances=entity_instances + game_masters,
  )


def build_simulation(model, embedder):
  """Build the Simulation on the asynchronous engine (paused stepping ready)."""
  config = _build_config()
  engine = asynchronous.Asynchronous()
  # The async engine requires a single shared measurements object on every
  # instance.
  measurements = async_measurements.ReactiveMeasurements()
  for instance in config.instances:
    instance.params = {**instance.params, 'measurements': measurements}
  return simulation.Simulation(
      config=config,
      model=model,
      embedder=embedder,
      engine=engine,
  )


def get_forum_state(sim):
  """Return the ForumState component from the simulation, or None."""
  for gm in sim.get_game_masters():
    try:
      component = gm.get_component(forum_module.DEFAULT_FORUM_COMPONENT_KEY)
    except Exception:  # pylint: disable=broad-except
      component = None
    if component is not None and hasattr(component, '_posts'):
      return component
  return None


def format_timestamp(ts):
  """Format an ISO timestamp like 'Jun 26, 2026, 4:20 AM' (else pass through)."""
  if not ts:
    return ''
  try:
    dt = datetime.datetime.fromisoformat(str(ts))
  except ValueError:
    return str(ts)
  hour = dt.strftime('%I').lstrip('0') or '12'
  return f"{dt.strftime('%b %d, %Y')}, {hour}:{dt.strftime('%M %p')}"


def new_seen():
  """Create a fresh 'seen' tracker for collect_new_events()."""
  return {'posts': set(), 'replies': {}}


def collect_new_events(sim, seen):
  """Return new post/reply events since the last call; mutates ``seen``.

  Each event is a dict with: kind ('post'|'reply'), author, title (posts only),
  content, timestamp (formatted), parent_title and parent_id (replies only),
  and votes. Events are returned in chronological order so the feed can simply
  append them at the bottom.
  """
  forum_state = get_forum_state(sim)
  events = []
  if forum_state is None:
    return events
  posts = forum_state._posts  # pylint: disable=protected-access
  for post_id in sorted(posts):
    post = posts[post_id]
    if post_id not in seen['posts']:
      seen['posts'].add(post_id)
      events.append({
          'kind': 'post',
          'author': post.author,
          'title': post.title,
          'content': post.content,
          'timestamp': format_timestamp(post.timestamp),
          'raw_timestamp': str(post.timestamp),
          'votes': post.votes,
          'parent_title': None,
          'parent_id': None,
      })
    already = seen['replies'].get(post_id, 0)
    for reply in post.replies[already:]:
      events.append({
          'kind': 'reply',
          'author': reply.get('author', ''),
          'title': None,
          'content': reply.get('content', ''),
          'timestamp': format_timestamp(reply.get('timestamp', '')),
          'raw_timestamp': str(reply.get('timestamp', '')),
          'votes': reply.get('votes', 0),
          'parent_title': post.title,
          'parent_id': post_id,
      })
    seen['replies'][post_id] = len(post.replies)
  events.sort(key=lambda e: e['raw_timestamp'])
  return events


def post_as_human(sim, content, title='', author=HUMAN_NAME):
  """Inject a human-authored post into the shared forum.

  ``ForumState`` is thread-safe, so this is safe to call while the simulation
  thread is stepping. The AI agents read the forum on their next observation
  step, so they can see and reply to this post when the simulation advances.

  Returns a dict with the new ``post_id`` and a feed ``event`` (already
  formatted for rendering), or None if the forum is not available yet.
  """
  forum_state = get_forum_state(sim)
  if forum_state is None:
    return None
  post_id = forum_state.create_post(
      author=author, title=title, content=content
  )
  post = forum_state._posts[post_id]  # pylint: disable=protected-access
  return {
      'post_id': post_id,
      'event': {
          'kind': 'post',
          'author': author,
          'title': post.title,
          'content': post.content,
          'timestamp': format_timestamp(post.timestamp),
          'raw_timestamp': str(post.timestamp),
          'votes': post.votes,
          'parent_title': None,
          'parent_id': None,
          'mine': True,
      },
  }
