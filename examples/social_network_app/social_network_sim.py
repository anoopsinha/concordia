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

from concordia.contrib.components.game_master import forum as forum_module
from concordia.contrib.language_models.openai.gpt_model import GptLanguageModel
from concordia.environment.engines import asynchronous
from concordia.language_model import language_model as language_model_lib
from concordia.language_model import retry_wrapper
import concordia.prefabs.entity as entity_prefabs
from concordia.prefabs.game_master import async_social_media as social_gm
import concordia.prefabs.game_master as game_master_prefabs
from concordia.prefabs.simulation import generic as simulation
from concordia.typing import prefab as prefab_lib
from concordia.utils import async_measurements
from concordia.utils import helper_functions
import numpy as np
import openai
import sentence_transformers

FORUM_NAME = 'The Agent Social Forum'
FORUM_GM_NAME = 'forum_rules'

# Display name for the interactive human participant.
HUMAN_NAME = 'You'

# All models are served through Poe's OpenAI-compatible API.
POE_BASE_URL = 'https://api.poe.com/v1'

# Per-request timeout (seconds). The 60s library default is too low for heavy
# models like Claude-Opus on long prompts (formative-memory init), which caused
# request timeouts that crashed the whole simulation thread.
_REQUEST_TIMEOUT = 240.0

# Transient errors worth retrying rather than letting them end the simulation.
_RETRY_ON = (
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)

# Default model (used for the game master and any actor not listed below).
DEFAULT_MODEL = 'Claude-Opus-4.8'

# Per-actor model assignment via Poe submodels -- each actor runs on a
# different provider's model. Actors not listed fall back to DEFAULT_MODEL.
MEMBER_MODELS = {
    'Ada Okafor': 'GPT-5',                 # optimist on OpenAI
    'Marcus Reilly': 'Claude-Sonnet-4.5',  # skeptic on Anthropic
    'Lena Vasquez': 'gemini-3.5-flash',    # pragmatist on Google
}

# Poe submodels verified to work; offered as suggestions in the settings UI
# (which also accepts any custom Poe model name).
KNOWN_MODELS = [
    'gemini-3.5-flash',
    'gemini-2.5-flash',
    'gemini-2.5-flash-lite',
    'GPT-5',
    'GPT-5-mini',
    'Claude-Sonnet-4.5',
    'Claude-Opus-4.8',
    'Grok-4',
]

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
    ' discussing how to get a job in the AI economy.  Their goal is to come up'
    ' with a plan for getting a job.'
)

# The single question the whole forum focuses on (settable in the UI).
FOCUS_QUESTION = 'How to get a job in the AI economy?'

# Keep posts short and discourage fabrication. Appended to the GM action prompt
# that every actor receives, so it applies to each actor when they post/reply.
BRIEF_CALL_TO_ACTION = social_gm.DEFAULT_CALL_TO_ACTION + (
    '\nKeep "content" to at most 1-2 short sentences (under ~40 words). '
    'Be punchy and conversational, like a real social-media post -- no essays.'
    '\nDo NOT fabricate facts. Never invent or cite specific papers, authors,'
    ' studies, statistics, percentages, benchmarks, URLs, links, datasets,'
    ' products, or events, and do not claim to have read a study or to have'
    ' built or shipped a specific thing. Speak only from your own opinions and'
    ' general knowledge; if you do not know a specific detail, stay general'
    ' rather than making one up.'
)


def build_call_to_action(question):
  """Action prompt: brevity + no fabrication + strict focus on one question."""
  # Escape braces so the GM's later .format(name=...) leaves the text intact.
  q = (question or FOCUS_QUESTION).strip().replace('{', '{{').replace('}', '}}')
  return BRIEF_CALL_TO_ACTION + (
      '\nThis forum exists to answer ONE question and nothing else:'
      f' "{q}".'
      ' Every post and reply MUST stay strictly on this question -- never'
      ' change the subject, start an unrelated topic, or drift. Read the'
      ' previous messages and push the discussion forward with a logical,'
      ' on-topic contribution that builds on what was already said and moves'
      ' closer to a concrete answer: add a new consideration, refine or'
      ' challenge a prior point, or propose part of the answer. Prefer'
      ' replying within the existing thread over starting a new post, so the'
      ' forum stays a single focused thread.'
  )


# History-length knobs copied from the social_media example.
_OBSERVATION_HISTORY_LENGTH = 20
_SITUATION_PERCEPTION_HISTORY_LENGTH = 40
_SELF_PERCEPTION_HISTORY_LENGTH = 1_000_000
_PERSON_BY_SITUATION_HISTORY_LENGTH = 0


class PoeLanguageModel(GptLanguageModel):
  """OpenAI-compatible model for Poe that sends only standard parameters.

  The base GptLanguageModel sends GPT-5-only extensions (reasoning_effort and
  verbosity) on every request. Poe rejects the full GPT-5 parameter set for
  non-OpenAI submodels (e.g. Gemini, Claude) with "Failed to parse parameters",
  so this override drops those two extensions. Both sample_text and
  sample_choice funnel through _sample_text, so this fixes both.
  """

  def _sample_text(
      self,
      prompt,
      reasoning_effort,
      verbosity,
      *,
      max_tokens=language_model_lib.DEFAULT_MAX_TOKENS,
      terminators=language_model_lib.DEFAULT_TERMINATORS,
      temperature=1.0,
      top_p=language_model_lib.DEFAULT_TOP_P,
      timeout=language_model_lib.DEFAULT_TIMEOUT_SECONDS,
      seed=None,
  ):
    del reasoning_effort, verbosity, terminators, top_p  # not sent to Poe
    messages = [
        {
            'role': 'system',
            'content': (
                'You always continue input provided by the user and you never'
                ' repeat what the user already said.'
            ),
        },
        {'role': 'user', 'content': 'Question: Is Jake a turtle?\nAnswer: Jake is '},
        {'role': 'assistant', 'content': 'not a turtle.'},
        {
            'role': 'user',
            'content': (
                'Question: What is Priya doing right now?\nAnswer: Priya is'
                ' currently '
            ),
        },
        {'role': 'assistant', 'content': 'sleeping.'},
        {'role': 'user', 'content': prompt},
    ]
    del timeout  # heavy models need more than the 60s library default
    response = self._client.chat.completions.create(
        model=self._model_name,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_tokens,
        timeout=_REQUEST_TIMEOUT,
        seed=seed,
    )
    if self._measurements is not None:
      self._measurements.publish_datum(
          self._channel,
          {'raw_text_length': len(response.choices[0].message.content)},
      )
    return response.choices[0].message.content


def _build_model(model_name):
  """Build a single model client: a Poe submodel via the OpenAI-compatible API."""
  api_key = os.environ.get('POE_API_KEY', '')
  if not api_key:
    raise ValueError(
        'POE_API_KEY is not set. Load it from .env before starting.'
    )
  model = PoeLanguageModel(
      model_name=model_name,
      api_key=api_key,
      api_base=POE_BASE_URL,
  )
  # Retry transient API errors so a single blip doesn't end the simulation.
  return retry_wrapper.RetryLanguageModel(
      model, retry_on_exceptions=_RETRY_ON, retry_tries=3
  )


def default_settings():
  """Return the default UI settings (forum, premise, GM model, actors, twin)."""
  return {
      'forum_name': FORUM_NAME,
      'premise': PREMISE,
      'question': FOCUS_QUESTION,
      'gm_model': DEFAULT_MODEL,
      'human_name': HUMAN_NAME,
      'twin': {
          'enabled': False,
          'model': DEFAULT_MODEL,
          'prompt': '',
      },
      'actors': [
          {
              'name': name,
              'personality': '\n'.join(memories),
              'model': MEMBER_MODELS.get(name, DEFAULT_MODEL),
          }
          for name, memories in MEMBERS.items()
      ],
  }


def twin_actor_name(settings):
  """Name of the digital-twin actor for the given settings, e.g. 'Anoop (twin)'."""
  human = (settings.get('human_name') or HUMAN_NAME).strip()
  return f'{human} (twin)'


def effective_actors(settings):
  """Actor list including the digital-twin actor (prepended) when enabled."""
  actors = list(settings.get('actors') or [])
  twin = settings.get('twin') or {}
  if twin.get('enabled'):
    actors = [{
        'name': twin_actor_name(settings),
        'personality': twin.get('prompt', ''),
        'model': twin.get('model') or DEFAULT_MODEL,
    }] + actors
  return actors


def build_embedder():
  """Build the local sentence embedder (load once; reuse across rebuilds)."""
  st_model = sentence_transformers.SentenceTransformer(
      'sentence-transformers/all-mpnet-base-v2'
  )
  return lambda x: st_model.encode(x, show_progress_bar=False)


def build_model_clients(settings):
  """Build the GM model and per-actor model clients from settings.

  Returns (gm_model, agent_models) where agent_models maps actor name -> model.
  Clients are cached by model name, so actors sharing a model share one client.
  """
  cache = {}

  def get_model(name):
    if name not in cache:
      cache[name] = _build_model(name)
    return cache[name]

  gm_model = get_model(settings['gm_model'])
  agent_models = {
      actor['name']: get_model(actor['model'])
      for actor in effective_actors(settings)
  }
  return gm_model, agent_models


def _build_config(settings):
  """Build the simulation config from settings: one agent per actor + the GM."""
  actors = effective_actors(settings)
  # Personality text (one trait/memory per line) -> list of formative memories.
  member_memories = {
      actor['name']: [
          line.strip()
          for line in actor['personality'].splitlines()
          if line.strip()
      ]
      for actor in actors
  }
  forum_name = settings['forum_name']
  question = (settings.get('question') or FOCUS_QUESTION).strip()
  background = (settings.get('premise') or '').strip()
  focus_premise = (
      'This forum is dedicated to answering a single question, and staying'
      f' strictly on it: "{question}".'
  )
  if background:
    focus_premise = background + '\n\n' + focus_premise

  entity_instances = [
      prefab_lib.InstanceConfig(
          prefab='basic__Entity',
          role=prefab_lib.Role.ENTITY,
          params={
              'name': actor['name'],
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
      for actor in actors
  ]

  game_masters = [
      prefab_lib.InstanceConfig(
          prefab='async_social_media__GameMaster',
          role=prefab_lib.Role.GAME_MASTER,
          params={
              'name': FORUM_GM_NAME,
              'forum_name': forum_name,
              'call_to_action': build_call_to_action(question),
          },
      ),
      prefab_lib.InstanceConfig(
          prefab='formative_memories_initializer__GameMaster',
          role=prefab_lib.Role.INITIALIZER,
          params={
              'name': 'initial setup',
              'next_game_master_name': FORUM_GM_NAME,
              'player_specific_context': {
                  name: '\n'.join(mem) for name, mem in member_memories.items()
              },
              'player_specific_memories': member_memories,
              'shared_memories': [
                  (
                      f'{forum_name} exists to answer ONE single question and'
                      f' stay on it: "{question}". Every message stays strictly'
                      ' on this question, builds on the discussion so far, and'
                      ' pushes toward a concrete answer without switching'
                      ' topics. The forum is a single focused thread.'
                  ),
                  (
                      'Members reply to each other, building one on-topic'
                      ' thread rather than starting unrelated posts.'
                  ),
                  (
                      'The culture here favors brief, punchy posts -- a'
                      ' sentence or two. Long-winded essays are frowned upon.'
                  ),
                  (
                      'Members speak from opinion and general knowledge. They'
                      ' do not fabricate citations, statistics, links, or'
                      ' research results, and calling out made-up specifics is'
                      ' encouraged.'
                  ),
              ],
          },
      ),
  ]

  return prefab_lib.Config(
      default_premise=focus_premise,
      prefabs={
          **helper_functions.get_package_classes(entity_prefabs),
          **helper_functions.get_package_classes(game_master_prefabs),
      },
      instances=entity_instances + game_masters,
  )


class PerActorSimulation(simulation.Simulation):
  """Simulation that lets each entity use its own language model.

  The generic Simulation builds every entity with one shared agent model. This
  subclass temporarily swaps in a per-name model around each add_entity call,
  so different actors can run on different models. agent_models maps an entity
  name to its LanguageModel; unlisted entities use the default model.
  """

  def __init__(self, *args, agent_models=None, **kwargs):
    # Must be set before super().__init__, which calls add_entity().
    self._agent_models = agent_models or {}
    super().__init__(*args, **kwargs)

  def add_entity(self, instance_config, state=None):
    name = instance_config.params.get('name')
    model = self._agent_models.get(name)
    if model is None:
      return super().add_entity(instance_config, state)
    saved_model = self._agent_model
    self._agent_model = model  # used by super().add_entity for this entity
    try:
      return super().add_entity(instance_config, state)
    finally:
      self._agent_model = saved_model


def build_simulation(settings, gm_model, agent_models, embedder):
  """Build the Simulation on the asynchronous engine (paused stepping ready).

  gm_model is the game master's model; agent_models ({name: LanguageModel})
  gives each actor its own model.
  """
  config = _build_config(settings)
  engine = asynchronous.Asynchronous()
  # The async engine requires a single shared measurements object on every
  # instance.
  measurements = async_measurements.ReactiveMeasurements()
  for instance in config.instances:
    instance.params = {**instance.params, 'measurements': measurements}
  return PerActorSimulation(
      config=config,
      model=gm_model,
      embedder=embedder,
      engine=engine,
      agent_models=agent_models,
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


def _to_aware_iso(ts):
  """Return an absolute ISO-8601 timestamp (with tz offset) for the client.

  Forum timestamps come from datetime.now() and are naive in the server's
  local timezone (UTC in the container). Attaching the offset lets the browser
  render them in the viewer's own local time.
  """
  try:
    dt = datetime.datetime.fromisoformat(str(ts))
  except (ValueError, TypeError):
    return str(ts)
  if dt.tzinfo is None:
    dt = dt.astimezone()  # assume server-local tz, make it absolute
  return dt.isoformat()


def new_seen():
  """Create a fresh 'seen' tracker for collect_new_events()."""
  return {'posts': set(), 'replies': {}}


def collect_new_events(sim, seen, author_models=None):
  """Return new post/reply events since the last call; mutates ``seen``.

  author_models maps an actor name to its model name (for the model badge);
  authors not in the map (e.g. the human) get no model. Each event is a dict
  with: kind ('post'|'reply'), author, model, title (posts only), content,
  timestamp, parent_* (replies only), and votes. Events are chronological.
  """
  author_models = author_models or {}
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
          'model': author_models.get(post.author),
          'title': post.title,
          'content': post.content,
          'timestamp': format_timestamp(post.timestamp),
          'raw_timestamp': _to_aware_iso(post.timestamp),
          'votes': post.votes,
          'parent_title': None,
          'parent_id': None,
      })
    already = seen['replies'].get(post_id, 0)
    for reply in post.replies[already:]:
      reply_author = reply.get('author', '')
      events.append({
          'kind': 'reply',
          'author': reply_author,
          'model': author_models.get(reply_author),
          'title': None,
          'content': reply.get('content', ''),
          'timestamp': format_timestamp(reply.get('timestamp', '')),
          'raw_timestamp': _to_aware_iso(reply.get('timestamp', '')),
          'votes': reply.get('votes', 0),
          'parent_title': post.title,
          'parent_author': post.author,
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
          'model': None,  # human participant has no model
          'title': post.title,
          'content': post.content,
          'timestamp': format_timestamp(post.timestamp),
          'raw_timestamp': _to_aware_iso(post.timestamp),
          'votes': post.votes,
          'parent_title': None,
          'parent_id': None,
          'mine': True,
      },
  }
