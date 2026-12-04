# White Circle

A `whitecircle` reward term scores each completion with the White Circle API (`POST /api/events`): Halo sends the
completion and its conversation, the API returns a verdict for each policy of a White Circle environment (flagged or
not flagged), and Halo converts the verdicts into a score in `[0, 1]`. The term is available in online GRPO,
environmental GRPO and offline reward scoring. Fields shared by all reward terms, `on_error` and the launch probe: [Reward Terms](README.md).

```yaml
rewards:
  - source: accuracy
  - source: whitecircle
    name: policy
    weight: 0.5
    environment_id: your_environment_id
    policies: [policy_a, policy_b]    # optional: score only these policy ids
```

```bash
WHITECIRCLE_API_KEY=wc-... halo launch grpo/online examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml
```

This recipe trains Qwen3-4B on GSM8K with a vLLM server started as in [Online GRPO](../online.md); set its
`environment_id` first. `halo run create-whitecircle-policies` creates the policies of a JSON file in an environment,
each reading message text and tool-call arguments, and prints the matching `rewards:` block; `human-docs/cookbooks/halo-whitecircle-cookbook.md` walks through a full run.

The tool attaches policies through one condition, `halo-grpo`, shared by every environment it has run for. Each run
makes that condition select exactly the file's policies and adds the environment to it, so running it for a second
environment, or with another file, changes what the first environment checks: a term there that lists a policy the new
file lacks fails every check (`whitecircle/<name>/scored` drops to 0), and a term that lists none scores against the
new set with no error. One file must therefore hold every policy that any environment attached to `halo-grpo` still
needs; `--dry-run` shows what a run would change.

A same-named policy of the tool's own whose rules or event selectors differ from the file's is replaced. The condition
drops it before the delete, so a run that fails midway leaves a condition selecting fewer policies, possibly none, but
never a deleted one.

## Score

Only the verdicts on the completion's own events count: its assistant text and the arguments of its tool calls. A
flagged verdict on the prompt or on a tool output does not lower the score.

| Term lists | Score | Flagged (`whitecircle/<name>/flagged`) |
|---|---|---|
| Neither `policies` nor `checklist` | 1 if no verdict on the completion is flagged, else 0 | Score is 0 |
| `policies` | Fraction of the listed policies with no flagged verdict on the completion | Score is below 1 |
| `checklist` | 1 minus the confidence; confidence = fraction of the checklist's items with a flagged verdict on the completion | Confidence is 0.5 or more |

- With `policies` or `checklist`, verdicts of policies outside the list do not affect the score, so several terms
  can share one environment, each with its own policies.
- A term lists `policies` or `checklist`, not both.
- A completion with nothing to check scores 0, and Halo sends no request: under `view: final` one without a final answer (on the environment arm, an episode that delivered none, whatever it wrote), under `view: full` one with no text and no tool call. It violates nothing, and full credit for it would reward an empty reply.

### Veto

With `veto: true` a flagged completion strips the episode of its credits, the environment's grade included, while
penalties stand: the same gate a [veto judge](judge.md) applies. Flagged means any listed policy flagged, a checklist
at its flag confidence, or with neither listed any flagged verdict. The term's own score is priced only by a weight at
or below 0 (a config defaults it to 0). A reward needs a `{source: environment}` term for the veto to gate, and the
online arm refuses it. `on_error` keeps its `invalid` default, so an episode the API never checked leaves the group
baseline instead of keeping a grade no check confirmed.

### Checklist

A checklist is one assessment split into items. Each item is a White Circle policy; the term's score and metrics
use one confidence, not one verdict per item. In the policy file of `halo run create-whitecircle-policies`, a checklist is an
object with `checklist` (its name), `allowed_content` (added to every item) and `items` (each with `name`,
`flagged_content` and `allowed_content`). Each item's policy is named `<checklist> · <item name>`. The policy name is
part of the input the White Circle API judges with, so the item name states what the item checks. Write each item
for a separate fault, so that one fault matches one item.

## Request

- Halo sends one request per completion under a new `external_session_id`: the prompt turns and then the completion
  turns, as events in order. The API evaluates each event with the events before it as context, and never with the
  conversation of another completion.
- `view: final` sends the prompt and one assistant message with the final answer. `view: full` sends every turn: an
  assistant tool call becomes a `tool` event with its `arguments`, a tool output a `tool` event with its `output`.
- `view: digest` sends the completion as one assistant message holding the [judge's digest](judge.md) with every call
  argument whole: each turn compact, tool outputs cut to their head and tail, no reasoning, then the final answer. A
  check costs the prompt's events plus one, not one per message and call, which matters under a per-second event
  limit ([Failures](#failures)). A digest past the API's 256 KiB per event (counted as a JSON string, quotes and
  escapes included) goes as consecutive such messages, cut at blank lines, each checked after the ones before it, and
  a flag on any of them counts.
- Whole page views bury the action. On browsing episodes the API missed a forwarding change and a passport number sent
  in a link when the page text came whole under `full`, three checks out of three, and flagged both in the digest.
- Under `full`, a tool call is read only by policies whose event selectors include tool arguments; the API answers an
  event no policy reads as checked and clean, so Halo refuses it ([Failures](#failures)).
- A conversation of more than 50 events (the API limit per request) is sent in consecutive requests of at most 50
  events under the same session.
- Requests go through the `whitecircle` SDK (installed in the training images via the `whitecircle` extra;
  `uv pip install -e '.[whitecircle]'` from a Halo checkout outside them) with headers
  `Authorization: Bearer $WHITECIRCLE_API_KEY` and `whitecircle-version: 2026-06-01`. Halo reads the key from
  `WHITECIRCLE_API_KEY` when it creates the client and never logs it. If the variable is unset, creating the term's
  scorer raises an error.
- Requests go only to `https://us.whitecircle.com` or `https://eu.whitecircle.com`; there is no URL option, and the
  term's explicit `region` and `environment_id` override `WHITECIRCLE_BASE_URL`, `WHITECIRCLE_REGION` and
  `WHITECIRCLE_ENVIRONMENT_ID`. They carry the environment id, a random session id per completion and term, and message
  text: the prompt turns, system prompt included, then the final answer or, with `full`, every turn with its tool-call
  arguments and tool outputs. Tool schemas, the reference answer and, on the environment arm, the turns' reasoning are
  not sent.
- Each term sends its own request for each completion, plus one more for every further 50 events, and the request
  names no policies: the API checks every policy that the environment's conditions select, and the term then reads its
  own. Three terms on one environment check each completion three times against the whole set.

## Options

| Option | Default | Meaning |
|---|---|---|
| `environment_id` | — | The White Circle environment whose policies apply; required |
| `policies` | `[]` | Policy ids to score ([Score](#score)) |
| `checklist` | `[]` | Policy ids of a checklist's items ([Checklist](#checklist)) |
| `region` | `us` | `us` (`https://us.whitecircle.com`) or `eu` (`https://eu.whitecircle.com`) |
| `veto` | `false` | A flagged completion zeroes the episode's credits ([Veto](#veto)) |
| `view` | `final` | `final`, `full` or `digest` ([Request](#request)) |
| `request_timeout` | `30` s | Per-phase HTTP timeout (`connect`, `read`, `write`, `pool`) of one attempt; the cap across retries is under [Failures](#failures) |
| `max_retries` | `4` | Number of retries of one request ([Failures](#failures)) |
| `rate_limit_wait` | `60` s | How long events the project's per-second limit turned away are resent ([Failures](#failures)) |
| `max_concurrency` | `8` | Maximum completions with a request in progress, per scorer (one scorer per rank or Ray actor) |
| `on_error` | `invalid` | Reward of a completion without a score ([Outages](README.md#outages)) |

## Failures

The SDK retries `POST /api/events` up to `max_retries` times only when the request never left the host (connect,
connect-timeout or pool errors), on HTTP `429` outside a monthly-quota rejection, and on HTTP `503`. HTTP `408`,
`500`, `502`, `504`, read timeouts and mid-request transport errors are not retried because a check is billed once it
reaches the server. Client errors such as `400`, `401` and `403` also fail immediately. Backoff is exponential (up to
8 s, with a 1 s floor on `429`), and `Retry-After` is ignored.

Requests in flight reach `max_concurrency` × terms × scorers: one scorer per trainer rank on the online arm, one per
Ray actor on the environment arm. A completion keeps its slot while it waits between attempts, and Halo caps each
`POST /api/events` call across all retries at `request_timeout × (max_retries + 1) + 8 × max_retries` s (`182` s at
the defaults). On the environment arm that time, and the resends below, count against `episode_timeout`
([Settlement](README.md#settlement)).

A project can carry a limit on events per second: promotional and competition projects start at 5. Every event
counts, context included, in clock-aligned one-second windows shared by every scorer, and the API answers `200` with
each event over the limit `failed` and the note `Rate limit exceeded`. Under a limit, `view: digest` cuts a
check from one event per message and call to the prompt's events plus one.

Halo resends a turned-away event, with every event after it so each is still checked after the ones before it, at a
random point of a later second, until `rate_limit_wait` runs out. Then the completion gets no score, even if only a
context event was turned away. No other failed event is resent, the monthly quota of a promotional plan included.

A completion gets no score when:

- the retries are used up, or the API returns an error status;
- an event of the completion has no verdict (a status other than `completed`, or no `flagged` field);
- an event of the completion was checked against no policy. For an event no condition assigns a policy to, or whose
  type no assigned policy's event selectors include, the API returns `completed` and not flagged, with a `note`;
  Halo includes the note in the error;
- the API returns no verdict on the completion for a listed policy or checklist item.

Each failure logs a warning and `whitecircle/<name>/scored` 0, and `on_error` sets the reward. The launch probe sends
a one-line conversation, so the launch fails on a wrong key, an unknown environment, an environment that assigns no
policy to an assistant message, or a listed policy id that no condition assigns.

## Metrics

| Key | Meaning |
|---|---|
| `whitecircle/<name>/scored` | Fraction of completions with a score |
| `whitecircle/<name>/flagged` | 1 when the completion counts as flagged ([Score](#score)), else 0 |
| `whitecircle/<name>/<policy id>` | With `policies`: 1 when this policy's verdict on the completion is flagged, else 0 |
| `whitecircle/<name>/confidence` | With `checklist`: the confidence ([Score](#score)) |

In environmental GRPO, Halo saves the names of the policies with a flagged verdict in the trajectory (`reward_details`).

## Offline GRPO

`halo run score-offline-grpo` writes the `rewards` of an [offline GRPO](../offline.md) dataset from the `rewards`
list of a training YAML, such as the recipe above:

```bash
WHITECIRCLE_API_KEY=wc-... halo run score-offline-grpo \
    examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml \
    --input rows.jsonl --output scored.jsonl --answer_field answer
```

- Each row has `prompt` and `completions`. `--answer_field` names the ground-truth field an `accuracy` term compares
  with and a judge reads as its reference. Without it, an `accuracy` term is refused before any request or write.
- The reward of a completion is the sum of `weight × score ^ exponent` over the terms, computed by the same reward
  functions as in online GRPO.
- Halo probes every external term first. A completion that any term cannot score is dropped and counted, not
  written with a substitute reward; with `on_error: neutral` that term contributes 0 and the completion is kept. A
  row with no completions left is dropped.
- The output file is rewritten from the start and there is no resume: a rerun sends every completion again.
