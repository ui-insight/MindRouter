# MindRouter Scheduler

## Overview

MindRouter implements a **Weighted Deficit Round Robin (WDRR)** scheduler with backend scoring to achieve fair resource allocation across users while maximizing cluster throughput.

## Goals

1. **Maximize token throughput** - Process as many tokens as possible
2. **Minimize token latency** - Keep response times low
3. **Allow bursting** - Single user can use full cluster when idle
4. **Fair rebalancing** - When others arrive, quickly rebalance
5. **Handle heterogeneity** - Different backends, GPUs, models

## Fair-Share Algorithm

### Share Weights

Each user belongs to a **group** that has a configurable `scheduler_weight` determining their share of resources. Groups are managed in the admin UI at `/admin/groups`.

| Group | Default Weight | Relative Share |
|-------|----------------|----------------|
| Student | 1 | 1x |
| Staff | 2 | 2x |
| Faculty | 3 | 3x |
| Admin | 10 | 10x |

Weights are stored per-group in the database (`groups.scheduler_weight`). Individual users can also have a `weight_override` set on their quota record, which takes precedence over the group weight.

### Deficit Counters

Each user maintains a **deficit counter** that tracks how much service they're owed:

- **Positive deficit**: User has waited, deserves more service
- **Negative deficit**: User has been served recently

When a job completes, the user's deficit is reduced by the token cost:

```python
deficit -= tokens_used
```

### Priority Calculation

Priority for each pending job is computed as:

```python
priority = (deficit + burst_credits) / weight * deprioritization_factor + wait_bonus
```

Where:
- `deficit`: Current deficit counter
- `burst_credits`: Accumulated credits from idle time
- `weight`: Group-based share weight (or per-user override)
- `deprioritization_factor`: Penalty for heavy users (0.1 to 1.0)
- `wait_bonus`: Small bonus for time spent waiting

### Burst Credits

When the cluster is idle, burst credits accumulate for all users:

```python
burst_credits += idle_seconds * credit_rate * weight
```

This allows a single user to consume the full cluster when no one else is waiting. When contention is detected (queue becomes non-empty), burst credits decay:

```python
burst_credits *= 0.5  # Decay when contention appears
```

### Heavy User Deprioritization

Users who consume more than 50% of recent cluster capacity get temporarily deprioritized:

```python
usage_fraction = user_recent_tokens / global_recent_tokens
if usage_fraction > 0.5:
    deprioritization_factor = max(0.1, 1.0 - (usage_fraction - 0.5) * 2)
```

## Backend Scoring

### Hard Constraints

Backends must pass all hard constraints to be considered:

1. **Model Available**: Backend has the requested model
2. **Modality Support**: Backend supports vision/embeddings if needed
3. **Structured Output**: Backend supports JSON mode if requested
4. **Capacity**: `current + queued < max_concurrent`
5. **Memory Fit**: Estimated VRAM ≤ available VRAM

### Soft Scores

Eligible backends are ranked by total score:

| Factor | Points | Description |
|--------|--------|-------------|
| Model Loaded | +100 | Model already in GPU memory |
| Low Utilization | +50 | GPU utilization < 50% |
| Low Latency | +40 | Low real-world latency (EMA) |
| Short Queue | +30 | Few pending requests |
| High Throughput | +20 | Recent tokens/second processed |
| Priority | +N×10 | Admin-configured preference |

### Backend Selection

The backend with the highest total score is selected:

```python
selected_backend = argmax(backends, key=lambda b: b.total_score)
```

### Cache-Aware Routing (Conversation Affinity)

Backend selection can take the prefix cache into account: a long conversation's next turn goes to the backend that already holds its prompt, so only the new tokens are prefilled. Off by default; the admin turns it on under Admin -> Settings -> Conversation Affinity (`app_config` key `scheduler.affinity`: `{"enabled": bool, "min_prompt_tokens": int, "max_skew": int}`, default 8000 tokens and 4 requests).

Each backend keeps the prompts it just processed in its prefix cache, so a conversation's next turn only needs its new messages processed on the backend that served the previous turn. Load-only scoring alternates an agent's turns between a model's backends, and every switch reprocesses the whole conversation: on gemma-4-31b (two backends, 130k-230k-token agent sessions) switched turns took a median 131 s against 19.5 s for turns that stayed, and each switch held up every other request on that backend.

With affinity on, for a chat request estimated at `min_prompt_tokens` or more (steps 2 and 3 only when two or more backends could take it):

1. **Fingerprint.** A keyed hash after each message, chained (hash *i* covers messages 1..*i*), seeded with the API key id and the model. Messages are taken in the order the backend sees them (the translators move system messages to the front), so a system message appended at the end, such as the Responses API web-search nudge, does not break the match. Identical prompts from two API keys never share routing; nothing reversible is stored.
2. **Look up.** The next turn's messages start with the previous request's, so one Redis `MGET` of its hashes, longest first, finds the backend that served the longest earlier part of the conversation.
3. **Prefer.** If that backend passed the hard constraints and has at most `max_skew` more requests in flight than the least busy eligible backend, it goes first. Otherwise the scores above decide.
4. **Remember.** The hash of the whole request -> the selected backend, for 20 to 30 minutes, in Redis (shared by every worker; a few time-bucketed hashes `mr:aff:<bucket>`, so the keyspace stays small for the admission counters' scan). When Redis is unavailable each worker uses its own memory. This also happens when only one backend could take the request (another down or restarting), so the conversation does not later go back to a backend that missed its newer turns.

Fair-share ordering between users is unchanged; affinity only chooses among backends. Retries exclude a failed backend as before, and the backend a failed-over turn lands on is remembered. Each routing decision logs `affinity` on `job_routed`: `hit` (remembered backend chosen), `busy` (it had too many extra requests in flight), `unavailable` (excluded, down or full) or `miss` (nothing remembered).

## Example Scenarios

### Scenario 1: Single User, Idle Cluster

```
Time 0: Student submits request
- Burst credits available
- Routed immediately to best backend
- Full cluster available for burst
```

### Scenario 2: Heavy User, Light User Arrives

```
Time 0: Faculty starts heavy load (many requests)
Time 5: Student submits single request
- Student has higher relative priority (less recent usage)
- Student request gets served quickly
- Faculty requests continue at lower priority
```

### Scenario 3: Multiple Users Competing

```
Faculty group (weight=3), Staff group (weight=2), Student group (weight=1) all active

Distribution over time approaches:
- Faculty group: 50% of resources (3/6)
- Staff group: 33% of resources (2/6)
- Student group: 17% of resources (1/6)
```

## Configuration

### Group Configuration (Preferred)

Weights are configured per-group in the admin UI at `/admin/groups`. Each group has a `scheduler_weight` field that controls fair-share allocation. Individual users can have a `weight_override` on their quota record.

### Environment Variables

```bash
# Deprecated weight env vars — still read as fallbacks when a user has
# no group or the group has no scheduler_weight set, but the admin UI
# group settings take precedence.
SCHEDULER_WEIGHT_STUDENT=1
SCHEDULER_WEIGHT_STAFF=2
SCHEDULER_WEIGHT_FACULTY=3
SCHEDULER_WEIGHT_ADMIN=10

# Fairness
SCHEDULER_FAIRNESS_WINDOW=300  # 5 minute rolling window
SCHEDULER_DEPRIORITIZE_THRESHOLD=0.5  # 50%

# Scoring
SCHEDULER_SCORE_MODEL_LOADED=100
SCHEDULER_SCORE_LOW_UTILIZATION=50
SCHEDULER_SCORE_LATENCY=40
SCHEDULER_SCORE_SHORT_QUEUE=30
SCHEDULER_SCORE_HIGH_THROUGHPUT=20
```

## Monitoring

### Queue Statistics

```json
{
  "queue": {
    "total": 5,
    "by_user": {"1": 3, "2": 2},
    "by_model": {"llama3.2": 4, "mistral": 1},
    "average_wait_seconds": 2.5
  },
  "fair_share": {
    "total_users": 2,
    "global_recent_tokens": 50000,
    "user_stats": [
      {"user_id": 1, "weight": 3, "deficit": -1000, "recent_tokens": 30000, "group": "faculty"},
      {"user_id": 2, "weight": 1, "deficit": 500, "recent_tokens": 20000, "group": "student"}
    ]
  }
}
```

### Scheduler Decision Records

Each routing decision is logged:

```json
{
  "request_id": "abc123",
  "selected_backend_id": 1,
  "candidate_backends": [1, 2, 3],
  "scores": {"1": 150, "2": 80, "3": 60},
  "user_deficit": -1000,
  "user_weight": 3,
  "user_group": "faculty",
  "user_recent_usage": 30000
}
```
