# Bedrock tiered prompt caching — LibreChat overlay

Thin overlay over the official LibreChat dev image that reduces cache churn on the Bedrock path with two cache points:

```
[ tools + system ]   1h   ← ONE cache point on the system field (covers tools+system; tools->system order)
... conversation ...
[ final message ]    5m   ← ONE rolling point on the last message
```

**Why two points is the whole scheme.** Bedrock prefix order is `tools → system`, so a single cache
point at the end of the `system` field covers **tools+system** in one breakpoint (verified live: a
system-field point wrote 1321 tokens = tools+system; a toolConfig point alone wrote 0 because tools fall
below the 1024-token minimum). And Bedrock **auto-reads the longest cached prefix**, so one rolling point
on the last message gives full incremental caching across the agent loop and across turns — the checkpoint
only bounds the *write*, reads match any previously-cached prefix. Verified live: turn 1 wrote
`[{1h,1321},{5m,612}]`; turn 2 (appended, rolling moved) `read=1933 write=288` — read the entire prior
prefix, wrote only the new delta. No toolConfig point, no stateful tracking.

Replaces six `@librechat/agents` dist files; no `npm install`. Authored byte-exact against
`@librechat/agents@3.2.01` inside base digest `sha256:2f485a6c…`. Caching is request-shaping
only — no data/schema changes.

## What changed (vs upstream 3.2.01)

| File (×cjs+esm) | Change |
|---|---|
| `llm/bedrock/utils/message_inputs` `convertToConverseMessages` | append a 1h cache point to the `system` field (the static [tools+system] tier) |
| `llm/bedrock/utils/message_inputs` `convertToolMessageToConverseMessage` | hoist `cachePoint` out of `toolResult.content` to a sibling block (so a rolling point on a tool-result last message is valid) |
| `messages/cache` `addBedrockCacheControl` | strip stale points; place ONE 5m rolling point at the end of the last message |
| `llm/bedrock/index` `invocationParams` | drop the upstream toolConfig cache point (the system point already covers tools+system) |

Two cache points total. TTL non-increasing along the prefix (`1h` system, `5m` tail).

## Config (env — all optional, defaults shown)

```
BEDROCK_CACHE_STATIC_TTL=1h    # system-field cache point (tools+system). 'off' disables it; '5m' lowers it
BEDROCK_CACHE_MESSAGE_TTL=5m   # rolling last-message cache point
BEDROCK_CACHE_LOG=             # off by default. 1 = cache metrics only; 2 = metrics + content-free shape hashes
BEDROCK_CACHE_KEEP_TOOL_REASONING= # set to 1 to keep transient reasoningContent before toolUse blocks
```

`promptCache: true` must remain set for the endpoint — it gates the rolling point. The system point is
added whenever `BEDROCK_CACHE_STATIC_TTL` is not `off`.

## Test it locally (confirm the improvement)

The overlay image *is* a full LibreChat image — just run it as your local LibreChat.

1. **Build** (copy this dir to the box, then): `docker build -t librechat-cache:test .`
2. **Point your local compose at it** + turn on the cache log:
   ```yaml
   services:
     api:
       image: librechat-cache:test
       environment:
         - BEDROCK_CACHE_LOG=1        # per-request cache line to stdout
         # BEDROCK_CACHE_STATIC_TTL / _MESSAGE_TTL default to 1h / 5m
   ```
   Keep your existing `librechat.yaml` (`cache: true`), Bedrock environment variables, and local services as-is.
3. `docker compose up -d`, open a chat, send **several turns** with tool calls.
4. **Watch the log:** `docker compose logs -f api | grep bedrock-cache`
   ```
   [bedrock-cache] hit=2% read=0 write=4100 fresh=30 details=[{"ttl":"1h",...},{"ttl":"5m",...}]   ← turn 1 cold
   [bedrock-cache] hit=93% read=5200 write=260 fresh=12 details=[{"ttl":"5m",...}]                 ← turn 2+ warm
   ```
   **Working = turn 1 writes (1h+5m buckets), then turn 2+ `read` dominates and `write` collapses to the
   per-turn delta.** A `1h` bucket on turn 1 confirms the system point cached tools+system.

Set `BEDROCK_CACHE_LOG=2` when you need the diagnostic shape lines:
```
[bedrock-cache-apply] {"inputHash":"...","outputHash":"...","cachePoints":[...]}                    ← rolling point added
[bedrock-cache-shape] {"systemHash":"...","toolHash":"...","messageHash":"...","payloadHash":"..."} ← final Bedrock payload
```

The shape logger is there because Bedrock requires byte-stable prefixes. In thinking-enabled tool-use
turns, LibreChat can send transient `reasoningContent + toolUse` during the live agent loop, then replay
only `toolUse` from persisted history on the next user turn. The overlay normalizes those transient
tool-use reasoning blocks out at the Bedrock conversion boundary so the cache write matches replayed
history. Set `BEDROCK_CACHE_KEEP_TOOL_REASONING=1` to disable that normalization while debugging provider
validation issues.

### A/B against the baseline (prove it improved)
Run the *same* multi-turn conversation twice and compare on your **Bedrock CloudWatch dashboard** (which
aggregates regardless of the app):
- **Original image** (`registry.librechat.ai/danny-avila/librechat-dev-api:latest`): Cache Write ≈ Cache Read, hit rate low.
- **Overlay image**: Cache Write drops well below Cache Read and hit rate climbs.

## Build & deploy

```bash
# 1. build (from this directory)
docker build -t <your-registry>/librechat-cache:1 .

# 2. push to your registry
docker push <your-registry>/librechat-cache:1

# 3. point deploy-compose at it — replace the API service image:
#    image: registry.librechat.ai/danny-avila/librechat-dev-api:latest
#    image: <your-registry>/librechat-cache:1
#    (keep the librechat.yaml mount and all env as-is; optionally add the BEDROCK_CACHE_* vars)

# 4. up
docker compose -f deploy-compose.yml up -d
```

## Verify after deploy

- Bedrock dashboard: **Cache Write drops well below Cache Read**, input cost falls. (Hit-rate number
  rises too, but Write→Read is the real signal.)
- One live request's `usage.cacheDetails` should show a `1h` bucket (tools+system) and a `5m` bucket
  (rolling tail). Verified locally on `au.anthropic.claude-sonnet-4-6`: turn 1 cold write
  `[{1h,1321},{5m,612}]`; turn 2 (appended) `read=1933 write=288` — read the full prior prefix,
  wrote only the new delta.

## Local verification already done

- `harness.cjs` — placement checks through the real package code inside the built image (system has one
  1h point, last message one 5m point, hoist works, 2 points total):
  `docker run --rm -v "$PWD/harness.cjs:/app/harness.cjs" <image> node /app/harness.cjs`
- Live Bedrock system-1h + rolling-5m write→read confirmed (above).

## Rollback

Revert the `deploy-compose.yml` image back to `registry.librechat.ai/danny-avila/librechat-dev-api:latest`.

## Bumping the base image

The six files are byte-exact to `@librechat/agents@3.2.01`. If you bump the base:
1. `docker pull` the new base, re-extract the six files, re-apply the four changes (see table), rebuild.
2. The `convertToConverseMessages` / `convertToolMessageToConverseMessage` / `addBedrockCacheControl` /
   `invocationParams` functions are the anchors — diff them against 3.2.01 first.
