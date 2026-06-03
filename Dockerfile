# Thin overlay over the official LibreChat dev image. Adds tiered Bedrock prompt
# caching (1h system+tools, 5m rolling tail) by replacing six
# @librechat/agents dist files. No npm install — version-exact by construction.
#
# Base pinned by digest — the six patched files were authored byte-exact against
# @librechat/agents@3.2.01 inside this image. Re-extract + re-author if you bump it.
FROM registry.librechat.ai/danny-avila/librechat-dev-api@sha256:2f485a6c54d2676f122e54cf1c3b251b91aad88c6413661289c33bd7fcab0758

COPY agents/dist/ /app/node_modules/@librechat/agents/dist/
