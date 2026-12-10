# Load ALCF inference settings into the current shell: `source alcf_env.sh`
# Stores no secret; fetches a fresh token each time (tokens expire after 48h).
# tara serves both API styles: OpenAI (.../api/v1) and Anthropic (.../api, /v1/messages).
# Models on offer: https://inference-api.alcf.anl.gov/resource_server/list-endpoints
# Note: the ANTHROPIC_* exports redirect any `claude` CLI started from this shell to ALCF.
_alcf_token="$(uvx alcf-tokens get-token inference)" || return 1  # separate from export, or the failure is masked
export OPENAI_BASE_URL=https://inference-api.alcf.anl.gov/resource_server/tara/api/v1
export OPENAI_API_KEY="$_alcf_token"
export ANTHROPIC_BASE_URL=https://inference-api.alcf.anl.gov/resource_server/tara/api
export ANTHROPIC_AUTH_TOKEN="$_alcf_token"
export ALCF_MODEL=nemotron-3-ultra
unset _alcf_token
