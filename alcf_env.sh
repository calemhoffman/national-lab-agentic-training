# Load ALCF inference settings into the current shell: `source alcf_env.sh`
# Stores no secret; fetches a fresh token each time (tokens expire after 48h).
export OPENAI_BASE_URL=https://inference-api.alcf.anl.gov/resource_server/minerva/api/v1
export OPENAI_API_KEY=$(uvx alcf-tokens get-token inference)
