"""Run a Day 3 agent script on a Polaris compute node via Globus Compute.

Usage: uv run python activities/day_3/run_on_polaris.py 1_independent.py [--model ...]
Needs a one-time `alcf-ai auth login` on Polaris; the token is fetched there and never leaves Polaris.
"""
import shlex
import sys

from globus_compute_sdk import Executor

POLARIS_ENDPOINT = '9a947ba5-f537-4681-acf3-cc66485aadec'
POLARIS_CONFIG = {'account': 'ANL-FermiAgenticTraining', 'queue': 'R7909800'}


def run_agent_script(script: str, args: list[str]) -> str:
    import subprocess
    cmd = ' '.join(['uv run python', f'activities/day_3/{script}', *args])
    bash = r'''
export HTTP_PROXY=http://proxy.alcf.anl.gov:3128 HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY
export no_proxy="admin,polaris-adminvm-01,localhost,.polaris.alcf.anl.gov"
export PATH="$HOME/.local/bin:$PATH"
ANTHROPIC_AUTH_TOKEN="$(alcf-ai auth get-access-token)" || exit 3  # separate from export, or the failure is masked
export ANTHROPIC_AUTH_TOKEN
export ANTHROPIC_BASE_URL=https://inference-api.alcf.anl.gov/resource_server/tara/api
cd "$HOME/national-lab-agentic-training" && git pull -q --ff-only && uv sync -q
''' + cmd
    r = subprocess.run(['bash', '-c', bash], capture_output=True, text=True)
    return f'exit={r.returncode}\n--- stdout ---\n{r.stdout[-6000:]}\n--- stderr ---\n{r.stderr[-6000:]}'


if __name__ == '__main__':
    script, extra = sys.argv[1], [shlex.quote(a) for a in sys.argv[2:]]
    with Executor(endpoint_id=POLARIS_ENDPOINT, user_endpoint_config=POLARIS_CONFIG) as gce:
        print(f'running {script} on Polaris...')
        print(gce.submit(run_agent_script, script, extra).result())
