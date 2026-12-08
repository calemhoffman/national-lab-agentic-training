"""Activity 1 (Day 3): estimate Pi on Polaris via Globus Compute."""
from globus_compute_sdk import Executor

POLARIS_ENDPOINT = '9a947ba5-f537-4681-acf3-cc66485aadec'
POLARIS_CONFIG = {
    'account': 'ANL-FermiAgenticTraining',
    'queue': 'R7909800',
}


def estimate_pi(n: int = 10_000_000) -> dict:
    """Monte Carlo: fraction of random points inside the unit quarter circle, times 4."""
    import random, socket  # imports inside: the function body is what runs remotely
    inside = sum(1 for _ in range(n) if random.random() ** 2 + random.random() ** 2 <= 1.0)
    return {'pi': 4 * inside / n, 'n': n, 'host': socket.gethostname()}


if __name__ == '__main__':
    with Executor(endpoint_id=POLARIS_ENDPOINT, user_endpoint_config=POLARIS_CONFIG) as gce:
        future = gce.submit(estimate_pi, 10_000_000)
        print('submitted, waiting for Polaris...')
        print(future.result())
