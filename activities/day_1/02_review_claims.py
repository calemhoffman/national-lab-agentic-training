import argparse
import os
import asyncio

from openai import AsyncOpenAI

review_prompt = \
'''
You are an expert academic computer scientist reviewing a vision piece for a journal.
Given the text of this paper, extract the claims and arguments to produce a concise summary. 
Then review the paper, producing a score with 1 being strong reject and 6 being strong accept.
Avoid borderline score 3. Conclude in the last line `Score: <1-6>`
"{text}"
'''

metareview_prompt = \
'''
Evaluate each of the reviews for accuracy, logical coherency, fairness and scholarly depth. Produce a
quality score for each of the reviews.

Reviews:
{reviews}
'''

score_prompt = \
'''
Unify the review scores and the quality scores to produce a final score for the paper. 
Produce a score with 1 being strong reject and 6 being strong accept.
Conclude in the last line `Score: <1-6>`

Reviews:
{reviews}

Quality scores:
{metareview}
'''


async def self_consistency(model: str, paper: str, n: int = 4):
    with open(paper) as fp:
        text = fp.read()
    client = AsyncOpenAI()

    # TODO: Call the review prompt on the paper. Use async to parallelize the calls.
    review_futures = ...
    reviews = await asyncio.gather(*review_futures)

    # TODO: Use a majority vote or average to unify the scores


async def tree_of_thought(model: str, paper: str, n: int = 4):
    with open(paper) as fp:
        text = fp.read()
    client = AsyncOpenAI()

    # TODO: Call the review prompt on the paper. Use async to parallelize the calls.
    review_futures = ...
    reviews = await asyncio.gather(*review_futures)

    # TODO: Call model with the metareview prompt

    # TODO: Call the model with the score prompt to produce a score


STRATEGIES = {
    'self-consistency': self_consistency,
    'tree-of-thought': tree_of_thought,
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--model', default=os.environ.get('ALCF_MODEL', 'nemotron-3-ultra'))
    parser.add_argument('-p', '--paper', default='agency_as_paradigm.tex')
    parser.add_argument('-n', '--reps', type=int, default=4)
    parser.add_argument(
        '-s', '--strategy',
        choices=STRATEGIES.keys(),
        default='self-consistency',
        help='Reasoning pattern used to review the paper',
    )
    ops = parser.parse_args()

    strategy = STRATEGIES[ops.strategy]
    asyncio.run(strategy(ops.model, ops.paper, ops.reps))