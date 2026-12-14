from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from academy.exchange import LocalExchangeFactory
from academy.handle import Handle
from academy.logging.recommended import recommended_logging
from academy.manager import Manager
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse
from starlette.responses import JSONResponse
from starlette.routing import Route
import uvicorn

from alcf_inference import configure_alcf_env
from alcf_inference import TOP_MODEL
from my_agent import NucAstroAgent
from my_agent import NucAstroManifest
from my_agent_langchain import NucAstroLangChainAgent
from my_coordinator import launch_coordinator

UI_PATH = Path(__file__).with_name('web_ui.html')

BACKENDS = {'claude': NucAstroAgent, 'langchain': NucAstroLangChainAgent}


@asynccontextmanager
async def lifespan(app: Starlette):
    """Start Academy Manager and launch the selected agent for the server lifetime."""
    backend = getattr(app.state, 'backend', 'claude')
    configure_alcf_env()
    model = getattr(app.state, 'model', None) or TOP_MODEL
    app.state.manifest = NucAstroManifest()
    app.state.ask_lock = asyncio.Lock()

    async with await Manager.from_exchange_factory(
        factory=LocalExchangeFactory(),
        log_config=recommended_logging(),
    ) as manager:
        if backend == 'coordinator':
            hdl = await launch_coordinator(manager, model)  # starts the 4 campaign workers first
        else:
            hdl = await manager.launch(BACKENDS[backend], kwargs={'model': model})
            await hdl.ready()
        # Bind the exchange client explicitly so request tasks outside lifespan can use the handle.
        app.state.agent = Handle(hdl.agent_id, exchange=hdl.exchange)
        yield


async def index(_request: Request) -> HTMLResponse:
    if not UI_PATH.exists():
        return HTMLResponse('<h1>web_ui.html not created yet</h1>', status_code=404)
    return HTMLResponse(UI_PATH.read_text(encoding='utf-8'))


async def get_campaigns(request: Request) -> JSONResponse:
    campaigns = request.app.state.manifest.list_campaigns()
    return JSONResponse({'campaigns': campaigns})


async def get_runs(request: Request) -> JSONResponse:
    campaign = request.query_params.get('campaign', '')
    rate_filter = request.query_params.get('rate_filter') or None
    status = request.query_params.get('status') or None
    try:
        limit = min(int(request.query_params.get('limit', '15')), 50)
        runs = await asyncio.to_thread(
            request.app.state.manifest.query_runs,
            campaign=campaign,
            rate_filter=rate_filter,
            status=status,
            limit=limit,
        )
        return JSONResponse({'runs': runs})
    except ValueError as exc:
        return JSONResponse({'error': str(exc)}, status_code=400)


async def post_ask(request: Request) -> JSONResponse:
    body = await request.json()
    question = str(body.get('question', '')).strip()
    if not question:
        return JSONResponse({'error': 'question is required'}, status_code=400)
    # One conversation per browser tab; the cap keeps a client-sent id bounded.
    thread_id = str(body.get('thread_id') or 'default')[:64]

    try:
        async with request.app.state.ask_lock:
            answer = await request.app.state.agent.ask(question, thread_id)
        return JSONResponse({'answer': answer})
    except Exception as exc:
        return JSONResponse({'error': str(exc)}, status_code=500)


def create_app(model: str | None = None, backend: str = 'claude') -> Starlette:
    app = Starlette(
        routes=[
            Route('/', index, methods=['GET']),
            Route('/api/campaigns', get_campaigns, methods=['GET']),
            Route('/api/runs', get_runs, methods=['GET']),
            Route('/api/ask', post_ask, methods=['POST']),
        ],
        lifespan=lifespan,
    )
    app.state.backend = backend
    app.state.model = model
    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--backend', choices=sorted([*BACKENDS, 'coordinator']), default='claude')
    parser.add_argument('--model', default=None)
    args = parser.parse_args()

    uvicorn.run(create_app(args.model, args.backend), host=args.host, port=args.port, loop='asyncio')
