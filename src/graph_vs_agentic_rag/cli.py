"""gva setup | ask | serve"""

import argparse
import asyncio

from graph_vs_agentic_rag import agent, config, data, extraction, llm, systems


def setup(args: argparse.Namespace) -> None:
    from graph_vs_agentic_rag.library import build

    print("Downloading the questions and passages (59 MB are read, 3 MB are kept) ...")
    data.download()
    passages = len(data.passages())
    if args.extract == "model":
        llm.confirm(args.yes, passages, *extraction.forecast(passages))
    print(f"  {passages:,} passages. Building the index and the graph ...")
    cost = build(args.extract)
    print(f"  index: {cost['index_seconds']} s, graph: {cost['graph_seconds']} s more")
    if cost["graph_failed"]:
        print(f"  {cost['graph_failed']} passages without usable facts keep the names by rules")


async def _ask(args: argparse.Namespace) -> None:
    from graph_vs_agentic_rag.library import library

    choose = agent.by_model() if args.model_plans else agent.by_rules
    async with systems.Systems(library()) as s:
        answer, trace, seconds = await systems.ask(s, args.system, args.question, choose)
        for step in trace.steps:
            print(f"{step['tool']}: {step['query']}  -> {step.get('error') or step['found'][:3]}")
        print(f"stopped: {trace.stopped}\n")
        for i in trace.passages:
            print(f"  {i}  {s.library.passage(i).title}")
    tokens = trace.tokens_in + trace.tokens_out
    print(f"\n{answer}\n")
    print(f"{config.LLM_MODEL} · {tokens:,} tokens · ${trace.usd:.4f} · {seconds:.1f} s")


def ask(args: argparse.Namespace) -> None:
    asyncio.run(_ask(args))


def serve(args: argparse.Namespace) -> None:
    from graph_vs_agentic_rag.library import library
    from graph_vs_agentic_rag.server import build_server

    build_server(library()).run("stdio")


def main() -> None:
    parser = argparse.ArgumentParser(prog="gva", description=__doc__)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("setup", help="download the data and build the index and the graph")
    p.add_argument("--extract", choices=["rules", "model"], default="rules")
    p.add_argument("--yes", action="store_true", help="start an extraction with a hosted model")
    p.set_defaults(run=setup)
    p = commands.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.add_argument("--system", choices=list(systems.SYSTEMS), default="agent-graph")
    p.add_argument("--model-plans", action="store_true", help="the model chooses the agent's steps")
    p.set_defaults(run=ask)
    p = commands.add_parser("serve", help="offer the search tools over MCP (stdio)")
    p.set_defaults(run=serve)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
