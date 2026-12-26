# Graph vs Agentic RAG

[![CI](https://github.com/ozeripek84/Graph-vs-Agentic-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/ozeripek84/Graph-vs-Agentic-RAG/actions/workflows/ci.yml)

Some questions need two or more facts that stand in different texts, and a single search often misses the second one. A knowledge graph can link the texts in advance, and an agent can simply search again: this repository measures, on the same questions, whether the graph is still worth building once you have the agent.

An independent portfolio project, not an employer's system or data.

## Purpose

- **The problem.** A knowledge graph takes work to build and to keep up to date. An agent takes extra steps at every question. Many teams have one of them and wonder whether they also need the other.
- **The data.** Public questions that join two, three or four facts from different texts, each with the passages that are needed for the answer.
- **The method.** Four ways to search the same passages, with the same number of places in the prompt and the same model. Controls break one part at a time to see whether it did the work.
- **What I learned.** For two facts, either repair is worth it. An agent that can already search again gained nothing measurable from the graph. And a model that is too small hides all differences between the searches.

[walkthrough.ipynb](walkthrough.ipynb) teaches the way there step by step: the measures by hand, which link of a chain gets lost, what belongs to the search and what to the model, and when a graph has paid for itself. `uv run --group notebook jupyter lab walkthrough.ipynb` opens it; no model is needed.

```mermaid
flowchart LR
    Q[Question] --> P[Plain RAG<br/>one search]
    Q --> G[GraphRAG<br/>one search over the graph]
    Q --> A[Agent<br/>searches again]
    Q --> B[Agent with graph<br/>searches again or follows links]
    A -. MCP .-> T[(search<br/>get_passage)]
    B -. MCP .-> U[(search<br/>get_passage<br/>graph_neighbors)]
    P & G & A & B --> E[8 passages] --> M[Same prompt,<br/>same model] --> R[Answer or<br/>not found]
```

## Results

**The model is small, on purpose.** Both models are small and run without a graphics card. With the same passages and the same prompt, the agent goes from 4.7% exact answers with `qwen2.5:0.5b` to 26.4% with `qwen3.5:4b`. I expect a strong hosted model to go further, but that was not measured. It would not repair everything: for questions that join three or four facts, the search is still the bottleneck.

In short: for questions that join two facts, GraphRAG and the agent both find clearly more of the needed passages than one plain search, and they are about equal. For three and four facts, neither is clearly better than plain RAG. Giving the graph to the agent as well adds nothing measurable. With a 4B model that reads the passages, the same picture shows in the answers.

150 questions from [MuSiQue](https://github.com/StonyBrookNLP/musique) that have an answer and 40 that have none, over one shared collection of 4,452 passages. All systems hand exactly 8 passages to the same prompt. The settings were fixed on 56 other questions before the test questions were run.

### Which passages are found

No language model is involved here: the agent follows fixed rules.

<!-- evidence:start -->
| Supporting passages found | All 150 questions | 2 hops (68) | 3 hops (50) | 4 hops (32) | Questions with all of them | Tool calls | Search time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain RAG, one search | **61%** | 67% | 61% | 49% | 39 of 150 | 1.0 | 8 ms |
| GraphRAG, one search | **65%** | 81% | 56% | 46% | 59 of 150 | 1.0 | 50 ms |
| Agent, search | **67%** | 80% | 59% | 52% | 58 of 150 | 3.6 | 39 ms |
| Agent, search and graph | **67%** | 80% | 59% | 52% | 56 of 150 | 3.6 | 38 ms |
<!-- evidence:end -->

<!-- differences:start -->
| Difference in points [95% interval] | All questions | 2 hops | 3 hops | 4 hops | All passages found by only one of them |
| --- | ---: | ---: | ---: | ---: | ---: |
| GraphRAG against plain RAG | +4.1 [-0.8, +9.2] | +14.0 [+5.9, +21.3] | -4.7 [-13.3, +4.0] | -3.1 [-10.9, +4.7] | 30 : 10, p = 0.002 |
| Agent against plain RAG | +6.2 [+3.1, +9.6] | +13.2 [+8.1, +18.4] | -1.3 [-6.0, +3.3] | +3.1 [-2.3, +8.6] | 23 : 4, p < 0.001 |
| Agent against GraphRAG | +2.1 [-2.2, +6.3] | -0.7 [-7.4, +5.9] | +3.3 [-4.0, +11.3] | +6.2 [-1.6, +14.1] | 11 : 12, p = 1.00 |
| Agent with graph against agent without | +0.0 [-0.8, +0.8] | +0.0 [+0.0, +0.0] | +0.0 [-2.0, +2.0] | +0.0 [-2.3, +2.3] | 0 : 2, p = 0.50 |

The graph tool changed the passages of the agent in 92 of 150 questions. It found more supporting passages in 2 of them and fewer in 2.
The agent without the graph stopped before its step limit in 24 questions, and in 10 of these a supporting passage was still missing.

Measured on: Apple M1 laptop, 8 GB. The 8-bit embedding model gives slightly different numbers on another kind of processor. On a GitHub machine (x64), 568 of 1,520 searches brought at least one other passage, but only 78 changed which supporting passages were found. The four systems found 60%, 66%, 67%, 67% there, in the order of the table.
<!-- differences:end -->

### When to use which

<!-- choice:start -->
| Situation | Take | Measured here |
| --- | --- | --- |
| Questions join two facts | GraphRAG or an agent; either is better than plain RAG | passages found: 81% and 80% against 67%; exact answers of the 4B model: 37% and 37% against 25% |
| Questions join three or four facts | No clear difference here, so the cheapest: plain RAG | 3 hops: plain 61%, graph 56%, agent 59% · 4 hops: plain 49%, graph 46%, agent 52% |
| You already have an agent that searches again | Leave the graph out | passages found: 67% against 67% without it; exact answers of the 4B model: 27% against 26% |
| The texts change often, or only a model can extract the facts | Agent | nothing to rebuild; a graph by the model costs 1.9 million tokens |
| A small model could plan the steps | Fixed rules for the steps: no worse, and cheaper | 4B model: 23% exact answers against 26% with rules, for 1.9 times the tokens; 0.5B model: 62% of the passages found against 67% |
<!-- choice:end -->

This holds for this collection, these questions and these simple versions of each method. It is not a general ranking.

### Answers

Two open models read the same passages with the same prompt: `qwen3.5:4b` on GitHub's free machines, without thinking, and `qwen2.5:0.5b` on a laptop. Both are small. Not measured: any strong hosted model. The command for it is ready, see [Bring your own model](#bring-your-own-model).

<!-- answers:start -->
| Exact answers in %, `qwen3.5:4b` | Mean of three runs (lowest–highest) | 2 hops | 3 hops | 4 hops | Against plain RAG [95% interval] | Word overlap (F1) | Made-up answers to questions without one |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain RAG, one search | 20.0 (19.3–20.7) | 24.5 | 24.0 | 4.2 |  | 26.6 (25.9–27.5) | 18 of 40 |
| GraphRAG, one search | 22.9 (21.3–24.0) | 36.8 | 13.3 | 8.3 | +2.9 [-3.1, +9.1] | 30.9 (28.7–32.3) | 16 of 40 |
| Agent, search | 26.4 (23.3–28.0) | 37.3 | 20.0 | 13.5 | +6.4 [+1.1, +11.8] | 33.9 (32.4–35.2) | 17 of 40 |
| Agent, search and graph | 27.3 (25.3–29.3) | 38.2 | 20.7 | 14.6 | +7.3 [+2.0, +12.9] | 35.1 (33.4–37.1) | 17 of 40 |
| Agent, search; the model plans | 23.3 (21.3–24.7) | 27.5 | 21.3 | 17.7 | +3.3 [-0.4, +7.3] | 30.6 (28.5–32.2) | 18 of 40 |
| Agent, search and graph; the model plans | 26.0 (22.0–29.3) | 33.8 | 24.7 | 11.5 | +6.0 [+1.3, +10.9] | 33.8 (30.1–36.4) | 18 of 40 |
| *All supporting passages given, no search needed* | 41.8 (37.3–44.7) | 40.7 | 45.3 | 38.5 | +21.8 [+15.1, +28.4] | 52.8 (51.2–53.7) | 16 of 40 |

With this model, better passages do become better answers. For two hops, GraphRAG gains +12.3 [+2.5, +22.5] points on plain RAG and the agent +12.7 [+5.4, +21.1]. Over all questions only agents are ahead by more than chance, and not each of them; for three hops, GraphRAG is rather behind: -10.7 [-21.3, +0.0].

Adding the graph to the agent that follows rules changes +0.9 [-0.9, +2.9] points. If the model plans the steps, the graph tool brings +2.7 [-1.1, +6.4] points, and +6.4 [+1.0, +12.7] for two hops. That is a hint, not a result: it is one of many comparisons, and overall the planning model is not better than the rules.

The last row shows what is left to gain: with all supporting passages in the prompt the model gets 45% right for three hops and 39% for four, where the best system reaches 25% and 18%. For long chains, the search is still the bottleneck.
<!-- answers:end -->

<!-- answers_small:start -->
| Exact answers in %, `qwen2.5:0.5b` | Mean of three runs (lowest–highest) | 2 hops | 3 hops | 4 hops | Against plain RAG [95% interval] | Word overlap (F1) | Made-up answers to questions without one |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain RAG, one search | 3.8 (2.0–5.3) | 4.9 | 2.7 | 3.1 |  | 8.0 (7.2–8.8) | 35 of 40 |
| GraphRAG, one search | 4.4 (4.0–4.7) | 3.9 | 4.0 | 6.2 | +0.7 [-2.2, +3.6] | 9.6 (9.1–10.0) | 33 of 40 |
| Agent, search | 4.7 (2.0–6.0) | 6.4 | 2.7 | 4.2 | +0.9 [-1.3, +3.3] | 9.7 (5.5–11.8) | 35 of 40 |
| Agent, search and graph | 5.6 (4.0–6.7) | 8.3 | 2.0 | 5.2 | +1.8 [-0.7, +4.4] | 10.3 (8.1–12.4) | 35 of 40 |
| Agent, search; the model plans | 3.6 (2.7–4.0) | 4.4 | 4.0 | 1.0 | -0.2 [-2.0, +1.6] | 7.9 (6.7–8.8) | 34 of 40 |
| Agent, search and graph; the model plans | 3.3 (0.7–5.3) | 4.4 | 4.0 | 0.0 | -0.4 [-2.4, +1.3] | 7.1 (5.7–8.6) | 34 of 40 |
| *All supporting passages given, no search needed* | 9.8 (9.3–10.7) | 10.3 | 6.7 | 13.5 | +6.0 [+2.7, +9.8] | 15.7 (15.0–16.2) | 35 of 40 |

With every supporting passage in the prompt, this model still gets only 9.8% exactly right (a row that was added after the test, to explain the low scores). None of the systems differs from plain RAG by more than chance, so this table does not rank them. The model did better on the development questions (13.6% with plain RAG, 22.7% with all supporting passages). The same code gave the same scores there again after the test, so the test questions are harder for it.
<!-- answers_small:end -->

### What it costs

<!-- cost:start -->
| Per question | Model calls, 4B | Model calls, 0.5B | Tokens, 4B | Tokens, 0.5B | Time, 4B | Time, 0.5B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain RAG, one search | 1.0 | 1.0 | 1,108 | 1,107 | 18.0 s | 1.3 s |
| GraphRAG, one search | 1.0 | 1.0 | 1,211 | 1,210 | 27.7 s | 1.7 s |
| Agent, search | 1.0 | 1.0 | 1,133 | 1,130 | 23.6 s | 1.5 s |
| Agent, search and graph | 1.0 | 1.0 | 1,138 | 1,133 | 16.6 s | 1.0 s |
| Agent, search; the model plans | 2.5 | 3.2 | 2,122 | 2,604 | 46.1 s | 3.4 s |
| Agent, search and graph; the model plans | 3.3 | 3.2 | 2,765 | 2,747 | 50.3 s | 3.9 s |

Measured with `qwen3.5:4b` on: GitHub Actions, ubuntu-24.04, 4 cores, 16 GB and `qwen2.5:0.5b` on: Apple M1 laptop, 8 GB. No system cost any money.
<!-- cost:end -->

Times are a rough guide: the model server answers faster when a prompt starts like the one before. The times of the 4B model leave out the search, which takes the milliseconds in the first table.

<!-- setup:start -->
| Built once | Time | Tokens | Size |
| --- | ---: | ---: | ---: |
| Flat index, needed by all | 108 s | 0 | 6.8 MB |
| Graph, names found by rules | 2 s | 0 | 0.9 MB |
| Graph, facts extracted by `qwen2.5:0.5b`, projected | 6.5 hours | 1.9 million | not built |

The last row is a sample of 100 passages scaled to 4,452. In 15 of the 100 the model did not return usable facts.
<!-- setup:end -->

When has the graph paid for itself? Its cost comes once, the cost of further searches comes with every question. All with `qwen2.5:0.5b` on the laptop:

<!-- payoff:start -->
| GraphRAG costs less than the agent | In time after | In tokens after |
| --- | ---: | ---: |
| Graph by rules, agent by rules | never | both use none |
| Graph by rules, agent planned by the model | 2 questions | at once |
| Graph by the model, agent by rules | never | never |
| Graph by the model, agent planned by the model | 13,690 questions | 1,346 questions |
<!-- payoff:end -->

### Controls

Each control breaks one part on purpose. If the score did not fall, that part was not doing the work.

<!-- controls:start -->
| Control | Before | After | Change in points | Against plain RAG |
| --- | ---: | ---: | ---: | ---: |
| GraphRAG: links of the graph shuffled | 65% | 46% | -18.9 [-22.4, -15.6] | -14.8 [-18.8, -10.9] |
| Agent with graph: links shuffled | 67% | 67% | -0.7 [-1.6, +0.1] | +5.6 [+2.3, +8.9] |
| Agent: its tools fail after the first search | 67% | 61% | -6.2 [-9.6, -3.1] | +0.0 [+0.0, +0.0] |
| Agent with graph: its tools fail | 67% | 61% | -6.2 [-9.4, -3.2] | +0.0 [+0.0, +0.0] |

If plain RAG gets the passages of another question, its exact answers fall from 20.0% to 0.0% with `qwen3.5:4b` and from 4.0% to 0.0% with `qwen2.5:0.5b`.
<!-- controls:end -->

## Run it

Needs [uv](https://docs.astral.sh/uv/) and, for the answers, [Ollama](https://ollama.com) with `ollama pull qwen2.5:0.5b`.

```bash
git clone https://github.com/ozeripek84/Graph-vs-Agentic-RAG.git && cd Graph-vs-Agentic-RAG && uv sync
uv run gva setup
uv run gva ask "On what date was the performer of Till dom ensamma born?" --system agent
```

`--system` takes `plain`, `graph`, `agent` or `agent-graph`. One command each repeats the measurements for all systems and controls:

```bash
uv run python evals/run.py retrieval     # passages found, about a minute, no language model
uv run python evals/run.py answers       # three runs, about 2.5 hours on a laptop; can be stopped and resumed
gh workflow run answers.yml -f split=test -f runs=3 -f parts=12   # the same with qwen3.5:4b on GitHub's machines
uv run python evals/readme_tables.py     # writes the tables above
```

### Use the tools from another MCP client

`uv run gva serve` offers the three tools over stdio. They only read, and their descriptions and annotations say so. For a client that takes a JSON configuration:

```json
{"mcpServers": {"passages": {"command": "uv", "args": ["--directory", "/path/to/Graph-vs-Agentic-RAG", "run", "gva", "serve"]}}}
```

### Bring your own model

No key is needed for the default. Copy `.env.example` to `.env` to change the model:

```bash
# any OpenAI-compatible endpoint
LLM_PROVIDER=openai
LLM_MODEL=<model name>
OPENAI_BASE_URL=https://<host>/v1
OPENAI_API_KEY=<key>
LLM_EFFORT=none   # only for a model that thinks before it answers

# or Anthropic
LLM_PROVIDER=anthropic
LLM_MODEL=claude-opus-5-6
ANTHROPIC_API_KEY=<key>
```

The tables above were measured with `qwen3.5:4b` and `qwen2.5:0.5b`. To measure another model, run `uv run python evals/run.py answers`: with a hosted model it prints an estimate of the cost and stops, and `--yes` starts it. Both provider paths are tested against a local stand-in server, not against the real services.

## Design decisions

**The same terms for all four.** Same passages, same 8 places in the prompt, same prompt, same model. A system that reads more would win for the wrong reason.

**The graph.** A passage and a name are linked if the passage contains the name, and the sentence that contains it is kept as the relation. Names are found by rules (capital letters and titles), so the graph costs seconds and no tokens. The one-shot search starts at the three passages closest to the question and spreads over the links with personalised PageRank in [networkx](https://networkx.org), the idea of [HippoRAG](https://arxiv.org/abs/2405.14831). `uv run gva setup --extract model` lets a language model extract subject, relation and object instead.

**The agent.** A plain loop without a framework: one first search, at most three follow-ups, no query twice, and a stop when every word of the question is explained by what was read. The rules ask for the names that a passage adds together with the words that are still open. A language model can choose the steps instead (`--model-plans`).

**MCP between agent and tools.** The agent has no other way to the passages than the [official Python package](https://github.com/modelcontextprotocol/python-sdk). The test suite starts the server as a separate program and calls every tool from a client.

**Flat search** joins BM25 and [bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5) vectors by rank and runs on the CPU.

## What did not work

- **The graph as a tool of the agent.** It often changed which passages the agent brought back, but hardly ever how many of the needed ones.
- **The graph for longer chains.** In one shot it found no more than plain RAG for three and four hops. A look at each link of the chain, taken after the test as an explanation and not as a second result ([walkthrough.ipynb](walkthrough.ipynb), section 5), shows the largest loss at the first link: compared with plain RAG, its passage is found in 70% instead of 88% of the questions with three hops, and in 59% instead of 84% with four. There are only eight places, and passages that come in over links take some of them. The last link is found less often with three hops (36% instead of 52%), but not with four (38% instead of 31%).
- **A small model as planner.** The 0.5B model mostly repeats the first query, and the loop stops it; an example in the prompt did not change that. The 4B model decides for itself when it has enough, but does not beat the rules either.
- **The stop rule.** "Every word of the question is explained" is cheap but too trusting: the words can stand in passages that have nothing to do with each other.
- **Reranking with a cross-encoder** helped a little on the development questions but took far longer than all other steps together, so it was left out.
- **More follow-ups, or following one chain in depth**, made no clear difference on the development questions.

## What two recent papers say

Both ask a similar question on a much larger scale, and I read both for this project. Their numbers are not comparable with the ones here: other texts, other models, other methods.

- [arXiv 2604.09666](https://arxiv.org/abs/2604.09666) compares plain and graph retrieval, each with and without agents. Its conclusion: searching in several steps makes up for part of the missing graph, but the graph keeps an advantage for multi-hop questions, while plain retrieval stays practical for general ones.
- [arXiv 2606.25656](https://arxiv.org/abs/2606.25656) uses a collection that comes with its own knowledge graph. There the agent with document search only was the best of the agents, and giving it a graph retriever did not help.

What is measured here points the same way as the second paper: an agent that can search again gained nothing measurable from the graph. The advantage of the graph in one shot that the first paper reports shows up here only for questions with two hops.

## Limits

- One collection of short encyclopedia passages with 190 test questions. Differences inside the intervals above may be chance.
- The questions were built by joining single facts, so they favour methods that follow names from text to text.
- Simple versions of both methods: rule-built names instead of a full entity and relation extraction with summaries, and no trained agent. The cost of a graph built by the model is projected from a sample, and the quality of such a graph was not measured.
- 32 questions have four hops, too few for a firm statement about them.
- Not measured: strong hosted models, large collections, agents trained with reinforcement learning, several users at once.

## Tools, data and licences

Python 3.12, [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk), networkx, SciPy, ONNX Runtime, Ollama, uv, pytest, ruff, GitHub Actions.

The questions and passages are from MuSiQue (Trivedi et al., [TACL 2022](https://arxiv.org/abs/2108.00573)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `gva setup` downloads them from an [unchanged copy](https://huggingface.co/datasets/bdsaglam/musique) and checks its hash; the repository itself holds only the ids of the questions in [evals/questions.json](evals/questions.json). The code is under the [MIT licence](LICENSE).
