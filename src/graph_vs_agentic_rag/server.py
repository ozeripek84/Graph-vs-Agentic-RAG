"""The search tools as an MCP server. Any MCP client can use them: `uv run gva serve` (stdio)."""

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from graph_vs_agentic_rag.library import Library

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
SNIPPET = 160  # characters


class Hit(BaseModel):
    id: str
    title: str
    snippet: str


class Neighbour(BaseModel):
    id: str
    title: str
    shared_name: str
    sentence: str


class Text(BaseModel):
    id: str
    title: str
    text: str


def build_server(library: Library, graph: bool = True) -> MCPServer:
    """graph=False leaves the graph tool out: the agent with flat search only."""
    server = MCPServer(
        "graph-vs-agentic-rag",
        instructions="Search tools over a fixed collection of short encyclopedia passages.",
        log_level="WARNING",
    )

    @server.tool(annotations=READ_ONLY)
    def search(query: str, k: int = 5) -> list[Hit]:
        """Find passages by meaning and by words. Best first. Only reads, changes nothing."""
        hits = library.index.search(query, max(1, min(k, 20)))
        return [Hit(id=p.id, title=p.title, snippet=p.text[:SNIPPET]) for p in hits]

    @server.tool(annotations=READ_ONLY)
    def get_passage(id: str) -> Text:
        """The whole text of one passage. Only reads, changes nothing."""
        try:
            p = library.passage(id)
        except KeyError:
            raise ToolError(f"there is no passage {id!r}") from None
        return Text(id=p.id, title=p.title, text=p.text)

    if graph:

        @server.tool(annotations=READ_ONLY)
        def graph_neighbors(node: str, query: str, k: int = 5) -> list[Neighbour]:
            """Passages linked in the knowledge graph to a passage id or to a name, through a name
            that both contain, with the sentence that has it. Those closest to the query come
            first. Only reads, changes nothing.
            """
            linked = library.graph.neighbours(node, query, max(1, min(k, 20)))
            return [
                Neighbour(id=p.id, title=p.title, shared_name=name, sentence=sentence)
                for p, name, sentence in linked
            ]

    return server
