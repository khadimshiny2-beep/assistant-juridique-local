"""Serveur MCP minimal : expose la recherche documentaire comme un outil."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

from ingest import extract_chunks
from rag import Hit, RagIndex

TEXTES_DIR = Path(__file__).resolve().parent / "textes"


def build_server(index: RagIndex):
    """Construit un serveur MCP stdio (paquet 'mcp' >= 2)."""
    try:
        from mcp.server.lowlevel import Server  # type: ignore
        from mcp.types import (  # type: ignore
            CallToolRequestParams,
            CallToolResult,
            ListToolsResult,
            TextContent,
            Tool,
        )
    except Exception:  # pragma: no cover - 'mcp' non installe
        return None

    async def list_tools(_ctx, _params) -> ListToolsResult:
        return ListToolsResult(
            tools=[
                Tool(
                    name="search_documents",
                    description="Recherche des extraits pertinents dans les textes officiels indexés.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Question de l'utilisateur"},
                            "k": {"type": "integer", "description": "Nombre de resultats", "default": 5},
                        },
                        "required": ["query"],
                    },
                )
            ]
        )

    async def call_tool(_ctx, params: CallToolRequestParams) -> CallToolResult:
        if params.name != "search_documents":
            raise ValueError(f"Outil inconnu: {params.name}")
        arguments = params.arguments or {}
        query = arguments.get("query", "")
        k = int(arguments.get("k", 5))
        hits: List[Hit] = index.search(query, k=k)
        lines = []
        for h in hits:
            c = h.chunk
            lines.append(
                f"[source: {c.source}, page {c.page}, score {h.score:.2f}] {c.text}"
            )
        return CallToolResult(
            content=[TextContent(type="text", text="\n---\n".join(lines) or "Aucun resultat.")]
        )

    return Server(
        "assistant-juridique",
        version="1.0.0",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def _load_textes(index: RagIndex) -> int:
    """Indexe les PDF presents dans textes/ (s'il existe). Retourne le nombre de PDF lus."""
    if not TEXTES_DIR.is_dir():
        return 0
    count = 0
    for pdf in sorted(TEXTES_DIR.rglob("*.pdf")):
        try:
            index.add(extract_chunks(str(pdf), source=str(pdf.relative_to(TEXTES_DIR))))
            count += 1
        except Exception as exc:
            print(f"PDF ignore {pdf.name}: {exc}", file=sys.stderr)
    return count


def main() -> None:
    """Point d'entree stdio du serveur MCP (a lancer a part)."""
    index = RagIndex()
    _load_textes(index)
    server = build_server(index)
    if server is None:
        print("Le paquet 'mcp' (>= 2) est-il installe ? Le serveur MCP est indisponible.", file=sys.stderr)
        sys.exit(1)
    import asyncio

    from mcp.server.stdio import stdio_server  # type: ignore

    async def run():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    asyncio.run(run())


if __name__ == "__main__":
    main()
