"""Serveur MCP minimal : expose la recherche documentaire (rag.py) comme un outil."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import rag

TEXTES_DIR = Path(__file__).resolve().parent / "textes"


def build_server():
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
        try:
            extraits = rag.rechercher(query, k=k)
        except Exception as exc:
            return CallToolResult(
                content=[TextContent(type="text", text=f"Recherche impossible : {exc}")]
            )
        lines = [
            f"[{e['titre']} — {e['article']} ({e['date']}), score {e['score']:.2f}] {e['texte']}"
            for e in extraits
        ]
        return CallToolResult(
            content=[TextContent(type="text", text="\n---\n".join(lines) or "Aucun resultat.")]
        )

    return Server(
        "assistant-juridique",
        version="1.0.0",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def preparer_index() -> None:
    """Construit l'index (rag.py) s'il est absent et que textes/ contient des PDF."""
    if rag.infos_index() is None and TEXTES_DIR.is_dir() and any(TEXTES_DIR.glob("*.pdf")):
        rag.construire_index(verbeux=False)


def main() -> None:
    """Point d'entree stdio du serveur MCP (a lancer a part)."""
    preparer_index()
    server = build_server()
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
