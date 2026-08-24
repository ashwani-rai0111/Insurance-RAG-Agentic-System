from langchain_core.tools import BaseTool

from app.agent.tools.hf_analysis import analyze_query_with_hf
from app.agent.tools.structured_lookup import lookup_structured_record
from app.agent.tools.vector_search import search_knowledge_base

AGENT_TOOLS: list[BaseTool] = [
    search_knowledge_base,
    lookup_structured_record,
    analyze_query_with_hf,
]


def get_tool_map() -> dict[str, BaseTool]:
    return {tool.name: tool for tool in AGENT_TOOLS}


def run_tool(name: str, args: dict) -> str:
    tool_map = get_tool_map()
    if name not in tool_map:
        raise ValueError(f"Unknown tool: {name}")
    return tool_map[name].invoke(args)
