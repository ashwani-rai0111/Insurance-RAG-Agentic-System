from unittest.mock import patch

from app.agent.tools.structured_lookup import lookup_structured_data
from app.agent.tools.registry import AGENT_TOOLS, get_tool_map, run_tool


def test_agent_tools_registered():
    names = {tool.name for tool in AGENT_TOOLS}
    assert "search_knowledge_base" in names
    assert "lookup_structured_record" in names
    assert "analyze_query_with_hf" in names


def test_get_tool_map():
    tool_map = get_tool_map()
    assert len(tool_map) == 3


def test_lookup_structured_by_employee_id():
    result = lookup_structured_data("Tell me about EMP001")
    assert "EMP001" in result
    assert "Alice Johnson" in result


def test_lookup_structured_no_match():
    result = lookup_structured_data("random gibberish xyz")
    assert "No structured records matched" in result


@patch("app.agent.tools.hf_analysis._hf_zero_shot_classify")
def test_run_hf_tool(mock_classify):
    mock_classify.return_value = "Predicted topic: employee information (confidence 0.91)."
    result = run_tool("analyze_query_with_hf", {"query": "Who is Alice?"})
    assert "employee information" in result
