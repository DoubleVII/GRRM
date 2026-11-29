"""Native GPT-OSS calls and final JSON, without a visible reasoning envelope."""

from utils.search_post_edit_protocol import ProtocolError, TOOL_NAME, loads


def parse_turn(content, tool_calls=None):
    if tool_calls is not None and not isinstance(tool_calls, list):
        raise ProtocolError("invalid_tool_calls")
    if tool_calls:
        if len(tool_calls) != 1:
            raise ProtocolError("expected_one_batch_call")
        call = tool_calls[0]
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            raise ProtocolError("invalid_tool_call")
        function = call.get("function")
        if not isinstance(function, dict) or function.get("name") != TOOL_NAME:
            raise ProtocolError("unknown_tool")
        return "search", loads(function.get("arguments"))
    final = loads(content)
    if (not isinstance(final, dict) or set(final) != {"translation"}
            or not isinstance(final["translation"], str) or not final["translation"].strip()):
        raise ProtocolError("invalid_final_translation")
    return "finish", final["translation"]
