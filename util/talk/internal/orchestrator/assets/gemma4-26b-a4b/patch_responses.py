"""Forward per-request thinking limits for the pinned SGLang Responses API."""
from pathlib import Path

path = Path("/sgl-workspace/sglang/python/sglang/srt/entrypoints/openai/protocol.py")
source = path.read_text()
start = source.index("class ResponsesRequest(BaseModel):")
field = source.index("    chat_template_kwargs:", start)
method = source.index("    def to_sampling_params(", field)
target = source.index("        if self.top_k is not None:", method)
if "    custom_params:" not in source[start:method]:
    source = (
        source[:field]
        + "    custom_params: Optional[Dict[str, Any]] = None\n"
        + source[field:target]
        + '        if self.custom_params is not None and "thinking_budget" in self.custom_params:\n'
        + '            params["custom_params"] = {"thinking_budget": self.custom_params["thinking_budget"]}\n'
        + source[target:]
    )
    compile(source, str(path), "exec")
    path.write_text(source)
elif 'params["custom_params"]' not in source[method:target]:
    raise RuntimeError("Unexpected ResponsesRequest implementation")
