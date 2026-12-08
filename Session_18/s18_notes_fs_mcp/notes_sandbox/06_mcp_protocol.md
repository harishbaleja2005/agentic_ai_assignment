# Model Context Protocol (MCP)
MCP standardises how LLM hosts connect to external tools, resources, and prompt templates.
It uses JSON-RPC 2.0 messages over stdio pipes or Streamable HTTP endpoints.
Servers expose capabilities via initialize, tools/list, tools/call, and resources/read.
Strict sandboxing on filesystem and SQL servers protects host environments from traversal.
