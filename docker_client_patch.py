"""Adapt only the code inside the image. Windows source files stay unchanged."""
import ast
from pathlib import Path
p = Path("src/rag/ollama_client.py")
s = p.read_text(encoding="utf-8-sig")
tree = ast.parse(s)
lines = s.splitlines(keepends=True)
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=="base_url" for t in node.targets):
        lines.insert(node.end_lineno, " "*node.col_offset + 'self.base_url = __import__("os").getenv("OLLAMA_BASE_URL", self.base_url).rstrip("/")' + chr(10))
        break
else:
    raise RuntimeError("Expected self.base_url in OllamaClient. Check your client implementation.")
p.write_text("".join(lines), encoding="utf-8")
