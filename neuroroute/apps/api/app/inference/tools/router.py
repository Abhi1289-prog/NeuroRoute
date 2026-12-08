"""Controlled Tool Router with AST calculator, SSRF-protected HTTP, and isolated Python sandbox."""
import ast
import ipaddress
import json
import math
import operator
import re
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List
from urllib.parse import urlparse

import httpx

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_math(expr: str) -> float:
    node = ast.parse(expr.strip(), mode="eval")

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _ALLOWED_OPS:
            return _ALLOWED_OPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _ALLOWED_OPS:
            return _ALLOWED_OPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            fn = n.func.id
            args = [_eval(a) for a in n.args]
            if fn == "sqrt" and len(args) == 1:
                return math.sqrt(args[0])
            if fn == "abs" and len(args) == 1:
                return abs(args[0])
            if fn == "round" and len(args) in (1, 2):
                return round(args[0], int(args[1])) if len(args) == 2 else round(args[0])
        raise ValueError(f"Disallowed expression node: {type(n).__name__}")

    return _eval(node)


def is_safe_public_url(url: str) -> bool:
    """SSRF protection: allow only http/https to non-private, non-loopback, non-link-local IPs."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        host = parsed.hostname.lower()
        if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
            return False
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip_str = info[4][0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
            ):
                return False
        return True
    except Exception:
        return False


def run_isolated_python(code: str, timeout_seconds: float = 3.0) -> Dict[str, Any]:
    """Execute Python in an isolated subprocess (-I) with forbidden import/IO checks."""
    blocked = ("import os", "import subprocess", "import socket", "import sys", "__import__", "open(", "eval(", "exec(")
    lower = code.lower()
    for b in blocked:
        if b in lower:
            raise PermissionError(f"Blocked unsafe construct in sandbox code: '{b}'")

    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout[:2000],
        "stderr": proc.stderr[:1000],
    }


BUILTIN_TOOLS = [
    {
        "name": "calculator",
        "description": "Safe AST-based mathematical expression evaluator.",
        "tool_type": "builtin",
        "timeout_seconds": 2.0,
    },
    {
        "name": "python_sandbox",
        "description": "Isolated subprocess Python computation sandbox.",
        "tool_type": "sandbox",
        "timeout_seconds": 3.0,
    },
    {
        "name": "http_connector",
        "description": "SSRF-protected outbound HTTP GET connector.",
        "tool_type": "http",
        "timeout_seconds": 5.0,
    },
    {
        "name": "structured_data",
        "description": "JSON/numeric list aggregation and summary statistics.",
        "tool_type": "builtin",
        "timeout_seconds": 2.0,
    },
]


class ToolRouter:
    async def execute_tool(self, tool_name: str, prompt: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if tool_name == "calculator":
            m = re.search(r"([0-9\.\+\-\*/\(\)\s]{3,})", prompt)
            if not m:
                return {"tool": "calculator", "status": "skipped", "output": {}, "latency_ms": 0.0}
            expr = m.group(1).strip()
            try:
                val = safe_eval_math(expr)
                return {
                    "tool": "calculator",
                    "status": "completed",
                    "input": {"expression": expr},
                    "output": {"result": val},
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            except Exception as exc:
                return {
                    "tool": "calculator",
                    "status": "failed",
                    "input": {"expression": expr},
                    "output": {},
                    "error": str(exc),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        if tool_name == "structured_data":
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", prompt)]
            if not nums:
                return {"tool": "structured_data", "status": "skipped", "output": {}, "latency_ms": 0.0}
            return {
                "tool": "structured_data",
                "status": "completed",
                "input": {"count": len(nums)},
                "output": {
                    "count": len(nums),
                    "sum": round(sum(nums), 4),
                    "mean": round(sum(nums) / len(nums), 4),
                    "min": min(nums),
                    "max": max(nums),
                },
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if tool_name == "http_connector":
            m = re.search(r"(https?://[^\s]+)", prompt)
            if not m:
                return {"tool": "http_connector", "status": "skipped", "output": {}, "latency_ms": 0.0}
            url = m.group(1)
            if not is_safe_public_url(url):
                return {
                    "tool": "http_connector",
                    "status": "failed",
                    "input": {"url": url},
                    "output": {},
                    "error": "Blocked by SSRF protection policy (private/loopback/invalid URL).",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    r = await client.get(url)
                return {
                    "tool": "http_connector",
                    "status": "completed",
                    "input": {"url": url},
                    "output": {"status_code": r.status_code, "preview": r.text[:400]},
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            except Exception as exc:
                return {
                    "tool": "http_connector",
                    "status": "failed",
                    "input": {"url": url},
                    "output": {},
                    "error": str(exc),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        if tool_name == "python_sandbox":
            m = re.search(r"```python\s*(.*?)```", prompt, re.S)
            if not m:
                return {"tool": "python_sandbox", "status": "skipped", "output": {}, "latency_ms": 0.0}
            try:
                res = run_isolated_python(m.group(1))
                return {
                    "tool": "python_sandbox",
                    "status": "completed" if res["returncode"] == 0 else "failed",
                    "input": {"code_chars": len(m.group(1))},
                    "output": res,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            except Exception as exc:
                return {
                    "tool": "python_sandbox",
                    "status": "failed",
                    "output": {},
                    "error": str(exc),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        return {"tool": tool_name, "status": "failed", "error": f"Unknown tool '{tool_name}'", "latency_ms": 0.0}
