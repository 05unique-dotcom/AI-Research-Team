# Coding round, module 2
import json

# ---- given (already in your repo) ----
TYPES = {"str": str, "int": int}


class ToolBox:
    def __init__(self, tools: dict, max_calls_per_agent: int = 8):
        self.tools = tools
        self.max_calls = max_calls_per_agent
        self.cache: dict[str, object] = {}
        self.calls: dict[str, int] = {}
        self.hits = 0

    def call(self, agent: str, name: str, args) -> dict:
        # 1. unknown tool
        if name not in self.tools:
            names = ", ".join(sorted(self.tools))
            return {"ok": False,
                    "error": "unknown tool '%s'; available: %s" % (name, names)}
        spec = self.tools[name]
        params = spec["params"]

        # 2. validate args
        if not isinstance(args, dict):
            return {"ok": False, "error": "args must be a dict of arguments"}
        for pname, ptype in params.items():
            optional = ptype.endswith("?")
            if pname not in args and not optional:
                return {"ok": False,
                        "error": "missing required argument '%s'" % pname}
        for aname in args:
            if aname not in params:
                return {"ok": False,
                        "error": "unexpected argument '%s'" % aname}
        for aname, value in args.items():
            base = params[aname].rstrip("?")
            expected = TYPES[base]
            ok = isinstance(value, expected)
            if base == "int" and isinstance(value, bool):
                ok = False
            if not ok:
                return {"ok": False,
                        "error": "argument '%s' must be %s, got %s"
                                 % (aname, base, type(value).__name__)}

        # 3. cache
        try:
            key = json.dumps([name, args], sort_keys=True, default=str)
        except Exception:
            key = repr((name, sorted(args.items(), key=lambda kv: kv[0])))
        if key in self.cache:
            self.hits += 1
            return {"ok": True, "result": self.cache[key], "cached": True}

        # 4. per-agent cap
        if self.calls.get(agent, 0) >= self.max_calls:
            return {"ok": False,
                    "error": "call limit reached (%d) for %s"
                             % (self.max_calls, agent)}

        # 5. real call
        self.calls[agent] = self.calls.get(agent, 0) + 1
        try:
            result = spec["fn"](**args)
        except Exception as exc:
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        self.cache[key] = result
        return {"ok": True, "result": result, "cached": False}