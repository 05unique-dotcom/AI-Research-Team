# Coding round, module 5

# ---- given (already in your repo) ----
class BudgetExceeded(Exception):
    """Raised by Budget.check. `scope` is "total", "calls" or "agent"; `agent` names who asked."""

    def __init__(self, scope: str, agent: str):
        super().__init__(f"{scope} budget exceeded ({agent})")
        self.scope = scope
        self.agent = agent


class Budget:
    def __init__(self, total_tokens: int, per_role: dict | None = None, max_calls: int | None = None):
        self.total = total_tokens
        self.per_role = dict(per_role or {})
        self.max_calls = max_calls
        self.used: dict[str, int] = {}
        self.used_total = 0
        self.calls = 0

    def _cap(self, agent: str):
        role = agent.split(":", 1)[0]
        return self.per_role.get(role)

    def check(self, agent: str) -> None:
        if self.used_total >= self.total:
            raise BudgetExceeded("total", agent)
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExceeded("calls", agent)
        cap = self._cap(agent)
        if cap is not None and self.used.get(agent, 0) >= cap:
            raise BudgetExceeded("agent", agent)

    def charge(self, agent: str, tokens: int) -> None:
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise ValueError("tokens must be an int >= 0")
        self.used[agent] = self.used.get(agent, 0) + tokens
        self.used_total += tokens
        self.calls += 1

    def remaining(self, agent: str) -> int:
        left = self.total - self.used_total
        cap = self._cap(agent)
        if cap is not None:
            left = min(left, cap - self.used.get(agent, 0))
        return max(0, left)

    def summary(self) -> dict:
        return {
            "tokens": self.used_total,
            "calls": self.calls,
            "by_agent": {a: self.used[a] for a in sorted(self.used)},
        }