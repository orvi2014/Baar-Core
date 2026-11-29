"""Domain exceptions for BAAR orchestration."""


class BudgetExhausted(RuntimeError):
    """
    Raised by the kill-switch when remaining budget is too low for any call.
    Distinct from BudgetExceeded (per-call) — this means the session budget is
    permanently exhausted. Callers can catch this specifically without
    string-matching RuntimeError.
    """

    def __init__(self, message: str, remaining: float = 0.0, partial_result: "str | None" = None,
                 scope: "str | None" = None):
        if scope:
            message = f'{message} [limit "{scope}" reached]'
        super().__init__(message)
        self.remaining = remaining
        # The BudgetLimit that ran out (e.g. "user:alice"); None for the run's own budget.
        self.scope = scope
        # With WindDown: the final call's answer, so the run ends with a result.
        self.partial_result = partial_result


class TaskRejected(Exception):
    """
    Raised when value_fn estimates task value below the pre-flight cost estimate.
    The rejection is still recorded on the routing log (tier REJECT, $0 spend).
    """

    def __init__(
        self,
        message: str,
        *,
        estimated_value: float,
        estimated_cost_usd: float,
        task: str = "",
    ):
        super().__init__(message)
        self.estimated_value = estimated_value
        self.estimated_cost_usd = estimated_cost_usd
        self.task = task


class PolicyViolation(Exception):
    """
    Raised when a Policy Rule with action='block' matches before a call is made.
    Distinct from BudgetExhausted — this is a governance block, not a spend block.
    Zero network calls are made when this is raised.
    """

    def __init__(self, message: str, *, facts: dict = None):
        super().__init__(message)
        self.facts = facts or {}
