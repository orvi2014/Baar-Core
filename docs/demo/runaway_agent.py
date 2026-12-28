"""A runaway agent loop, stopped by Baar-Core before the call that would overspend.

Provider replies are simulated with litellm's mock_response so the demo needs no API key;
cost estimation, reservation and the refusal are Baar-Core's real code paths.
"""
import time

import litellm

REPLY = "Here is the next revision of the report. " * 60
_real_completion = litellm.completion


def _simulated_provider(**kwargs):
    """Fake reply, real token counts: usage is what the provider would have billed."""
    resp = _real_completion(**kwargs, mock_response=REPLY)
    prompt = litellm.token_counter(model=kwargs["model"], messages=kwargs["messages"])
    completion = litellm.token_counter(model=kwargs["model"], text=REPLY)
    resp.usage.prompt_tokens, resp.usage.completion_tokens = prompt, completion
    resp.usage.total_tokens = prompt + completion
    return resp


litellm.completion = _simulated_provider

from baar import BAARRouter, BudgetExhausted  # noqa: E402

router = BAARRouter(budget=0.05, small_model="gpt-4o", big_model="gpt-4o", use_llm_router=False)

for step in range(1, 1000):
    try:
        router.chat("Keep refining the report. " * 400)
    except BudgetExhausted as e:
        print(f"\nstep {step:3d}  BLOCKED before sending: {e}")
        print(f"spent ${router.spent:.4f} of ${router.budget:.2f}. The blocked call was never sent.")
        break
    print(f"step {step:3d}  sent    spent ${router.spent:.4f} / ${router.budget:.2f}")
    time.sleep(0.4)
