"""Claude and Gemini API access with a request log and an optional per-run cost limit.

`client.GuardedClient` is the only code that calls the Claude API and `gemini.GeminiGuardedClient`
the only code that calls the Gemini API. Every request is reserved, sent and charged in a request
log (`costs.Ledger`) at prices from configs/llm_prices.yaml.
"""
