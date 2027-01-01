# Tool design patterns for AI agents

Two agent tools for an invented online shop, `orders_search` and `orders_refund`, and the dispatcher that guards them. The code needs Python 3.10 or later and no packages. The tests need pytest.

Blog post: [Tool Design Patterns for Production AI Agents](https://genmind.ch/posts/Tool-Design-Patterns-for-Production-AI-Agents/)

```bash
python -m pytest
```

The orders and the payment provider are in-memory fakes. Before you use the patterns for real:

- Check who is asking. These tools trust the caller with every customer's orders, as an internal support desk might. An agent that talks to customers needs the customer's identity in `Context` and a check in both tools.
- Store approvals and refunds in a database, and hold a lock on the order from the limit check until the payment is recorded.
- Replace `validate` with a full JSON Schema library. Keep a full match on ids, because `$` in Python accepts a trailing newline.
