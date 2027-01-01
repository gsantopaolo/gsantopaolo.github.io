# Tool design patterns for AI agents

Two agent tools for an invented machine learning team, `configs_search` and `jobs_start`, and the dispatcher that guards them. The code needs Python 3.10 or later and no packages. The tests need pytest.

Blog post: [Tool Design Patterns for Production AI Agents](https://genmind.ch/posts/Tool-Design-Patterns-for-Production-AI-Agents/)

```bash
python -m pytest
```

The training configs and the GPU cluster are in-memory fakes. Before you use the patterns for real:

- Check who is asking. These tools let the caller use every project. If your users should not see each other's work, put the user's identity in `Context` and check it in both tools.
- Store approvals and jobs in a database, and hold a lock on the project from the limit check until the job is recorded.
- Count GPU-hours per day or per month. The example never resets them.
- Replace `validate` with a full JSON Schema library. Keep a full match on ids, because `$` in Python accepts a trailing newline. Convert whole numbers such as `4.0` to `4` before the key is built: JSON Schema accepts both as integers, and they would give two keys.
