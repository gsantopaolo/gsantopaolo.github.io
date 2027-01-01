---
title: "Tool Design Patterns for Production AI Agents"
description: "Seven patterns for tools that AI agents call in production: task-shaped tools, clear descriptions, strict inputs, small outputs, useful errors, idempotent writes, and approval in code. With tested Python."
date: "2027-01-01T08:00:00+01:00"
author: "gp"
layout: "post"
image: "/content/2027/01/tool-design.png"
categories: [AI Agents, Tool Design, API Integration, Production Engineering]
published: true
mermaid: true
---

On Friday evening you ask an agent to start a training run on eight GPUs. The cluster starts the job, but its answer gets lost and the call times out. The agent sees an error and tries again. Whether you find one job or two on Monday depends on how you built the tool, and no prompt will fix it afterwards.

This post continues the agent series. The earlier ones, on [ReAct](https://genmind.ch/posts/Building-ReAct-Agents-with-Microsoft-Agent-Framework-From-Theory-to-Production/), [Planning](https://genmind.ch/posts/Planning-Pattern-for-AI-Agents-Strategic-Reasoning-Before-Action/) and [multi-agent orchestration](https://genmind.ch/posts/Multi-Agent-Orchestration-Patterns-Building-Collaborative-AI-Teams/) covered how an agent decides what to do. This one covers the tools it calls. The code is plain Python with no dependencies, and the [full example with its tests](https://github.com/gsantopaolo/gsantopaolo.github.io/tree/main/examples/tool-design-patterns) is on GitHub.

## Bottom line first

| Pattern | Failure it prevents |
|---|---|
| 1. Shape tools around tasks | The agent picks the wrong tool, or needs five calls for one job |
| 2. Write the description as a prompt | The agent calls the right tool at the wrong time |
| 3. Refuse bad input early | Invented arguments reach your backend |
| 4. Return little, and say what you left out | Tool output fills the context window |
| 5. Write errors for the model | The agent repeats the same failing call |
| 6. Make writes idempotent | A retry starts, sends or books twice |
| 7. Enforce approval in code | The agent talks itself past a rule in the prompt |

If you only have time for two, start with 6 and 7, because getting those wrong can cost you money. Mistakes in the other five mostly cost accuracy and tokens.

## 1. Shape tools around tasks

The quickest way to give an agent tools is to expose every endpoint of an existing API. Anthropic calls this "a common error": "tools that merely wrap existing software functionality or API endpoints" [1]. Your REST API was designed for a developer who reads the docs once and then builds on it: a data layer that makes the calls, a business layer that combines them. That work is done once, and afterwards the code runs without anyone reading the docs again. An agent repeats it every time: on each request it reads all the definitions again, works out which calls to combine, and pays tokens for the reading and for every call.

The definitions alone can be expensive. Anthropic gives an example of five MCP servers with 58 tools that use about 55,000 tokens "before the conversation even starts" [2].

Two ways to bring that down:

- Merge operations that share their inputs. Renaming, tagging and archiving an experiment all need an experiment id and little else, so `experiments_rename`, `experiments_tag` and `experiments_archive` can become one `experiments_update` with an `action` parameter. Anthropic's docs recommend the same [3]. I would stop merging where the risk changes: starting a job spends GPU-hours, so `jobs_start` stays a separate tool.
- Load definitions on demand when the catalog is large. Say the agent can reach your cluster, your code repository, your ticket system and your chat. For "train the baseline again with another seed" it needs two tools out of perhaps a hundred. With tool search [2], it starts with one small search tool, looks for "start a training job", and loads only the definitions that match.

Prefix the names as well. `experiments_search` says what it searches, and it still makes sense when a second server brings its own `search`.

## 2. Write the description as a prompt

The description is the only documentation the model gets. Anthropic's docs call it "by far the most important factor in tool performance" and ask for at least three to four sentences [3].

This is the one for the search tool in the example:

```python
"description": (
    "Find the experiments of one project, newest first. Returns experiment_id, name, "
    "status and eval_loss for each. Use it to get the experiment_id that jobs_start "
    "needs. It does not search by metric or by date. The training config and the "
    "data paths are left out unless you pass response_format='detailed'."
),
```

It says what comes back, which tool needs the result, what the tool cannot do, and what it withholds. Keep the sentence about what it cannot do. Without it, the model may put "lowest loss" in the project field.

Name parameters after what they hold. `project_name` is better than `project`, and `max_hours` is better than `duration`, because 90 could be minutes or hours.

## 3. Refuse bad input early

A schema narrows what the model can send: an `enum` for a closed set, a `pattern` for an id, a `minimum` and `maximum` for a number, and `additionalProperties: false` for everything you did not think of.

```python
"experiment_id": {
    "type": "string",
    "pattern": r"^exp_[0-9]{4}$",
    "description": "Experiment id from experiments_search, e.g. exp_1001.",
},
"max_hours": {
    "type": "integer",
    "minimum": 1,
    "maximum": 72,
    "description": "The cluster stops the job after this many hours.",
},
```

Some model APIs can constrain the arguments to your schema. Turn that on, and validate on the server anyway. The MCP specification says servers MUST "validate all tool inputs" [4], and your tool may have callers that never went through that API.

One detail in Python: check with `re.fullmatch`. With `re.match`, the same pattern accepts `"exp_1001\n"`, because `$` also matches before a trailing newline.

Also decide what the model must never supply. The run id, the user's identity and the approval state come from your harness. If `approved` were a parameter, sooner or later the model would set it to `true`.

## 4. Return little, and say what you left out

Everything a tool returns stays in the context and is paid for again on each following turn. ([Your LLM Has Amnesia](https://genmind.ch/posts/Your-LLM-Has-Amnesia-A-Production-Guide-to-Memory-That-Actually-Works/) has the cost math.) So the default answer should be small, with a way to ask for more:

```python
page = matches[offset:offset + limit]
if response_format == "concise":
    keep = ("experiment_id", "name", "status", "eval_loss")
    page = [{k: e.get(k) for k in keep} for e in page]
return {"experiments": page, "total_matches": len(matches), "response_format": response_format}
```

With the two small experiments in the example, the detailed result is 832 bytes and the concise one is 277. Anthropic shows a similar ratio for a Slack thread: 206 tokens against 72 [1].

`total_matches` matters as much as the cut. If a tool returns five experiments out of forty without saying so, the agent will compare those five and report the best one as the best of the project.

## 5. Write errors for the model

MCP separates two kinds of failure. Protocol errors cover things like an unknown tool or a malformed request. Tool execution errors come back as a normal result with `isError: true`, and they "contain actionable feedback that language models can use to self-correct" [4]. If the model can do something about the failure, it belongs in the second group.

In the example, every expected error has a stable `reason` for your dashboards, a message, and a hint that names the next step:

```json
{
  "is_error": true,
  "content": {
    "reason": "experiment_not_found",
    "message": "No experiment exp_9999.",
    "hint": "Call experiments_search with the project name and use an experiment_id it returns."
  }
}
```

Unexpected exceptions get the opposite treatment. The stack trace goes to your log, and the model only learns that the tool failed and that it should stop. A raw traceback wastes tokens and can leak hostnames, queries or private data into a conversation.

Be careful with hints on anything that costs money. When a job does not fit in the project's quota, an obvious hint is "retry with 40 GPU-hours or less". An agent may follow it and start a shorter training run that nobody asked for. The example tells it to go back to the user.

## 6. Make writes idempotent

After a timeout on a write, like the training job in the introduction, the tool does not know whether the write happened, and it should say so. What makes the retry safe is an idempotency key: the service remembers the key and does not perform the same operation twice. Amazon EC2 works this way when you start instances with a client token: a retry with the same token and the same parameters in the same Region starts nothing new, and different parameters can return an error [5].

```mermaid
sequenceDiagram
    participant A as Agent
    participant T as jobs_start
    participant C as GPU cluster
    A->>T: train exp_1001
    T->>C: start with key K
    C-->>C: starts job_1, stores K
    C--xT: answer lost
    T-->>A: outcome_unknown, call again
    A->>T: train exp_1001
    T->>C: anything running for key K?
    C-->>T: yes, job_1
    T-->>A: already started, job_1
```

The harder part is choosing the key. A fresh key for each tool call does not help, because the model's retry is a new tool call. Asking the model for a key means trusting it to repeat the same string. The example derives the key from what the agent is trying to do:

```python
def action_key(ctx, name, args):
    """Same run, tool and arguments give the same key."""
    raw = json.dumps([ctx.run_id, name, args], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()
```

The drawback is that two equal jobs in the same run count as one, even when you want both. The result therefore carries `already_started: true` on a repeat, so the agent does not report two jobs. If you do want to train the same experiment twice, the seed is an argument, and a different seed gives a different key.

The replay check has to come before every other check. Otherwise a repeated call can run into a limit that later jobs used up, and the tool reports "not started" for a job that is running.

The key covers one run only. A new run that picks up the same request gets a new key, so use a durable request id if your runs can restart. Some services also forget old keys. Stripe's v1 API can remove them once they are at least 24 hours old [6], so an agent that resumes after a weekend needs its own record of what it has done.

## 7. Enforce approval in code

"Always ask before using more than 100 GPU-hours" in a system prompt is only an instruction, and a long conversation or an injected instruction can make the model ignore it. The check belongs in the tool:

```python
key = action_key(ctx, "jobs_start", args)
...
booked = ctx.cluster.gpu_hours_booked(project_name)
...
# Count earlier jobs too, so that splitting a large job does not avoid approval.
if booked + gpu_hours > APPROVAL_LIMIT_GPU_HOURS and key not in ctx.approved:
    return {"status": "needs_approval", "approval_id": key, "started": False}
```

The approval is tied to the same key, so a yes to eight GPUs for 24 hours on one experiment covers that job and nothing else. `ctx.approved` is filled by your approval screen, and no tool can write to it.

The `booked` part is there for split jobs. If the limit looked at one call at a time, an agent that needs approval for 170 GPU-hours could start one job of 90 and another of 80 without asking anyone.

`needs_approval` is a normal result here, because nothing went wrong. The agent can tell the user that a person has to confirm, and carry on with other work.

MCP lets a server mark a tool as destructive or read-only. Those annotations help a client decide what to show, but the specification says clients MUST treat them as untrusted unless the server is trusted [4]. For sandboxing and least privilege around the tools, see [Securing AI Agents with Zero Trust](https://genmind.ch/posts/Securing-AI-Agents-with-Zero-Trust-and-Sandboxing/).

## Put the guards in one place

If every tool does its own validation, error handling and logging, one of them will forget something. Send all calls through one dispatcher:

```mermaid
flowchart LR
    M[Model] --> D[Dispatcher]
    D --> V{Arguments valid?}
    V -->|no| E[Error with a hint]
    V -->|yes| H[Tool]
    H -->|expected failure| E
    H -->|crash| C[Trace to the log<br/>short error to the model]
    H -->|success| R[Result]
    E --> M
    C --> M
    R --> M
```

The dispatcher also writes one log line per call: tool, run id, outcome, duration and result size. It leaves the arguments out, because they can contain private data. Two numbers from that log are worth a chart. `outcome` by tool shows which description or schema confuses the model, and `result_bytes` shows which tool is filling the context.

## Test the tool, then test the model

Ordinary unit tests cover the tool. Start with the failures that cost the most:

```python
@pytest.mark.parametrize("error", [TimeoutError, ConnectionResetError])
def test_retry_after_lost_answer_starts_one_job(ctx, error):
    ctx.cluster.fail_after_starting = error
    assert start(ctx)["content"]["reason"] == "outcome_unknown"
    assert start(ctx)["content"]["status"] == "started"
    assert len(ctx.cluster.jobs) == 1
```

The example has 31 tests and they run in well under a second. They say nothing about whether a model will choose the right tool. For that you need an eval: real user requests, the real model, and a check on which tools it called with which arguments. Include requests where the right answer is to call nothing. Run it again whenever you edit a description, because a wording that wins one request can lose another.

## What the example leaves out

The example lets the caller use every project. If your users should not see each other's work, the user's identity has to come from the harness, and both tools have to check it.

Approvals and jobs live in memory, so a restart forgets them. In production they belong in a database, and the limit check and the start must happen under a lock, or two parallel calls can both pass. The GPU-hours never reset either; a real limit counts per day or per month. The small `validate` function covers only the schema keywords used here; use a full JSON Schema library. Rate limits and real network timeouts are missing too.

## Where to start on Monday

1. List your agent's tools and mark each one that starts, sends, books or deletes something.
2. For each marked tool, make the service time out after it has done the work, and let the agent retry. Count the results.
3. Look for rules that exist only in the system prompt, and move the ones that protect money or data into the tool.
4. Read your last 50 tool errors as if you were the model. Rewrite the ones that do not tell you what to do next.

## References

[1] Anthropic, "Writing effective tools for agents", September 2025. [anthropic.com/engineering/writing-tools-for-agents](https://www.anthropic.com/engineering/writing-tools-for-agents)

[2] Anthropic, "Introducing advanced tool use on the Claude Developer Platform", November 2025. [anthropic.com/engineering/advanced-tool-use](https://www.anthropic.com/engineering/advanced-tool-use)

[3] Anthropic, "Define tools", Claude documentation. [platform.claude.com/docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)

[4] Model Context Protocol, "Tools", specification 2025-11-25. [modelcontextprotocol.io/specification](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)

[5] AWS, "Ensuring idempotency in Amazon EC2 API requests", Amazon EC2 Developer Guide. [docs.aws.amazon.com/ec2](https://docs.aws.amazon.com/ec2/latest/devguide/ec2-api-idempotency.html)

[6] Stripe, "Idempotent requests", API reference. [docs.stripe.com/api/idempotent_requests](https://docs.stripe.com/api/idempotent_requests)
