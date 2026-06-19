---
description: "DEPRECATED — replaced by feature-engineer-idea and feature-engineer-impl. Do not invoke directly."
tools: [read]
user-invocable: false
---

> **This agent has been split into two separate agents:**
> - `feature-engineer-idea.agent.md` — proposes and documents feature ideas into `ideas/`
> - `feature-engineer-impl.agent.md` — implements the idea file as a `BaseGoldTransformation` class with retry logic
>
> The orchestrator now calls these two agents sequentially (Phase 1a → Phase 1b). Do not call this file directly.
