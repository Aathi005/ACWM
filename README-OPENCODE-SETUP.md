# ACWM OpenCode multi-agent starter

This starter adds project instructions and specialist agent profiles to the existing ACWM repository.

## Files

- `AGENTS.md` — shared project-wide rules.
- `.opencode/agents/acwm-orchestrator.md` — primary team lead.
- `.opencode/agents/backend.md` — backend/API specialist.
- `.opencode/agents/database.md` — persistence/vector-store specialist.
- `.opencode/agents/retrieval.md` — ACWM algorithm specialist.
- `.opencode/agents/frontend.md` — UI specialist.
- `.opencode/agents/evaluation.md` — benchmarks and metrics specialist.
- `.opencode/agents/tester.md` — automated testing specialist.
- `.opencode/agents/reviewer.md` — read-only reviewer.
- `opencode.jsonc` — selects the ACWM orchestrator as the default primary agent.

## Install into the existing project

1. Close or pause any active coding session that is editing the repository.
2. Extract/copy the contents of this starter into the root of:
   `D:\\.antigravity\\ACWM`
3. Preserve existing files. If `AGENTS.md`, `opencode.jsonc`, or `.opencode` already exists, compare and merge instead of blindly overwriting.
4. Open OpenCode with the ACWM folder as its workspace.
5. Start a new session so project instructions and agent definitions are discovered.
6. Check that `acwm-orchestrator` is available as a primary agent. The specialist profiles should be available as subagents.
7. First ask for an audit only. Do not ask it to edit all modules immediately.

## First prompt

Use the following as the first message:

> Read the root AGENTS.md and inspect the entire existing ACWM repository, research paper/design materials, Git status, dependencies, and tests. Do not edit any files yet. Report the current implementation state, missing or incomplete modules, risks, and a staged plan. Identify which specialist subagents you would delegate to and define non-overlapping file ownership and shared interfaces. Wait for my approval before implementation.

## How to ask the orchestrator to delegate

After reviewing and approving its plan, ask:

> Proceed with Stage 1 only. Delegate independent tasks to the relevant specialist subagents. Define interfaces first, avoid simultaneous edits to the same files, collect each agent's report, integrate the changes, and run the relevant tests. Do not commit or push.

## Important notes

- `AGENTS.md` provides shared instructions; it does not itself create agents.
- The Markdown files under `.opencode/agents/` define reusable OpenCode agents.
- `opencode.jsonc` selects the primary orchestrator.
- Subagents do not guarantee that every task runs simultaneously; the primary agent decides when and how to delegate.
- The main agent and subagents use the configured/selected model and provider. Multi-agent work can consume more model usage.
- Review agent permissions and available OpenCode features against the installed OpenCode version.
- Never permit an agent to fabricate research results or push to GitHub without approval.
