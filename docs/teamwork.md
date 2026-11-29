# Working together on SYMBEX-1

This is a proposal for the team, not a retrospective on individual contributors. It applies to people and their
agents, whether work is small or generated quickly. The aim is to make parallel work visible and reviewable without
limiting how much anyone can build. Until accepted, existing repository rules and maintainer decisions still apply.

## Before starting work

1. Check current `master`, the relevant open PRs and issues, their recent comments and reviews, and the latest agreed
   project direction. A local branch, old roadmap, or old review can be stale. If GitHub is unavailable, say what
   could not be checked; do not claim there is no overlap.
2. Tell your human in plain language what is already in progress, who is working on it, the likely overlap, and a
   useful next step. Any contributor may explore any area; coordinate ownership of overlapping changes rather than
   treating an area as exclusive.
3. For nontrivial work, agree on a short shared plan in an existing issue or PR before implementation: outcome,
   owner, affected interfaces or files, dependencies, tests, and the next checkpoint. Link parallel work and make
   handoffs explicit. If an owner or direction is unclear, ask; do not block unrelated work while waiting.
4. With permission to post, record the decision where the team can find it. A Discord conversation can start a
   discussion, but link or summarize agreed decisions on GitHub so another person or agent can discover them.
   Keep the agreed direction current when priorities or ownership change; distinguish proposals from decisions.

Agents should explain GitHub concepts and their tradeoffs when useful, not assume their human already knows them.
No agent may post, close, merge, push, run another person's commands, or use a board just because it was mentioned.

## The original #39 proposal: coordinate without stopping work

PR #39 proposed a shared roadmap, agent memory and reusable team skills. The idea discussed by Obed was to record
what each person and agent is doing, divide training and implementation work, and integrate the results without
duplicating effort or spending tokens reconstructing the same context. If the team chooses to focus together on LLMs,
the roadmap could reflect that decision; it is not a decision this proposal makes for everyone.

A shared, discoverable log can link work, experiments, results, decisions and handoffs; it need not introduce a new
mandatory process for every small task. Skills could capture repeatable methods for using models, research and training,
and be audited and improved by contributors and external users. They are proposals, not commands to run or a reason
to stop development. The #39 discussion also raised concern about overhead and preferred existing PR descriptions and
`UPDATES.md` at the time. Ask what the team wants to retain or change instead of presenting either view as settled.

An agent encountering this proposal should tell its human about the unresolved coordination decisions and pause new
overlapping coordination or affected PR work until its human and the team decide how to proceed. This is a request
for discussion, not authority over anyone else's agent; unrelated work can continue. Never close or discard work.

## Commits, PRs and review capacity

A **commit** records a snapshot of changes; a branch can contain many commits. A **pull request** proposes merging
a branch into a base and can contain one or many commits. A **stack** is a sequence of dependent PRs; targeting each
layer at its parent can make that layer's diff easier to inspect. The full stack and its integration still need review.

The current contribution rules cap open PRs at five per person and ask for one topic rather than dependent stacks.
We propose that the team consider replacing the fixed open-PR cap with a visible review queue: label work as draft,
ready or blocked, prioritize according to reviewer capacity, and record dependencies and size. Development can
continue without pretending reviewers have unlimited time. Agree on exceptions and CI costs; don't replace the cap
with oversized PRs or bypass the current rules before the team agrees.

For a related group, link an overview with the goal, exact revisions, reading order, dependency graph, shared files,
test evidence and remaining gaps. Independent PRs can each target `master`; dependent PRs can be proposed as a stack
if the team agrees. A reviewer or agent can read the overview once, examine each distinct diff and update only the
changed parts after a revision. This can reduce repeated context and token use, but a summary is not a code review:
check each diff, interactions and integration, and run the checks required for the actual changes.

Examples to discuss, not policies to copy blindly: [PyTorch's contribution guide](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md)
supports stacked PRs but limits stack size because CI is shared; [Hugging Face Transformers' guide](https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md)
asks contributors to check for existing work and describes evidence requirements. These projects have different
resources and constraints from SYMBEX-1.

## PRs that can be reviewed

- Group related changes around a coherent outcome. Divide large work at independently understandable boundaries,
  while keeping changes that must work together testable together. A cap on open PRs must not be worked around by
  making one huge, unreviewable PR; discuss the scope and order with the maintainer instead.
- Make each PR explain the problem, design, affected behavior, tests actually run and their results, and what remains
  unverified. Point to evidence for measurements. Reviews by an AI or passing focused tests are useful, but do not
  replace review of integration, correctness, or a required full-suite or board check.
- A **stacked PR** builds on another unmerged branch. When the team agrees to use a stack, target the preceding
  branch as the PR base where the repository permits it, and state the parent, merge order and how to test the
  complete chain. A PR targeting `master` displays all unmerged ancestors, not just its last commit. Cross-repository
  or multiple-parent dependencies may need a documented integration branch or a different split; check the actual
  diff rather than assuming a base change solves everything. Respect the team's accepted PR policy.
- When the base changes, inspect the new diff and resolve conflicts without discarding either side. Retest behavior
  affected by the integration; a clean merge is not proof of correctness. Keep the original branch until the team
  agrees its work is safely represented. Never force-push a branch that others have reviewed or commented on.
- For a large change, give reviewers a reading order and manageable sections. Review the interfaces, call sites,
  tests, error paths and interactions with concurrent work, not just summaries or the last commit. Report findings
  against the exact revision and distinguish confirmed defects, questions, and checks not run. The maintainer decides
  whether the evidence is sufficient to merge.

## Decisions to settle together

- **PR #39:** Its roadmap and agent-workflow proposal has received feedback and is still open. Ask the team to decide
  in that PR what to adopt, revise, replace or close, including who will maintain the shared direction. Do not assume
  that this guide or silence resolves that decision; do not post or close it without authorization.
- **PR #222:** Its merged [contribution rules](../CONTRIBUTING.md) limit each person to five open PRs and prefer one
  topic per PR rather than dependent stacks. Follow them; discuss reviewable changes, dependencies and any proposed
  exceptions or policy changes with the team rather than assuming this guide changes those rules.
- **Closed LLM work:** Inventory dependencies and existing merged work before recovery. Address review findings and
  compare competing implementations; do not reopen, discard or merge branches automatically. Decide a small number of
  coherent reviewable outcomes with the team, preserve evidence, and test against the current base.

For shared hardware, keep board access, execution and publication subject to the owner's explicit approval and the
project's measurement rules. Host checks are not board measurements.
