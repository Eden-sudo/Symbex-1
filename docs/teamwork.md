# Proposal: future SYMBEX learning resources and review workflow

This is a proposal for team discussion, not an adopted policy. The immediate priority is the current presentation;
the ideas below can be considered later. Existing [contribution rules](../CONTRIBUTING.md) remain in force until the
team agrees to change them.

## Optional skills for SYMBEX users

PR #39 proposed a roadmap and team skills. The intended direction is to eventually offer short, optional and auditable
recipes that help people learn and use SYMBEX: for example, train a model, reproduce a benchmark or investigate a
speed improvement. They should reference the existing scripts and evidence and explain limitations; they do not
replace understanding, tests or the freedom to use different tools. The team can decide whether to provide them,
where to host them and how to maintain them. A roadmap could document future work without making it an immediate
priority. Existing logbooks and PR descriptions can continue to record research.

This proposal does not require shared agent memory, agent configuration or coordination files, mandatory skills,
or a particular way of programming. Each contributor chooses their own local tools. It does not ask anyone to pause
work, and it does not resolve or require merging #39 as it stands.

Examples to learn from, not policies to copy blindly:

- [Hugging Face Skills](https://github.com/huggingface/skills) offers optional reusable skills for ML tasks in a
  separate repository, including training, datasets and evaluation.
- [Anthropic Skills](https://github.com/anthropics/skills) provides examples of task-specific skills for learning and
  experimentation. Their own documentation says to test them before relying on them for critical tasks.

## Review capacity without a fixed open-PR cap

We propose discussing an alternative to the current five-open-PR limit: a visible review queue with draft, ready and
blocked work, prioritized according to the team's actual review and CI capacity. More open PRs do not automatically
mean more available reviewers. Keep each change focused and manageable; do not bundle unrelated work into a giant PR.
The current limit remains in force until the team agrees otherwise.

A **commit** records a snapshot of changes; a branch can contain many commits. A **pull request** proposes merging a
branch into a base and can contain one or many commits. A **stack** divides dependent work into PRs, often targeting
each layer at the preceding branch so that its own changes are easier to review. A PR targeting `master` instead
includes unmerged ancestors in its diff. Stacks need an agreed merge order, appropriate tests and integration review.

Independent PRs may each target `master` and share an overview linking their exact revisions, purpose, dependencies,
reading order and tests. A reviewer or agent can reuse the overview and inspect changes since an earlier review,
reducing repeated context and potentially tokens. A summary is not a review: inspect each distinct diff, its
interactions and the integrated result; run the checks required by the actual change.

[PyTorch's contribution guide](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md#keep-pr-stacks-small)
documents stacked PRs and limits stack size because CI is shared. [Hugging Face Transformers' guide](https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md)
asks contributors to check existing work and verify tests. These projects have different resources and constraints;
neither example proves that every project should use the same PR limit or stack policy.
