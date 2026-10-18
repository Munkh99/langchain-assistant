---
name: skill-creator
description: >
  Capture a confirmed analysis as a reusable skill, or improve an existing one.
  Use when an analyst has validated an answer that was discovered live and it is
  worth making repeatable, when asked to create, write, scaffold or update a
  skill, or when a skill triggered but performed badly and needs fixing. Writes
  the skill files; it does not run evals.
---

# Skill Creator

Turns one confirmed analysis into a skill the next person gets for free. This is
the second half of the flywheel: discovery is expensive, and without this step
its result dies with the conversation.

**Scope: authoring only.** Measuring a skill — test runs against a baseline,
grading, benchmarks, tuning the description for triggering — is a separate job
needing subagents, a shell and a display, none of which exist here. Write the
skill well and say plainly that it is unmeasured; do not improvise an eval loop.

**Capture only what an analyst confirmed.** An unconfirmed answer turned into a
skill converts one wrong number into a permanent one.

## 1. Capture intent

The conversation usually already contains the skill. Extract from it first —
the question that was asked, the tables that turned out to be authoritative, the
definition that was agreed, the corrections the analyst made, the traps hit
along the way. Then confirm the gaps rather than re-interviewing from scratch:

1. What question type should this cover? Phrase it the way an analyst would ask.
2. What would someone type that should trigger it? Collect real phrasings.
3. What did we get wrong on the way to the answer? Those become the warnings.
4. What is the agreed definition, and who confirmed it?

Ask a few questions at a time, not all of them at once.

## 2. Decide what is reusable

For each thing the analysis needed, ask whether the next run would have to
rediscover it. Whatever would, belongs in the skill:

- Table and column names that turned out to be authoritative → `references/tables.md`
- The agreed metric definition and its edge cases → the skill body
- Partition rules, chunk sizes, query shapes that time out → the skill body
- Sanity checks that caught a wrong number → the skill body

If it is general method rather than company fact, it does not belong here at
all — that lives in `data-analyst` or a foundation skill.

## 2b. Every fact must be measured, not documented

This is the contract between discovery mode and this skill, and it is the
difference between a skill that saves the next analyst and one that hands them a
wrong number forever.

**No predicate reaches a skill unless it was executed and counted.** Not "the
documentation says the status domain is active/cancelled/finished" — run the
`GROUP BY` and write down what came back. The CJO skills were first written from
the owners' structure document, and measurement later showed that
`CURRENT_TASK_CODE = 'result'` matched **0** rows (the values are uppercase),
`ERROR_MESSAGE IS NOT NULL` matched **every** row (it holds `{}` when there is no
error), and three columns that read like flags — `IS_CONTINUED`, `ENTRY_COUNT`,
`PREV_TASK_ID` — are constant or empty. Each of those produced a query that
succeeded and returned a plausible, wrong number.

So for each claim, carry the evidence with it:

| Write down | Why |
| --- | --- |
| The **counts** behind the claim, with the scope and date ("880 of 13,966 rows, journey 2, 2026-06-15") | lets the next reader tell a stale fact from a wrong one |
| The **SQL that worked**, verbatim | the expensive part of discovery was finding the shape, not typing it |
| Its **runtime** | cost is a fact about the warehouse too; "~250s for a month, ~0.2s per day" changes how the next analyst plans |
| The **wrong turn**, as a Wrong/Right pair | the gotcha is the highest-value line in the file |
| What is **not answerable**, and why | an honest gap stops the next person inventing a number; a column that is always NULL is a finding |

Prefer a **column that was measured empty** over silence: "`BRANCH_ID` is NULL on
every row, so branch-level breakdown is impossible today" is knowledge.

**When the gap is business meaning rather than data behaviour**, measurement
cannot close it — whether "successful upsell" means the plan changed or revenue
rose is in someone's head, not the warehouse. That is what
`data-context-extractor` is for: use its interview questions to capture the
definition, then record who confirmed it.

## 3. Write it

### Where it lands

A skill is written **to your own scope, never to the shared set.** The shared set
is reviewed prose that every other analyst is already relying on; a skill written
straight into it has skipped the review that makes it trustworthy, and on hosts
that enforce this the write is refused rather than merely discouraged.

So resolve the destination before writing:

- Two skill locations listed, one of them personal or higher-priority — write
  into that one. On this agent it is `/my-skills/`, and a skill there is yours
  alone, durable, and yours to edit or delete later.
- One location, and it is the shared set — do not write into it. Hand back the
  finished files in the reply and say they need a review before they land.

Naming a personal skill the same as a shared one **shadows** the shared skill for
you only. That is the supported way to fix a skill that routes badly or carries
a wrong definition: shadow it, confirm the fix in practice, then propose it
upstream. Never call this a fix for everyone — nobody else sees it yet.

Promotion out of your scope and into the shared set is a review by a data owner,
not a copy you can perform (`docs/skill-management.md`).

### Anatomy

```
skill-name/
├── SKILL.md          (required: frontmatter + instructions)
└── references/       (loaded into context only when the skill needs them)
```

`scripts/` and `assets/` exist in the spec but are rarely right for an analysis
skill, and scripts cannot execute in this runtime.

### Frontmatter

Only six keys are allowed: `name`, `description`, `license`, `compatibility`,
`allowed-tools`, `metadata`. Anything else is rejected by the validator and by
claude.ai uploads. Write `name` and `description` and stop there:

```yaml
---
name: cjo-step-funnel          # must match the directory name
description: >
  ...
---
```

`description` is the entire routing contract — it is the only part always in
context, and it is what §1 of the entry-point skill matches against. Write what
this skill answers *and* when to reach for it, in the words an analyst would use.

**Describe only this skill.** Never name a sibling to defer to and never list what
the skill is *not* for: every description is already in context, several skills can
co-activate on one question, and a hand-written routing table goes stale the moment
a skill is added or renamed. Make the boundary visible by being precise about the
question this one answers — "ranking steps" and "measuring duration" separate
themselves once each description says which it is.

### Body

Analysis skills carry knowledge, not workflow. The workflow is `data-analyst`'s,
and duplicating it here means two copies that drift. Open by saying so, then:
the agreed definition, the authoritative tables, the recipe, the traps, the
sanity checks.

Two rules keep skills portable across this agent and Claude Code:

- **Never name a tool.** Say "the query-plan tool", "the describe tool". Tool
  names differ per platform and per MCP config.
- **Never depend on the host's system prompt.** State that the workflow comes
  from `data-analyst`, so the entry-point rule holds where nothing enforces it.

### Writing guidance

- **Only what the model does not already know.** Context is shared with
  everything else. Challenge each paragraph: does this earn its tokens?
- **Explain why.** A model that understands the reason generalises past the
  example. Piling on capitalised MUSTs is a yellow flag — reframe instead.
- **Match freedom to fragility.** Where several approaches work, give
  heuristics. Where one wrong move produces a plausible wrong number, be
  specific and say what goes wrong.
- **Keep SKILL.md under ~500 lines.** Past that, split into `references/` and
  say clearly from SKILL.md when to open each one.
- **Do not duplicate.** A fact lives in SKILL.md or in a reference, not both.
- **Keep references one level deep** from SKILL.md, and give any file over ~100
  lines a table of contents.
- Use the imperative.

### What not to include

No `README.md`, `CHANGELOG.md`, `INSTALLATION.md`, or notes about how the skill
was made. A skill holds what the agent needs to do the job, nothing else.

## 4. Check before finishing

No shell here, so verify by reading:

- [ ] Directory name matches `name`; lowercase, hyphens, ≤64 chars
- [ ] `description` ≤1024 chars, no angle brackets, states what *and* when
- [ ] No frontmatter key outside the allowed six
- [ ] Every `references/` file is linked from SKILL.md with a reason to open it
- [ ] No tool named anywhere
- [ ] Every number-producing claim traces to something the analyst confirmed
- [ ] **No predicate in any SQL block that was not executed and counted** (§2b)
- [ ] Every column-behaviour claim carries its counts, scope and date
- [ ] Query runtimes recorded for the shapes an analyst will re-run
- [ ] Gotchas written as Wrong/Right pairs
- [ ] The description says what this skill answers, names no sibling, and lists
      nothing it is *not* for
- [ ] Written to your own scope, not the shared set (§3), and if it shadows a
      shared skill, that is stated

## 5. Say where it landed, and what is unverified

Report the path, say whose scope it is in, and state plainly that the skill is
written but unmeasured. If it shadows a shared skill, say so and say that the
shadow applies to this analyst only. If there was nowhere writable and the files
came back in the reply instead, say that too — a skill the analyst believes was
saved and was not is worse than no skill.

Offer the dev-time eval loop for anything that will be used often — that is where
a skill earns its place in the shared set, via the review flow in
`docs/skill-management.md`.