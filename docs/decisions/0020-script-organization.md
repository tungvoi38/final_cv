---
id: ADR-0020
title: Organize existing scripts by report scope without changing experiments
status: proposed
level: L2
proposed_by:
  developer: unknown
  agent: OpenAI Codex (GPT-6 family; exact model variant not available)
  session_id: not available
related_issue: user-task-scripts-structural-refactor-2026-11-29
related_pr: not available
impact:
  - scripts/
  - tests/
  - notebooks/
  - .github/workflows/
  - README.md
  - requirements-unet.txt
  - docs/SCRIPTS_REFACTOR.md
---

## Context

The user requested direct structural refactoring for “Towards Robust Cross-Event
Flood Segmentation: From Model Stability to Decision Optimization”. The flat
scripts directory mixed the report pipeline, exploratory extensions, shared
data/model utilities and infrastructure. The user subsequently confirmed that
external experiment artifacts need not be inspected in this local task.

## Decision

Move the existing files into `scripts/SCRIPT_PROJECT`, `scripts/SCRIPT_RESEARCH`
and `scripts/shared`. Use qualified imports and `python -m` entry points from the
repository root. Update tests, notebooks, workflows and active documentation.
Resolve historical basenames in provenance maps to the current files through
one small filesystem helper. Keep source-hash guards intact; merged files use
their current hashes, never historical substitutes.

At the user's request to reduce file count, consolidate 21 related modules into
nine files and remove the evaluation stub that only reported "not implemented".
This reduces the first-pass layout from 54 to 41 implementation modules.
Repository tools, run reports and ERM evaluation use explicit subcommands.
Shared folds/caches, bias objectives, Expected IoU variants and CCLA analysis
share files while preserving their distinct constants, methods and protocols.
Do not combine unrelated research methods merely to reduce the count further.

The follow-up naming task (2026-11-30) standardizes CLI filenames as
`verb_subject.py` and library filenames as descriptive nouns. Remove repetitive
`unet` qualifiers, retain method names, and update all executable callers,
notebook copies and documentation. The historical provenance-key aliases locate
current files without changing frozen artifact identities. This changes naming,
not the model architecture or research protocol.

Extract only byte-equivalent function ASTs for common report I/O. Preserve
distinct writers with different overwrite/empty-row/encoding behavior. Keep
existing experiment recipes, defaults, identifiers, locks, metrics and assertions.
Defer POSIX `fcntl` imports until locking is needed, without bypassing any lock.

OOF runners serve both the report and CCLA extensions. Keep the orchestration in
the project group, CCLA optimization in research and fold/cache code shared.
Do not redesign the frozen cache schema or remove predictor dependencies.

## Rationale

The layout matches the report while retaining one implementation per method.
Qualified imports avoid duplicate module identities and sibling-path injection.
Mechanical computation fingerprints and existing synthetic tests provide evidence
against accidental numerical changes without running experiments.

## Alternatives Considered

Duplicating the old tree would create conflicting implementations. Seven nested
packages matching report chapters would scatter tightly coupled modules. A new
pipeline framework or new protocol would exceed structural-refactor scope.

## Consequences

Old flat CLI commands must migrate. Existing source-pinned plans/resume states
can reject the refactored checkout and require the original source. No provenance
hash is rewritten to hide this. Frozen configs and historical reports remain
unchanged. External artifacts and complete 20-epoch test diagnostics cannot be
verified here. Proposed GEOID contracts are not substituted for Kuro semantics.

## Testing / Verification

See [audit and executed checks](../SCRIPTS_REFACTOR.md). The regression manifest
records original paths, source hashes and computation fingerprints for 52 files;
shared I/O extraction has separate identity checks. GPU/real-data experiments
are outside this task. Exact numerical replay remains unverified without artifacts.

## Approval Status

Proposed for @tungvoi38 review before integration. User authorization covers
implementation of this refactor; it does not constitute acceptance of an ADR.
No research protocol is approved or redesigned by this change.
