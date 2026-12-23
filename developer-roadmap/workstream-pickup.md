# Pick up the next workstream story

Open a chat in the Inference Lab repository and name the workstream. This is enough context to find the work. For the usual review workflow, include permission to publish.

> Pick up the next eligible scheduler story. Work in a separate feature worktree, run the relevant tests, update the roadmap and docs, commit the changes, and open a PR against main.

Use `runtime`, `api`, `scheduler`, or `measurement`. Keep one active workstream per chat and coordinate changes that cross ownership boundaries.

## Before writing code

1. Read [AGENTS.md](../AGENTS.md), [workstreams](workstreams.md), [progress](progress.md), and the relevant [story](stories.md). Read any implementation plan and preceding handoff for that story. Feature branches put plans in `developer-roadmap/plans/` and handoffs in `developer-roadmap/handoffs/`. Use the linked PR if its files are still under review.
2. Check the current Git branch, worktree, and remote. Refresh `origin/main` and check current PR status before assuming a dependency has merged. The progress table is a coordination record. GitHub and the source tree establish what is actually available to build on.
3. Choose the first unclaimed story in your workstream whose contract dependencies are available. An integration dependency may still be open. In that case, implement against the agreed interfaces and fakes and reserve the combined verification for when the dependency is available. If a story already has a PR or a named owner, read its handoff before taking on more work. Coordinate with the owner before changing the same story.
4. Create a feature branch and separate worktree from updated `origin/main`. If the story genuinely needs changes from an unmerged PR, make the dependency explicit and confirm the base will keep the new PR focused. Preserve other worktrees and existing local edits.
5. Record your story and feature branch in the handoff so parallel chats can see the claim. Update the central progress row if you own it or coordinate a tracker edit with the other workstreams.

If a dependency blocks implementation and there is another eligible story in the same workstream, pick that story. If you can build a verified slice with fakes, report which part will still need integration. Do not mark pending acceptance criteria done.

## Current workstream queue

| Workstream | Next eligible work | What comes after |
| --- | --- | --- |
| `runtime` | Read the IL-003 PR handoff. Its missing acceptance check is real MPS generation on Apple Silicon. If the execution session can access MPS, verify the pinned profiles and record hardware, device, precision, versions, and token usage. | Support the IL-007 worker integration and IL-008 cancellation path. The MVP has no separate unclaimed runtime story after IL-003. |
| `api` | Start IL-005 against a fake scheduler using the existing HTTP contract and IL-004 readiness snapshot. Coordinate final wiring with IL-007. IL-012 can start independently if CI is the priority. | Add IL-006 streaming after IL-005. Verify real readiness with IL-003 and IL-007, then complete the IL-013 quickstart at release time. |
| `scheduler` | Start IL-007 against the merged IL-002 interfaces and fake backend. Define the worker availability handoff for IL-004 and wire the runtime once IL-003 is available. | Implement IL-008 deadlines, cancellation, and failure recovery. Verify streamed disconnects jointly with IL-006. |
| `measurement` | Agree on IL-009 metrics and IL-010 benchmark export contracts. Build the recorder and CLI with fixture data while serving is underway. | IL-014 can start against those contracts and fixtures. Record the IL-011 hardware baseline once the real serving path is available. |

After those first picks, use the full [story list](stories.md) and the current [progress table](progress.md). The queue above records the handoff from the first runtime and readiness implementation PRs.

## What to leave for the next chat

- Link the story, branch or PR, and commit. Summarize the behavior that changed and include any schema, interface, or configuration choices future work depends on.
- Record the test commands and actual results. Label verification performed with fakes, on a real CPU checkpoint, and on real MPS or CUDA separately. Include the outstanding checks and the story that can unblock them.
- Update public usage docs with behavior the branch actually provides. Record significant design choices in [decision records](decisions/README.md).
- Make the next action concrete. For example, identify the factory to call, the wire fixture to reuse, or the smoke command and hardware needed.
- Coordinate shared-file changes rather than independently editing the same tracker or package sections. Keep branch-specific handoffs in separate files. Commit and open a PR when requested, with its integration and verification limits in the description.
