# Tsumori development cases

This bank has eight original Japanese sentences and provisional Taiwan
Traditional Chinese references. Luna wrote the data with AI assistance.
Terra checked grammar and scope. Codex kept the final row content unchanged
and added the repository file and metadata.

All rows are development-visible and have `heldout: false`. The data uses
the first-party MIT licence. The N3 label is approximate. No human review,
official difficulty level, or full translation quality is claimed.

The four pairs check:

- Current intention versus a prior intention for the same future event.
- Intended action versus a subjective belief about a past action.
- An intention not to act versus no intention to act.
- An explicit planner versus an omitted planner.

A prior intention does not by itself state that the plan was cancelled.
A subjective belief does not prove that the action occurred or was a mistake.
It does not require every part of a task to be complete. A future plan does
not state that the planner never did a similar action before.

The grammar distinctions were checked against the Japan Foundation's
[Tsumori 1](https://www.jpf.go.jp/j/project/japanese/teach/tsushin/grammar/201212.html)
and [Tsumori 2](https://www.jpf.go.jp/j/project/japanese/teach/tsushin/grammar/201303.html).
Their example sentences were not copied or adapted.

Independent review and adoption remain pending. Adopt this data in its own
PR before measuring a later rule change against it. The existing challenge,
runner and baseline are unchanged. The current runner does not load this
JSON bank. This data alone does not establish N1-N5 coverage or acceptance.
