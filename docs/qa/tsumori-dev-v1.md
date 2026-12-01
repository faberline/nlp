# Tsumori development cases

This bank has eight original Japanese sentences and provisional Taiwan
Traditional Chinese references. Luna wrote the data with AI assistance.
Terra checked the original draft's grammar and scope. Codex refined the
Taiwan Traditional Chinese references for TS-01, TS-02, TS-07 and TS-08.

All rows are development-visible and have `heldout: false`. The data uses
the first-party MIT licence. The bank keeps the original N3 labels as rough
difficulty estimates. The references await independent adoption review.

The four pairs cover these distinctions.

- TS-01 and TS-02 keep the planner, action and future event fixed. Only the
  ending after `つもり` changes, from `です` to `でした`. TS-02 checks that an
  earlier intention still refers to the same future event.
- TS-03 and TS-04 keep the planner, action and sentence ending fixed. The
  verb before `つもり` changes from dictionary form to past form. TS-04 checks
  that the translation keeps the speaker's belief about an earlier action.
- TS-05 and TS-06 compare an intention to skip an event with the absence of
  an intention to attend. The event marker also changes from `には` to `に`.
  This pair cannot isolate the effect of negation scope.
- TS-07 and TS-08 keep the action and time fixed. TS-07 names the speaker as
  the planner. TS-08 leaves the planner unstated. The TS-08 references keep
  that information unstated.

Issue [#103](https://github.com/faberline/nlp/issues/103) covers data adoption.
Issue [#104](https://github.com/faberline/nlp/issues/104) targets basic nonpast
intention. TS-02 and TS-04 serve as close controls for that work. Issue
[#108](https://github.com/faberline/nlp/issues/108) tracks advanced forms for
past intention and subjective belief. Desire is outside this bank's scope.

A prior intention does not by itself state that the plan was cancelled.
A subjective belief does not prove that the action occurred or was a mistake.
It does not require every part of a task to be complete. A future plan does
not state that the planner never did a similar action before.

The grammar distinctions were checked against the Japan Foundation's
[Tsumori 1](https://www.jpf.go.jp/j/project/japanese/teach/tsushin/grammar/201212.html)
and [Tsumori 2](https://www.jpf.go.jp/j/project/japanese/teach/tsushin/grammar/201303.html).
Their example sentences were not copied or adapted.

Independent review and adoption remain pending. Adopt this data in its own
PR before measuring a later rule change against it. The existing runner does
not load this JSON bank. These eight rows cover a specific grammar form.
