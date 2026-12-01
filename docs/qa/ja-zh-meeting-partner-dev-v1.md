# Ordinary meeting partner development cases

This five-case bank is a first-party, AI-assisted draft written for issue [#102](https://github.com/faberline/nlp/issues/102). It is MIT-licensed. No sentence or translation was copied from a corpus, dictionary, book, subtitle, or website. References were drafted before any engine measurement. They remain provisional until independent language review.

The draft is based on actual main `249694229e38c7d1e4163c8df709d7a41e332884`, tree `054f345bc91b13210a49423ff5dfd02697ff3fc0`. Related adopted scope references are [#359](https://github.com/faberline/nlp/issues/359), [#360 review](https://github.com/faberline/nlp/pull/360#issuecomment-7049092289), [#325](https://github.com/faberline/nlp/issues/325#issuecomment-7254766706), and [#245](https://github.com/faberline/nlp/issues/245#issuecomment-7015066968).

The exact-main source audit found two hits with an overt `会う` partner among the checked development JSON banks: L4-03 and L4-04. Their bank SHA-256 is `a24d91502b3d361eec1ff2bf97381d0accbf27d7516ba2188e77b3b4e96695c0`. The standing visible phrases jz056 and jz128 lack an identifiable source counterpart. The PM diagnostic records that L4-03/04 both mistakenly use 給 and distinguishes their endpoints: [issue #102 diagnostic](https://github.com/faberline/nlp/issues/102#issuecomment-7297832777). This supports adding a distinct affirmative ordinary partner case and explicit role controls. Both source rows are in the 359-row regression set and outside the fixed 51-row N5 set. This data round does not run or refresh a baseline.

| Case | Role and intended contrast |
| --- | --- |
| MP-N4-01 | Positive: explicit 私 meets an older sister marked に by affirmative 会う. |
| MP-N4-02 | Guard: older sister marked に is the recipient of a book with 渡す. |
| MP-N4-03 | Guard: older sister’s home marked に is the destination with 行く; 駅前 is the origin. |
| MP-N4-04 | Positive multi-clause binding: 健 is attached to 会う; 由美 is attached to the separate handover verb 渡す. |
| MP-N4-05 | Matched multi-clause guard: 健 is attached to 電話する, not 会う; 由美 remains the handover recipient. |

All five rows are `development-visible` and `heldout:false`. MP-N4-01 is the standalone positive row. MP-N4-02 and MP-N4-03 are its local role guards. MP-N4-04 is the multi-clause positive row, and MP-N4-05 is its matched guard. None is adopted or measured yet. Independent review and adoption in a separate data-only PR must happen before a later rule uses these rows for acceptance.

The source actors are explicit in all five cases. In the multi-clause cases, 私 is the shared actor of both clauses. The rows distinguish a meeting partner, a real transfer recipient, a movement destination, and a call target by the predicate that selects each role. Do not assign a role from に alone.

The case contrasts also change predicates and, in MP-N4-02, the explicit object. MP-N4-03 changes the person phrase to a destination noun phrase and adds an origin marked から. These are semantic-role controls, not particle-only minimal pairs. They cannot show that one marker alone causes a translation change. MP-N4-01 samples an ordinary affirmative plain-past meeting. MP-N4-04 samples an affirmative linked sequence whose first predicate is 会う and second predicate is 渡す. MP-N4-05 is its linked-predicate guard: 電話する replaces 会う, while the second 渡す clause remains. The bank does not cover polite negative meeting, negated meeting, omitted actors, all uses of 会う, or all uses of に. Approximate N4 describes sentence difficulty only; it is not JLPT certification.

Keep existing N5 regressions, challenge data, thresholds, lexicon and CI unchanged. Do not use these unadopted rows for a score or acceptance claim.
