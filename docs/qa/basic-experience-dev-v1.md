# Basic experience development cases

This bank contains eight original Japanese sentences and Taiwan Traditional
Chinese references. It is first-party MIT data. Independent PM review and
adoption are recorded at
[PR #704 comment 7300351674](https://github.com/faberline/nlp/pull/704#issuecomment-7300351674)
for candidate head `d37cd0eabf064dbff828c5930fa3627a7dda0138`. N4 is a rough
label for planning. Measure these rows only from a verified main revision
that contains them.

The data covers two action families. BE-01 through BE-04 name Satō and keep
the participant, action, and object fixed. BE-05 through BE-08 leave the
subject unspecified and keep the action, object, and service-counter location
fixed. The reciprocal pairs are BE-01/BE-04 (affirmative experience versus
ordinary past event), BE-02/BE-03 (no-experience assertion versus open
experience question), BE-05/BE-08 (affirmative experience versus ordinary
past event), and BE-06/BE-07 (no-experience assertion versus open experience
question). The first family uses 作った / 作りました. The second uses 読んだ
/ 読みました. Polite forms appear in both families.

The experience pairs contrast たことがあります, たことがありません, and
the question form. They do not mean inability, a single failed event, or an
action that remains incomplete. The questions do not assert either answer.
Each ordinary past control describes an event, not lifetime event count.
BE-04 has no added time adverb. BE-08 names yesterday, and the reference keeps
that time. The lifetime count stays unspecified.
The Chinese references preserve the unspecified subject in the second family.

The PM's source inventory is recorded in
[issue #690 comment 7300150171](https://github.com/faberline/nlp/issues/690#issuecomment-7300150171).
It identifies adopted development row `jz038` as an existing positive
travel-experience control with three trips. Preserve that row and its scope.
This draft adds distinct, non-travel actions to cover explicit no-experience,
experience questions, and ordinary past-event controls. It adds no travel or
trip-count example.

The Japan Foundation's
[BTS00145 grammar material](https://www.kyozai.jpf.go.jp/kyozai/material/BTS00145/ja/render.do)
informed the experience-versus-Vました grammar distinction only. Its example
wording and contexts were not copied, adapted, or lightly rewritten. All
Japanese sentences and Chinese references in this bank are original.

All rows are development-visible with `heldout: false`. Independent adoption
is recorded at the PR #704 comment above. The existing evaluation runner does
not load this JSON bank. Measure these rows only from a verified main revision
that contains them.
