# `だろう` and `でしょう` development set

This development set contains 16 original Japanese sentences and Taiwan Traditional Chinese translations written for this project. The material is first-party and licensed under MIT.

The `conjecture_target` group has eight sentences. Four use conjecture in statements. Four use self-questions or confirmation questions. The forms include `だろう`, `のでしょう`, `だろうか`, and `でしょうか`, with positive and negative meanings.

The `conjecture_control` group has eight sentences. It covers plain statements, plain questions, a `ので` cause, a quoted non-conjectural form, and `何か` in a statement.

In conj04, the stalled application screen supplies context. おそらく explicitly
marks the speaker's conjecture about an overlooked item. In conj07 and conj10,
休み refers to the shop being closed for the day. The references preserve the
question and the negation respectively.

Run the focused report with `cargo test -p faberline-nlp-translate --test ja_zh_eval ja_zh_hant_conjecture_dev_report --locked -- --nocapture`.
