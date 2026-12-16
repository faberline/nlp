# Japanese indefinite 何か development bank

This first-party bank contains 17 ordinary sentences for development. It compares
indefinite uses of `何か` with real questions and nearby controls. It has nine
target sentences and eight controls. Every row uses the shared seven-column
header. All rows are `dev` rows.

The target rows cover `何かを` with a verb, `何か` before a noun phrase, and
`何かの` before a noun. They include affirmative and negative statements in
present and past forms. The controls include genuine `何か` questions, `何を`
questions, negative statements without `何か`, and questions with other
question words.

In iv03, 何か under negation can refer to an unselected item or, in
context, to the absence of a selection. The references allow an
indefinite item to remain unselected. They do not require the stronger
claim that nothing has been selected.

In iv06, the quiet room provides context for the present denial of
audibility. 何か modifies 大きな音, and わけではない denies the
proposition that such a sound is audible. The sentence does not claim
that no sound at all can be heard.

In iv17, the travel preparations provide context for an item still to be
purchased. 何か modifies 必要な物, and 買っていない directly negates the
purchase. The sentence does not claim that no supplies were bought.

The Japanese sentences and Taiwan Traditional Chinese references were written
for this bank. The alternate reference may be empty. This bank uses the
repository's MIT licence and contains no held-out rows.

Run the focused report from the workspace root:

```sh
cargo test -p faberline-nlp-translate --test ja_zh_eval ja_zh_hant_indefinite_dev_report -- --exact --nocapture
```
