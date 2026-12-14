# 「N がなければ」開發評測集

`nominal_absence_condition_dev.tsv` contains 8 Japanese sentences where a noun
has to exist for the main clause, plus 8 positive conditional controls with
`N があれば`. All sentences and references were written for this repository.
The references use natural Taiwan Traditional Chinese. The set is for
development only. It has no held-out rows.

The target rows vary the noun, comma use, and main clause. They cover positive
and negative statements, an adjective predicate, and expressed necessity or
prohibition. Six controls form close positive-condition pairs with the targets.
The other two controls cover a negative completeness condition and a negative
adjective condition with negative necessity in the main clause.

The checker rejects repeated IDs, repeated Japanese source sentences, a wrong
split, missing or unknown groups, and a row count other than 8 target rows and
8 control rows. An empty alternate reference is omitted as a sixth field. The
report uses an empty glossary and prints only each group's row count, chrF,
exact count, and the bank SHA-256.

Run the focused report from the repository root:

```sh
export PATH=/Users/chrischeng/.rustup/toolchains/1.99.1-aarch64-apple-darwin/bin:$PATH
export RUSTUP_TOOLCHAIN=1.99.1-aarch64-apple-darwin
export CARGO_TARGET_DIR=/tmp/cargo-target/nlp-nlp-luna-cond1074-dev-9a9f
export CARGO_BUILD_BUILD_DIR=$CARGO_TARGET_DIR/build
cargo test -p faberline-nlp-translate --test ja_zh_eval --release --locked -- ja_zh_hant_nominal_absence_condition_dev_report --exact --nocapture
```

The report covers only this development bank. Do not use held-out rows to
write examples or references.
