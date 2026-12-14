# 「N がなければ」開發評測集

`nominal_absence_condition_dev.tsv` contains 8 Japanese target sentences with
the direct nominal absence condition `N がなければ`. The condition says that
the thing named by the noun does not exist. All sentences and references were
written for this repository. The references use natural Taiwan Traditional
Chinese. The set is for development only. It has no held-out rows.

The target rows vary the noun, comma use, and main clause. They cover positive
and negative statements, an adjective predicate, and expressed necessity or
prohibition. Six controls form close pairs with affirmative existence
conditions using `N があれば`; they check the polarity change while keeping the
main clause similar. The other two controls are negative conditions, but they
do not use direct nominal absence syntax. One uses a negative verb state
(`そろっていなければ`), and the other uses a negative adjective predicate
(`十分でなければ`). Both have negative necessity in the main clause. They
check that every negative `なければ` form is not treated as the target
phenomenon.

The checker rejects repeated IDs, repeated Japanese source sentences, a wrong
split, missing or unknown groups, and a row count other than 8 target rows and
8 control rows. An empty alternate reference is omitted as a sixth field. The
report uses an empty glossary and prints only each group's row count, chrF,
exact count, and the bank SHA-256.

Run the focused report from the repository root. The command derives a separate
Cargo output directory from the checkout name:

```sh
repo_root="$(git rev-parse --show-toplevel)"
repo_name="$(basename "$repo_root")"
worktree_name="$(basename "$(dirname "$repo_root")")"
target_dir="/tmp/cargo-target/${repo_name}-${worktree_name}"
CARGO_TARGET_DIR="$target_dir" CARGO_BUILD_BUILD_DIR="$target_dir/build" \
  cargo test -p faberline-nlp-translate --test ja_zh_eval --release --locked -- \
  ja_zh_hant_nominal_absence_condition_dev_report --exact --nocapture
```

The report covers only this development bank. Do not use held-out rows to
write examples or references.
