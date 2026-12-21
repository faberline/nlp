# `滅多に` / `めったに` with negative verbs

This development bank checks the Japanese pattern `滅多に` or `めったに` plus a
negative verb, which means that an action happens very rarely. The Taiwan Chinese
references say `很少` and do not turn the sentence into a plain negative.

The bank has eight target rows and eight controls. Four target rows use `滅多に`
and four use `めったに`. The rest of each sentence uses ordinary Japanese
writing. The rows vary the verb, subject, context, object, and plain, polite, and
past negative forms. The controls use ordinary
negation, one-time events, or other frequency words. All sentences and references
were written for this repository.

The TSV uses the shared seven-column header. Rows may omit the optional alt
reference and use six columns without a trailing tab. The runner checks unique IDs
and source sentences, the two group names and counts, and the `dev` split. It reports
each group's row count, chrF, exact matches, and the SHA-256 of the full TSV.
The runner uses the existing parser and scorer with an empty glossary.

Run the focused report on each named main or candidate revision:

```bash
cargo test -p faberline-nlp-translate --release --locked --test ja_zh_eval ja_zh_hant_rare_frequency_dev_report -- --exact --nocapture
```

Record both group scores and the same bank hash for each revision. Then run the
full locked evaluation and required Rust checks from the repository root.
