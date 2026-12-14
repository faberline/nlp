# Name and title development report

This separate development bank measures `personal name + という + person title` in eight
sentences. Each reference spells out the name introduction with natural Taiwan usage, such as
`名叫……的……`. The target examples include male and female job titles. The eight controls
cover direct speech, asserted propositions followed by `という人`, reports using `という話`,
and non-person names or labels. They do not use a personal name followed by `という人`.

This bank is separate from `challenge.tsv` and its ratchet. The runner uses the existing
evaluator with an empty glossary. It reports the bank SHA-256 and `n`, mean chrF, and exact
matches for each group. The references are written for this bank and do not claim human
certification.

Run the report with:

```bash
cargo test -p faberline-nlp-translate --test ja_zh_eval ja_zh_hant_name_title_dev_report --release --locked -- --exact --nocapture
```
