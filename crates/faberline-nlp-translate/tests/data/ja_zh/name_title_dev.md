# Name and title development report

This separate development bank measures `personal name + という + person title` in eight
sentences. Its eight controls cover direct speech, `という人`, `という話`, and names or
labels for non-person things. It does not add rows to `challenge.tsv` or its ratchet.

The runner uses the existing evaluator with an empty glossary. It reports the bank SHA-256
and `n`, mean chrF, and exact matches for each group. The references are written for this
bank and do not claim human certification.

Run the report with:

```bash
cargo test -p faberline-nlp-translate --test ja_zh_eval ja_zh_hant_name_title_dev_report -- --exact --nocapture
```
