# English public vocabulary

The last two columns in the verb table constrain which nouns can act and which
nouns receive the action. A role such as `text` matches a noun class. A value
such as `@tax return` matches one headword and its listed plural. A dash marks
a verb that takes no object. Both tables end with the source evidence. The
Taiwan Traditional Chinese wording and the role restrictions are project work.

## Source evidence

`IRS850-NNNN` records the English headword at ordinal NNNN in the September
2023 revision of IRS Publication 850 (EN-ZH-T). The publication credits the Tax
Forms and Publications Division. This table uses the English terms as evidence.
The project supplies the Chinese wording and excludes the source translations,
images, and logos.

- [IRS publication and author credit](https://www.irs.gov/publications/p850enzt)
- [Fixed revision PDF](https://www.irs.gov/pub/irs-pdf/p850enzt.pdf) has SHA-256 `a8aaf44859543ff242b98a87ba1e50d0a49ea4b2d922d286d8ed9e4ca16bfe4d`.
- [IRS reuse policy](https://www.irs.gov/about-irs/use-of-content-from-irsgov) covers content made by federal employees on duty.

To reproduce the ordinals, read the UTF-8 publication HTML. Extract the inner
HTML of each `<span class="glossterm">` in document order. Remove inner tags,
decode HTML entities, and collapse whitespace with Python's `split` and
`join`. Number the terms from 1. Write each ID, then a tab, then the original
term and a newline. The 1,335-row extract has SHA-256
`c56a7b273fe6fa733b5b350e2d181ca5574407ceb58f37e4510589f3d1f32694`.
The HTML snapshot has SHA-256
`7803e69f67be8d217b30ea417ea110a62b19e758ae8cc6fcdab8e22be0378e0d`.

Other evidence keys identify examples from the adopted English public development
sets. [The batch issue](https://github.com/faberline/nlp/issues/1060) records
the source work and evaluation. The rule only runs on complete English clauses
with the target variant `zh-Hant` and no active locks. It leaves unsupported
wordings on the existing fallback path.
