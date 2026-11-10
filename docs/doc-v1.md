# nlp.doc.v1, layers 1 and 3

`faberline_nlp::doc` returns a JSON `Document` with paragraphs, sentences, clauses and a
language tag per span, the opaque spans (code, formula, heading, list item, citation, URL,
emoji) that sentences never split, and the entities found by rules. It uses no model and no
network.

CLI: `nlp_doc` reads UTF-8 text from stdin and prints one JSON document plus a newline. On a
read error, including invalid UTF-8, it prints `nlp_doc: <error>` to stderr and exits with 1.

## Schema

```json
{
  "schema": "nlp.doc.v1",
  "text_chars": 3,
  "text_sha256": "<lowercase hex of SHA-256 over the UTF-8 input bytes>",
  "options": {"names": ["Alice Lee"]},
  "segmentation": {
    "paragraphs": [{"span": {"start_char": 0, "end_char": 3}, "lang": "en"}],
    "sentences": [{"span": {...}, "lang": "en", "paragraph": 0}],
    "clauses": [{"span": {...}, "lang": "en", "sentence": 0}],
    "opaque": [{"kind": "url", "span": {...}}]
  },
  "entities": [{"kind": "date", "span": {...}, "sentence": 0, "value": "2026-11-10"}],
  "unknown": [{"layer": "entities", "span": {...}, "reason": "ambiguous"}]
}
```

- `options.names` is optional and empty by default (see Entities).
- `lang` is one of `zh`, `en`, `mixed`, `und`.
- `reason` is one of `no_model`, `ambiguous`, `low_confidence`, `unsupported_language`,
  `not_applicable`. Layer 1 produces `unsupported_language`. Layer 3 produces `ambiguous`.
- `sentence.paragraph` indexes `paragraphs`; `clause.sentence` indexes `sentences`.
  `entity.sentence` indexes `sentences`.
- All lists are sorted by start. `unknown` is sorted by span start, then end, then layer.

## Offsets

Spans count Unicode scalar values from the start of the exact input. `start_char` is included
and `end_char` is excluded. Every span is trimmed of whitespace at both ends (`char::is_whitespace`),
and empty spans are dropped. `\r` is only whitespace. A line ends at `\n`.

## Rules

### Paragraphs

1. A blank line (only whitespace) ends the current paragraph.
2. Inside a block, a line starts a new paragraph when:
   a. it begins with U+3000, a tab, or two ASCII spaces; or
   b. the previous line has more Han letters than other letters, and its last non-whitespace
      character is one of `。！？…」』”’）`.

### Sentences

Scan each paragraph left to right. A sentence ends after the characters named below.

1. A run of `。！？…` and ASCII `!` `?` (the run may include ASCII `.` and `!` `?`), then any closers
   `」』”’）)"`. A CJK terminator in the run always ends the sentence. For ASCII-only runs, the sentence
   ends only if the next char is whitespace or the paragraph ends.
2. A single ASCII `.`, then any closers `)”’」』）"`. The sentence ends only if the next char is
   whitespace or the paragraph ends, and the word before the dot is not an abbreviation. The word is
   the maximal run of ASCII letters and dots before the dot. Abbreviations, compared with ASCII
   case folding: `mr mrs ms mx dr prof rev sr jr st vs cf fig eq no e.g i.e`, and any single
   uppercase letter. `etc` and `al` also require the next non-whitespace char to be uppercase or
   absent.
3. A run of two or more ASCII dots ends the sentence only if whitespace or the paragraph end
   follows and the next non-whitespace char is not a lowercase ASCII letter. Closers are not
   skipped here.
4. A `\n` ends the sentence unless it is a soft wrap. A soft wrap needs all of: the trimmed line
   before the `\n` has at least 40 chars; its last char is an ASCII letter, digit or `,`; and the
   first non-whitespace char of the next line is an ASCII lowercase letter.
5. A run of two or more spaces (` ` or U+3000) inside a line ends the sentence. A run at the end
   of a line, before `\n`, does not; rule 4 applies there.

### Clauses

Split a sentence at `，` `；` `：` always. Split at ASCII `,` `;` `:` only when the next char is
whitespace or the sentence ends, so `1,000` and `10:30` are not split. `、` is not a separator.
The separator belongs to no clause. The final terminator stays in the last clause.

### Language

A span's language comes from its letters. Han letters are U+4E00–9FFF, U+3400–4DBF,
U+20000–2A6DF and U+F900–FAFF. Latin letters are ASCII letters and U+00C0–024F, except U+00D7
and U+00F7. Other letters are `char::is_alphabetic` and neither of the above.

- No letters: `und`, no unknown.
- Other letters >= Han + Latin: `und`, and the sentence gets `unsupported_language`.
- Han > 0 and Latin > 0: `mixed`.
- Han > 0: `zh`.
- Otherwise: `en`.

## Opaque spans

`segmentation.opaque` lists the opaque spans, sorted by start. They never overlap and are never
empty. Each has a `kind` and a `span`. Kinds: `code`, `formula`, `heading`, `list_item`,
`citation`, `url`, `emoji`. Block kinds (`heading`, `list_item`, fenced `code`, display
`formula`) cover whole lines. Inline kinds (`code`, `formula`, `citation`, `url`, `emoji`) stay
inside one line. When there are none, `opaque` is `[]`.

Masking: before splitting, the text is masked. Each block span becomes spaces, except its
newlines, so its lines are blank. They end paragraphs and add no sentence. Each inline span
becomes `x`, except an emoji run that ends a sentence: its last char becomes `。`. Paragraphs,
sentences and clauses are computed on the masked text, so no boundary falls inside an opaque
span. Languages are still computed on the original text.

Detection works line by line. A line is a `\n`-separated line, and the line tests ignore its
leading whitespace. Each line is tried for a block span first, in this order: code, formula,
heading, list item. A block span skips the inline scan of its lines. Other lines are scanned
for inline spans. Every span is trimmed of whitespace.

Blocks:

1. Code: the line starts (after at most 3 spaces) with at least 3 backticks or at least 3 `~`, and the rest of that line has no more of the same
   fence char (so ```` ```x``` ```` and `~~~好開心~~~` are normal text).
   It ends at the next line made only of the same fence char, with at least as many chars as the
   opening, and only whitespace after. The span runs from the first fence char to the last char
   of the closing fence. An unclosed fence runs to the end of the text.
2. Formula: the line starts with `$$`. It ends at the first line whose last non-whitespace text
   is `$$` after the opening, and the opening line may be that line (`$$x$$`). The span runs from
   the opening `$$` to the end of that closing `$$`. Without a closing `$$` the line is normal
   text. A blank line before the closing `$$` also makes it normal text.
3. Heading: the whole trimmed line is one of:
   - Markdown: 1 to 6 `#`, then a space or tab, then at least one non-space char.
   - Chinese: `第`, then digits or any of `一二三四五六七八九十百零〇兩`, then one of `章節回卷篇部`,
     then the end of the line, or whitespace / `：` / `:` / `、` and a title. The line is at most
     40 chars and has none of `。！？`.
   - English: `chapter`, `part` or `section` (ASCII case-insensitive), one space, then one or
     more digits or `IVXLC`, then the end of the line, or one of `:` `.` `-` `—` and a title. The
     line is at most 60 chars.
4. List item: the trimmed line starts with `- `, `* `, `+ `, `• ` or `・ ` (the marker, then a
   space, tab or U+3000), or with 1 to 3 ASCII digits, then `.` or `)`, then a space. The span
   is the trimmed line. Continuation lines are not included.

Inline spans are found left to right in a line. At each position the kinds are tried in this
order, and a match continues after its span:

1. Code: a run of N backticks, then the next run of exactly N backticks on the same line, with at
   least one char between. Without that closing run, the whole backtick run is plain text.
2. URL: starts with `http://`, `https://` or `www.` (scheme ASCII case-insensitive). It goes on
   over ASCII graphic chars, stopping at whitespace and at `<`, `>` and `"`. Trailing
   `.,;:!?)]}'` are dropped. At least one char must follow the scheme.
3. Citation:
   - Numeric: `[`, then only ASCII digits, `,`, `-`, `–` and spaces (at least one digit), then `]`.
   - Author-year: `(` or `（`, then content with no `(`, `（`, `)` or `）`, then `)` or `）` on
     the same line. The content is at most 80 chars and is split at `;` and `；`. Each part,
     trimmed, is at most 60 chars, starts with an uppercase ASCII letter or a Han char, and ends
     with a year: four digits from `1500` to `2099`, optionally followed by one lowercase ASCII
     letter, and preceded by a space, `,` or `，`.
4. Formula: `$`, then a char that is not whitespace, not a digit and not `$`. The next `$` on the
   line closes it. That `$` must follow a non-whitespace char and must not be followed by an
   ASCII digit. `$5 and $10` is not a formula.
5. Emoji: a maximal run of emoji chars (U+1F000–1FAFF, U+2600–27BF, U+2B50, U+2B55, and the
   joiners U+200D, U+FE0F, U+20E3) with at least one char that is not a joiner. An emoji run ends
   a sentence when it is attached (the char before it exists and is not whitespace) and the char
   after it is whitespace or the end of the text.

Known limits of opaque spans:

- A Markdown-looking line such as `- Hello,` in dialogue is a list item.
- A year alone in parentheses, `(2020)`, is not a citation.
- Headings, list items and display formulas never have sentences.
- Continuation lines of a list item are normal text.
- No Markdown tables, quotes, links or footnotes.

## Entities (layer 3)

`entities` lists entities found by rules in supported sentences. A sentence whose language is
unsupported gets no entities. Each entity has a `kind`, a `span`, the `sentence` index, and
`value` and `unit` when the kind has them. Kinds: `number`, `date`, `relative_date`, `time`,
`quantity`, `url`, `email`, `name`. The list is sorted by start.

Values (`value` is omitted for kinds that have none):

- `date`: `YYYY-MM-DD`, `YYYY-MM`, `YYYY`, or `--MM-DD` when the year is not given.
- `time`: 24-hour `HH:MM`. Seconds are part of the span but not the value.
- `number`: a plain decimal string with no grouping, such as `1000`, `34.5` or `150000000`.
- `quantity`: the number as in `number`, and `unit` as written. Currency prefixes are
  lowercased in `unit` (`NT$` gives `nt$`). `%` is the unit for percent.
- `relative_date`, `url`, `email`, `name`: no value.

Scanners, run at each position of a supported sentence:

- Relative dates: `今天 明天 昨天 後天 前天 今晚 昨晚 今年 明年 去年 這週 本週 上週 下週 這個月
  上個月 下個月`, and `today tomorrow yesterday tonight`, and `last|this|next` followed by
  `week|month|year` (ASCII case-insensitive, one space).
- Dates, all checked for a real calendar day (leap years included):
  - Chinese: an optional year (four ASCII or Chinese digits then `年`, or `民國N年` which is
    N+1911), an optional `N月`, and an optional `N日` or `N號`. Year and month need month 1 to 12.
  - English: `Month D[st|nd|rd|th][,] YYYY`, `Month YYYY`, `Month D`, `D Month YYYY`, `D Month`.
    Full names and 3-letter names, and `Sept`.
  - Numeric: `YYYY-MM-DD`, `YYYY/MM/DD`, `YYYY.MM.DD`, `YYYY-MM` (month 1 to 12). `A/B/YYYY` is
    read by the one part over 12, which is the day. If both parts are 12 or less the candidate is
    ambiguous. If both are over 12 there is no entity.
  - An invalid full date such as `2026-13-45` is not a date. Its digits are numbers.
- Times: `H:MM` with an optional `:SS`, `H點`, `H點M分`, `H點半`, `H am|a.m.|pm|p.m.` (the space
  before the marker is optional), `noon` (12:00), and the Chinese markers `凌晨 上午 早上 下午
  晚上 傍晚 中午` placed before the hour. Hour 0 and hours 13 to 24 with no marker are 24-hour. `12 am` is
  `00:00` and `12 pm` is `12:00`, but `上午 早上 晚上 傍晚` with 12 are ambiguous. `midnight` is
  ambiguous. An hour of 1 to 12 with no marker is ambiguous, so `3:30` alone is ambiguous.
- Quantities: a number, then optionally one space, then a unit. Units such as `kg km 分鐘 天
  days` need a space or none. `g m l` are units only when attached (`5m`, not `5 m`). A currency
  prefix is `US$ NT$ $ ¥ € £`, and `百分之N` is a percent. A bare English `one` is not a
  quantity.
- Numbers: ASCII digits with comma groups of exactly three digits and an optional decimal part.
  `萬 万` and `億 亿` multiply the number before them (`3萬`, `1.5億`). Chinese numerals are read
  digit by digit when all are digits (`二〇二六`), and as a standard reading otherwise
  (`一百零五`). A Chinese numeral run counts only when a measure word follows it, and not after
  `第`. English number words (`zero` to `nineteen`, tens, `hundred`, `thousand`, `million`,
  `billion`) joined by a space or hyphen. A bare English `one` is ambiguous. A digit run next to
  an ASCII letter is not a number (`3rd`, `5pm`).
- Email: a local part of `A-Za-z0-9._%+-`, then a domain of at least two labels, where the last
  label is 2 or more ASCII letters.
- URL: taken from the opaque `url` spans.
- Name: each entry of `options.names`, matched exactly and case-sensitively, leftmost-longest. An
  ASCII name must not touch an ASCII letter or digit on either side.

Overlap: entities never start or end inside an inline opaque span. Candidates are sorted by
start, then longer first, then by priority: `name` 0, `email` and `url` 1, `quantity` 2, `time`
3, `date` 4, `relative_date` 5, ambiguous 6, `number` 7. A candidate is kept only if it does not
overlap a kept one.

Ambiguous candidates are not entities. Each one is an `unknown` with layer `entities` and reason
`ambiguous`. It takes part in overlap resolution, so it can block a `number` inside its span.

Known limits of entities:

- The sentence splitter does not treat `Sept.`, `a.m.` or `p.m.` as abbreviations. A sentence
  ends after them, so `Sept. 3rd` and `3:30 p.m.` do not resolve as one entity.
- No model. Names come only from `options.names`. Other proper nouns are not entities.
- Dates, times and numbers without a marker or unit are only numbers or ambiguous.
- The gold file `tests/data/entity_gold.json` was written with the same rules, so the receipt
  `docs/receipts/entities-2026-11-10.json` is a regression check, not an independent measure.

## Known limits

- Hard-wrapped Chinese text splits at each line break. Rule 4 only keeps a wrap when the next
  line starts lowercase Latin, so Chinese line wraps become sentence boundaries.
- Japanese, Korean and other scripts are `und` with `unsupported_language`.
- Layers 1 and 3 are rules only. There is no model, no network and no abbreviation list beyond
  the one given.
