# Punch and taste development bank

This is a development-only bank for issue #350. All Japanese sentences and
Taiwan Traditional Chinese references were written for this repository. No
external sentences or translations were copied. The data license is
`first_party_mit`.

## Groups

- `taste_metaphor` (`pt01`–`pt02`): read `パンチ` as a strong, vivid flavor.
  The two rows use different food nouns and different `のある` constructions.
- `physical_punch` (`pt03`–`pt04`): keep the person, punch action, and person or
  object struck. Do not select the flavor reading.
- `literal_quote` (`pt05`–`pt06`): preserve the quoted Japanese word exactly,
  including its script and quote marks.
- `acid_adnominal` (`pt07`–`pt08`): keep the known taste word `酸味` attached
  to the noun it describes. These rows check phrase assembly separately from
  the ambiguous word `パンチ`.
- `nonfood_adnominal_control` (`pt09`–`pt10`): preserve non-food `Nのある`
  modifiers. These rows check that a flavor rule does not change unrelated
  meanings or word order.

Each group has two original development rows. References are provisional
primary translations with one acceptable alternative. The author did not
write a translation rule for this phenomenon. Independent review is pending.

## Row checks

| ID | Intended meaning that a reviewer can verify |
| --- | --- |
| `pt01` | The soup has a strong flavor. It does not say that the soup contains pepper or has a particular ingredient. |
| `pt02` | The sauce is characterized by a vivid flavor. Preserve the sauce as the topic and the flavor as its characteristic. |
| `pt03` | The boxer is the actor, the opponent is the one struck, and the right punch lands. |
| `pt04` | The woman puts on protective equipment, then delivers exactly one punch to the practice bag. Preserve the order, count, and target. |
| `pt05` | A record retains the literal Japanese word `パンチ` exactly. Do not translate or omit the quoted word. |
| `pt06` | The child writes the literal word `パンチ` on paper and does not erase it. Preserve the writing action, object, and negation. |
| `pt07` | Acidity is the soup's defining taste. The soup is not a fist or a person. |
| `pt08` | The dish uses a sauce with an acidic taste. Keep the sauce as the item used and the dish as the context. |
| `pt09` | The person in charge has experience and explains the procedure. This is a non-food `Nのある` modifier. |
| `pt10` | He asks a purposeful question. This is a non-food `Nのある` modifier, not a taste description. |

## Validation

Run only this report to inspect this development bank:

```bash
cargo test -p faberline-nlp-translate --test ja_zh_eval --release --locked ja_zh_hant_punch_taste_dev_report -- --exact --nocapture
```

This file is not part of the held-out challenge set. It does not change the
historical baseline or ratchet.
