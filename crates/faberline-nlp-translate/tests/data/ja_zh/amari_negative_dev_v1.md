# あまり修飾否定動詞的開發資料

本資料評估「あまり＋否定動詞」在台灣繁中的語氣呈現。目標組和對照組各有 8 句。對照組涵蓋一般否定、其他頻率表達、「あまりにも」、「～のあまり」和名詞「余り」。

日文原句、繁中譯文和可選替代譯文均為第一方原創，採 MIT 授權。TSV 沿用共用的七欄格式。欄位依序為 `id`、`set`、`genre`、`phenomenon`、`ja`、`zh_hant` 和 `zh_hant_alt`。

## 重跑評測

```sh
cargo test -p faberline-nlp-translate --test ja_zh_eval --release --locked amari_negative -- --nocapture
```
