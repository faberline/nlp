# あまり修飾否定動詞的開發資料

本資料評估「あまり＋否定動詞」在台灣繁中的語氣呈現。目標組有 8 句；對照組有 8 句，涵蓋一般否定、其他頻率表達、「あまりにも」、「～のあまり」和名詞「余り」。

日文原句、繁中譯文和可選替代譯文均為第一方原創，採 MIT 授權。TSV 使用共用七欄格式：`id`、`set`、`genre`、`phenomenon`、`ja`、`zh_hant`、`zh_hant_alt`。

重跑評測：

```sh
cargo test -p faberline-nlp-translate --test ja_zh_eval --release --locked amari_negative -- --nocapture
```
