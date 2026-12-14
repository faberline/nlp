# 「あまり＋否定動詞」開發評測資料

這份資料檢查「あまり」修飾否定動詞時，繁中是否保留「不太、不常、沒怎麼、沒什麼」一類語氣。它有 16 句開發資料：8 句目標句和 8 句對照句。兩組各有 8 句，全部標為 `dev`。

目標句涵蓋常體、敬體、過去否定、不同動詞、受詞和日常情境。對照句涵蓋一般否定、其他頻率表達、「あまりにも」的肯定句、「～のあまり」的程度表達，以及名詞「余り」。對照句用來檢查相近形式有不同意思。

## 資料來源

16 句日文、繁中主譯和可選替代譯文都是第一方原創，採 MIT 授權。資料沒有使用外部來源、既有示例或保留評測句。資料只含開發句，沒有測試句。繁中譯文不補入日文未明示的主體或情節。

資料檔：`amari_negative_dev_v1.tsv`

SHA-256：`acb9fd1d3f49b71f7dbac7ade08cab8f2cf722c49f7e01265536ad75b70f32a0`

## 評測結果

評測使用共用的 `parse_challenge`、`score_row` 和 `aggregate`。每列以空詞表和 CPU 翻譯器計分。結果只代表這個候選資料檔和當前引擎提交，不代表合併後主線結果。

| 分組 | n | chrF | 完全相同 |
| --- | ---: | ---: | ---: |
| `amari_negative` | 8 | 21.04 | 0/8 |
| `amari_negative_control` | 8 | 17.76 | 0/8 |

## 重跑

在 repo 根目錄設定指定工具鏈和隔離的 Cargo 輸出目錄，再執行：

```sh
export PATH=/Users/chrischeng/.rustup/toolchains/1.99.1-aarch64-apple-darwin/bin:$PATH
export RUSTUP_TOOLCHAIN=1.99.1-aarch64-apple-darwin
export CARGO_TARGET_DIR=/tmp/cargo-target/nlp-nlp-luna-amari1074-eval-9a9f
export CARGO_BUILD_BUILD_DIR=$CARGO_TARGET_DIR/build
cargo test -p faberline-nlp-translate --test ja_zh_eval amari_negative -- --nocapture
```

完整評測測試可用 release 模式重跑：

```sh
cargo test -p faberline-nlp-translate --test ja_zh_eval --release --locked -- --nocapture
```
