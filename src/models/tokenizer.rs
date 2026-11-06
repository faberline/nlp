use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, ensure};
use tokenizers::{Encoding, PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer};

pub(super) struct ModelTokenizer {
    tokenizer: Tokenizer,
    context: usize,
}

pub(super) struct ModelInput {
    pub encoding: Encoding,
    pub ids: Vec<i32>,
    pub mask: Vec<i32>,
}

impl ModelTokenizer {
    pub fn load(path: PathBuf, pad: &str, context: usize) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_file(&path)
            .map_err(|error| anyhow!("load tokenizer {}: {error}", path.display()))?;
        let pad_id = tokenizer.token_to_id(pad).context("missing pad token")?;
        tokenizer
            .with_truncation(None)
            .map_err(|error| anyhow!("{error}"))?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::Fixed(context),
            direction: PaddingDirection::Right,
            pad_id,
            pad_token: pad.into(),
            ..PaddingParams::default()
        }));
        Ok(Self { tokenizer, context })
    }

    pub fn encode(&self, text: &str) -> Result<ModelInput> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|error| anyhow!("{error}"))?;
        ensure!(
            encoding.len() == self.context,
            "text exceeds {} model tokens",
            self.context
        );
        let ids = encoding.get_ids().iter().map(|&id| id as i32).collect();
        let mask = encoding
            .get_attention_mask()
            .iter()
            .map(|&bit| bit as i32)
            .collect();
        Ok(ModelInput {
            encoding,
            ids,
            mask,
        })
    }
}
