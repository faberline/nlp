mod coreml;
mod sample;

use std::{path::Path, time::Instant};

use anyhow::{Context, Result, ensure};
use objc2::rc::autoreleasepool;
use objc2_core_ml::MLComputeUnits;
use serde::Serialize;
use tokenizers::Tokenizer;

use crate::{coreml::Encoder, sample::Sample};

const SEQUENCE: usize = 192;

#[derive(Serialize, PartialEq)]
struct Match {
    id: String,
    chapter: u32,
    top_window: [usize; 2],
    first_hit_rank: usize,
}

#[derive(Serialize)]
struct Report {
    mode: String,
    gold_sha256: String,
    windows: usize,
    queries: usize,
    warmup_predictions: usize,
    repeats: usize,
    model_load_ms: f64,
    prediction_p50_ms: f64,
    prediction_p95_ms: f64,
    round_ms: Vec<f64>,
    hits_at_1: usize,
    hits_at_5: usize,
    mean_reciprocal_rank: f64,
    stable_rankings: bool,
    matches: Vec<Match>,
}

fn main() -> Result<()> {
    autoreleasepool(|_| run())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        (5..=6).contains(&args.len()),
        "usage: coreml-avl <cpu|ane|gpu> <model.mlmodelc> <tokenizer.json> <corpus> <gold.json> [repeats]"
    );
    let mode = args[0].to_str().context("invalid mode")?;
    let units = match mode {
        "cpu" => MLComputeUnits::CPUOnly,
        "ane" => MLComputeUnits::CPUAndNeuralEngine,
        "gpu" => MLComputeUnits::CPUAndGPU,
        _ => anyhow::bail!("unknown mode {mode}"),
    };
    let repeats = args
        .get(5)
        .map_or(Ok(5), |value| value.to_string_lossy().parse::<usize>())?;
    ensure!(repeats > 0, "repeats must be positive");
    let tokenizer = Tokenizer::from_file(&args[2]).map_err(anyhow::Error::msg)?;
    let pad = tokenizer
        .token_to_id("[PAD]")
        .context("missing pad token")? as i32;
    let sample = Sample::load(Path::new(&args[3]), Path::new(&args[4]))?;
    let inputs = sample
        .windows
        .iter()
        .map(|window| &window.text)
        .chain(sample.queries.iter().map(|query| &query.text))
        .map(|text| {
            let encoding = tokenizer
                .encode(text.as_str(), true)
                .map_err(anyhow::Error::msg)?;
            ensure!(
                encoding.len() <= SEQUENCE,
                "input exceeds {SEQUENCE} tokens"
            );
            let mut tokens = [pad; SEQUENCE];
            let mut mask = [0; SEQUENCE];
            for (position, token) in encoding.get_ids().iter().enumerate() {
                tokens[position] = *token as i32;
                mask[position] = 1;
            }
            coreml::input(&tokens, &mask)
        })
        .collect::<Result<Vec<_>>>()?;
    let start = Instant::now();
    let encoder = Encoder::load(Path::new(&args[1]), units)?;
    let model_load_ms = millis(start.elapsed());
    let warmup_predictions = 10.min(inputs.len());
    for input in &inputs[..warmup_predictions] {
        encoder.predict(input)?;
    }
    let mut timings = Vec::new();
    let mut round_ms = Vec::new();
    let mut matches = Vec::new();
    let mut stable_rankings = true;
    for round in 0..repeats {
        let start = Instant::now();
        let mut embeddings = Vec::with_capacity(inputs.len());
        for input in &inputs {
            let (mut vector, elapsed) = encoder.predict(input)?;
            timings.push(millis(elapsed));
            let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
            ensure!(norm.is_finite() && norm > 0.0, "invalid embedding norm");
            vector.iter_mut().for_each(|value| *value /= norm);
            embeddings.push(vector);
        }
        let ranked = rank(&sample, &embeddings)?;
        round_ms.push(millis(start.elapsed()));
        if round == 0 {
            matches = ranked;
        } else {
            stable_rankings &= matches == ranked;
        }
    }
    timings.sort_by(f64::total_cmp);
    let hits_at_1 = matches
        .iter()
        .filter(|entry| entry.first_hit_rank == 1)
        .count();
    let hits_at_5 = matches
        .iter()
        .filter(|entry| entry.first_hit_rank <= 5)
        .count();
    let mrr = matches
        .iter()
        .map(|entry| 1.0 / entry.first_hit_rank as f64)
        .sum::<f64>();
    let report = Report {
        mode: mode.into(),
        gold_sha256: sample.gold_sha256,
        windows: sample.windows.len(),
        queries: matches.len(),
        warmup_predictions,
        repeats,
        model_load_ms,
        prediction_p50_ms: timings[(timings.len() - 1) / 2],
        prediction_p95_ms: timings[(timings.len() * 95).div_ceil(100) - 1],
        round_ms,
        hits_at_1,
        hits_at_5,
        mean_reciprocal_rank: mrr / matches.len() as f64,
        stable_rankings,
        matches,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn millis(duration: std::time::Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn rank(sample: &Sample, embeddings: &[Vec<f32>]) -> Result<Vec<Match>> {
    let (windows, queries) = embeddings.split_at(sample.windows.len());
    sample
        .queries
        .iter()
        .zip(queries)
        .map(|(query, vector)| {
            let mut candidates: Vec<_> = sample
                .windows
                .iter()
                .zip(windows)
                .filter(|(window, _)| window.chapter == query.chapter)
                .map(|(window, embedding)| {
                    let score = embedding
                        .iter()
                        .zip(vector)
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                    (window, score)
                })
                .collect();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top = &candidates
                .first()
                .context("chapter has no candidates")?
                .0
                .span;
            let hit = candidates
                .iter()
                .position(|(window, _)| window.span.contains(&query.midpoint))
                .context("no window covers the annotated midpoint")?;
            Ok(Match {
                id: query.id.clone(),
                chapter: query.chapter,
                top_window: [top.start, top.end],
                first_hit_rank: hit + 1,
            })
        })
        .collect()
}
