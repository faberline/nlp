//! Statistical inputs remain sources rather than agents or destinations.

use faberline_nlp::Span;

use super::{
    Agreement, RoleMode, RoleVoice, Word, coordinated_passive::written_head, envelope, nominal,
    part, predicate, tokenize,
};
use crate::lock::SpanLockTable;

struct SourcePhrase {
    phrase: Span,
    input: Span,
}

struct Calculation {
    result: Span,
    action: Span,
    source: SourcePhrase,
}

struct Estimate {
    purpose: Span,
    self_employed: Span,
    family_workers: Span,
    industries: Span,
}

struct DataUse {
    estimate: Estimate,
    actor: Span,
    action: Span,
    data: Span,
    employment: Span,
    hours: Span,
    source: SourcePhrase,
}

fn source_phrase(words: &[Word<'_>]) -> Option<SourcePhrase> {
    let [from, input @ ..] = words else {
        return None;
    };
    if from.lower != "from" {
        return None;
    }
    nominal(input)?;
    Some(SourcePhrase {
        phrase: envelope(words),
        input: envelope(input),
    })
}

fn calculate(words: &[Word<'_>]) -> Option<Calculation> {
    let mut frames = (1..words.len()).filter_map(|at| {
        let result = nominal(&words[..at])?;
        let head = written_head(words, at, result.agreement)?;
        if head.mode != RoleMode::Present || head.lemma != "calculate" {
            return None;
        }
        Some(Calculation {
            result: envelope(&words[..at]),
            action: envelope(&words[at..head.end]),
            source: source_phrase(&words[head.end..])?,
        })
    });
    let proof = frames.next()?;
    frames.next().is_none().then_some(proof)
}

fn named(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

fn estimate(words: &[Word<'_>]) -> Option<Estimate> {
    let [to, estimate, hours, worked, by, scope @ ..] = words else {
        return None;
    };
    if to.lower != "to"
        || estimate.lower != "estimate"
        || hours.lower != "hours"
        || worked.lex.lemma.as_deref() != Some("work")
        || by.lower != "by"
    {
        return None;
    }
    let at = scope.iter().position(|word| word.lower == "for")?;
    let (workers, for_industries) = scope.split_at(at);
    let industries = &for_industries[1..];
    nominal(industries)?;
    let join = workers.iter().position(|word| word.lower == "and")?;
    let (independent, coordinated) = workers.split_at(join);
    let family = &coordinated[1..];
    if !named(independent, "unincorporated self-employed") || nominal(family)?.head != "worker" {
        return None;
    }
    Some(Estimate {
        purpose: envelope(words),
        self_employed: envelope(independent),
        family_workers: envelope(family),
        industries: envelope(industries),
    })
}

fn use_data(words: &[Word<'_>]) -> Option<DataUse> {
    let boundary = words.iter().position(|word| word.lower == ",")?;
    let estimate = estimate(&words[..boundary])?;
    let clause = &words[boundary + 1..];
    let marker = clause.iter().position(|word| word.lower == "from")?;
    let origin = source_phrase(&clause[marker..])?;
    let main = &clause[..marker];

    let mut frames = (1..main.len()).filter_map(|at| {
        let actor = nominal(&main[..at])?;
        // The final S of a written initialism is part of its name.
        let agreement = match &main[..at] {
            [word]
                if word.original.len() > 1
                    && word.original.bytes().all(|byte| byte.is_ascii_uppercase()) =>
            {
                Agreement::Unknown
            }
            _ => actor.agreement,
        };
        let action = predicate(main, at, agreement, false)?;
        if action.voice != RoleVoice::Active
            || action.mode != RoleMode::Present
            || action.negative
            || action.lemma != "use"
        {
            return None;
        }
        let data = &main[action.end..];
        let (noun, items) = data.split_last()?;
        if noun.lower != "data" {
            return None;
        }
        let join = items.iter().position(|word| word.lower == "and")?;
        let (employment, coordinated) = items.split_at(join);
        nominal(employment)?;
        let hours = &coordinated[1..];
        let (worked, modifiers) = hours.split_last()?;
        if worked.lex.lemma.as_deref() != Some("work")
            || !modifiers.last().is_some_and(|word| word.lower == "hours")
            || !modifiers.iter().all(Word::modifier)
        {
            return None;
        }
        Some((
            envelope(&main[..at]),
            envelope(&main[at..action.end]),
            envelope(data),
            envelope(employment),
            envelope(hours),
        ))
    });
    let (actor, action, data, employment, hours) = frames.next()?;
    if frames.next().is_some() {
        return None;
    }
    Some(DataUse {
        estimate,
        actor,
        action,
        data,
        employment,
        hours,
        source: origin,
    })
}

fn term<'a>(source: &str, span: Span, reviewed: &[(&str, &'a str)]) -> Option<&'a str> {
    let written = part(source, span)?;
    reviewed
        .iter()
        .find_map(|(en, zh)| written.eq_ignore_ascii_case(en).then_some(*zh))
}

fn input(source: &str, proof: &SourcePhrase) -> Option<&'static str> {
    if !part(source, proof.phrase)?.starts_with("from ") {
        return None;
    }
    term(
        source,
        proof.input,
        &[
            ("other statistical measures", "其他統計指標"),
            ("the CPS", "現行人口調查"),
        ],
    )
}

fn render_calculation(source: &str, proof: Calculation) -> Option<String> {
    let statistics = term(
        source,
        proof.result,
        &[("derived statistics", "衍生統計數值")],
    )?;
    let calculation = term(source, proof.action, &[("are calculated", "計算得出")])?;
    let origin = input(source, &proof.source)?;
    Some(format!("{statistics}由{origin}{calculation}。"))
}

fn render_use(source: &str, proof: DataUse) -> Option<String> {
    let estimate = proof.estimate;
    let actor = term(source, proof.actor, &[("BLS", "勞工統計局")])?;
    let usage = term(source, proof.action, &[("uses", "使用")])?;
    let trades = term(
        source,
        estimate.industries,
        &[("more detailed industries", "更細分產業")],
    )?;
    let first_workers = term(
        source,
        estimate.self_employed,
        &[("unincorporated self-employed", "未成立法人的自營工作者")],
    )?;
    let second_workers = term(
        source,
        estimate.family_workers,
        &[("unpaid family workers", "無酬家庭工作者")],
    )?;
    let employment = term(source, proof.employment, &[("employment", "就業")])?;
    let hours = term(
        source,
        proof.hours,
        &[("average weekly hours worked", "平均每週工時")],
    )?;
    let origin = input(source, &proof.source)?;
    debug_assert!(estimate.purpose.end_char <= proof.actor.start_char);
    debug_assert_eq!(proof.data.start_char, proof.employment.start_char);
    Some(format!(
        "為估計{trades}中{first_workers}及{second_workers}的工作時數，{actor}{usage}{origin}的{employment}與{hours}資料。"
    ))
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() || !source.ends_with('.') || !source.contains(" from ") {
        return None;
    }
    let words = tokenize(source)?;
    if words.first()?.lower == "to" {
        render_use(source, use_data(&words)?)
    } else {
        render_calculation(source, calculate(&words)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        TargetVariant, TranslateOptions, TranslationGlossary, TranslationTrack,
        analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;

    fn asserted_span(source: &str, actual: Span, annotation: &serde_json::Value) {
        assert_eq!(
            actual.start_char,
            annotation["start"].as_u64().unwrap() as usize
        );
        assert_eq!(
            actual.end_char,
            annotation["end"].as_u64().unwrap() as usize
        );
        assert_eq!(part(source, actual), annotation["text"].as_str());
    }

    #[test]
    fn public_statistics_keep_provenance_and_estimating_scope() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/en_zh/statistical_sources_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        for case in fixture["cases"].as_array().unwrap() {
            let text = case["source_text"].as_str().unwrap();
            let words = tokenize(text).unwrap();
            let annotation = &case["source_spans"];
            if case["id"] == "DERIVED-CENSUS-01" {
                let proof = calculate(&words).expect("calculation with a named source");
                asserted_span(text, proof.result, &annotation["patient"]);
                asserted_span(text, proof.action, &annotation["predicate"]);
                asserted_span(text, proof.source.phrase, &annotation["source"]);
            } else {
                let proof = use_data(&words).expect("data use with a stated estimating purpose");
                asserted_span(text, proof.estimate.purpose, &annotation["purpose"]);
                asserted_span(text, proof.actor, &annotation["actor"]);
                asserted_span(text, proof.action, &annotation["predicate"]);
                asserted_span(text, proof.data, &annotation["data"]);
                asserted_span(text, proof.source.phrase, &annotation["source"]);
                assert_eq!(
                    part(text, proof.estimate.self_employed),
                    Some("unincorporated self-employed")
                );
                assert_eq!(
                    part(text, proof.estimate.family_workers),
                    Some("unpaid family workers")
                );
                assert_eq!(
                    part(text, proof.estimate.industries),
                    Some("more detailed industries")
                );
            }
            let run = |hint| {
                let mut options = TranslateOptions::new(TargetVariant::ZhHant);
                options.source_hint = hint;
                analyze_and_translate(
                    text,
                    &options,
                    &TranslationGlossary::new(),
                    None,
                    Backend::Onnx,
                )
                .unwrap()
            };
            let auto = run(None);
            let explicit = run(Some(TargetVariant::EnUs));
            assert_eq!(
                serde_json::to_value(&auto).unwrap(),
                serde_json::to_value(&explicit).unwrap()
            );
            assert_eq!(auto.track, TranslationTrack::VariantRule);
            assert_eq!(
                auto.target_text,
                case["reference_zh_Hant"].as_str().unwrap()
            );
        }
    }
}
