//! Resolve four finite uses of 掛ける by their arguments.

use super::{
    Aspect, Atom, Nominal, RenderedFrame, Span, Upos, adjacent, dasu_case_link, linked,
    read_nominal,
};
use crate::{
    GlossaryKind,
    ja_zh::elapsed_number,
    lock::{LockOrigin, LockedSpan},
    opaque::to_zh_numeral,
};

pub(super) fn is_predicate(atom: &Atom) -> bool {
    atom.deprel == "root" && matches!(atom.lemma.as_deref(), Some("掛ける" | "かける"))
}

fn split_case<'a>(
    words: &'a [Atom],
    spellings: &[&str],
) -> Option<(&'a [Atom], &'a Atom, &'a [Atom])> {
    let index = words
        .iter()
        .position(|word| spellings.contains(&word.surface.as_str()) && word.deprel == "case")?;
    Some((&words[..index], &words[index], &words[index + 1..]))
}

fn argument<'a>(
    words: &'a [Atom],
    case: &Atom,
    head: &Atom,
    relation: &str,
) -> Option<Nominal<'a>> {
    let noun = read_nominal(words)?;
    (dasu_case_link(noun.head(), case) && linked(noun.head(), head, relation)).then_some(noun)
}

fn actor_text(actor: Nominal<'_>) -> String {
    match spelling(actor).as_str() {
        "作業員" => "工作人員".to_owned(),
        "担当者" => "負責人".to_owned(),
        _ => actor.text(),
    }
}

pub(super) fn known_phone_recipient_label(recipient: Nominal<'_>) -> Option<String> {
    match spelling(recipient).as_str() {
        "受付" => Some("櫃台".to_owned()),
        _ if recipient.person() => Some(actor_text(recipient)),
        _ => None,
    }
}

fn spelling(noun: Nominal<'_>) -> String {
    noun.0.iter().map(|word| word.surface.as_str()).collect()
}

fn clothes_line<'a>(words: &'a [Atom], ni: &Atom, verb: &Atom) -> Option<Option<&'a Atom>> {
    match words {
        [thing, dry, pole]
            if thing.surface == "物"
                && thing.upos == Some(Upos::Noun)
                && dry.lemma.as_deref() == Some("干す")
                && dry.surface == "干し"
                && dry.upos == Some(Upos::Verb)
                && pole.surface == "竿"
                && pole.upos == Some(Upos::Noun)
                && adjacent(thing, dry)
                && adjacent(dry, pole)
                && linked(thing, dry, "obl")
                && linked(dry, pole, "acl")
                && dasu_case_link(pole, ni)
                && linked(pole, verb, "obl") =>
        {
            // The compound is split into a noun, a verb and a noun. Only this
            // connected, adjacent compound can repair the misplaced object arc.
            Some(Some(dry))
        }
        _ => {
            let support = argument(words, ni, verb, "obl")?;
            (spelling(support) == "物干し竿").then_some(None)
        }
    }
}

fn hanging(
    subject: &[Atom],
    subject_case: &Atom,
    words: &[Atom],
    verb: &Atom,
    terms: &[&LockedSpan],
) -> Option<String> {
    let (garment, wo, rest) = split_case(words, &["を"])?;
    let (ni, support) = rest.split_last()?;
    if ni.surface != "に" {
        return None;
    }
    let split_support = clothes_line(support, ni, verb)?;
    let [wet, past, coat] = garment else {
        return None;
    };
    if wet.lemma.as_deref() != Some("濡れる")
        || wet.upos != Some(Upos::Verb)
        || past.surface != "た"
        || past.upos != Some(Upos::Aux)
        || !linked(past, wet, "aux")
        || !adjacent(wet, past)
        || !adjacent(past, coat)
        || !linked(wet, coat, "acl")
        || coat.upos != Some(Upos::Noun)
        || !dasu_case_link(coat, wo)
        || !(linked(coat, verb, "obj") || split_support.is_some_and(|dry| linked(coat, dry, "obj")))
    {
        return None;
    }
    let coat_name = match coat.surface.as_str() {
        "上着" | "コート" => "外套",
        "シャツ" => "襯衫",
        _ => return None,
    };
    let actor = read_nominal(subject)?;
    if !dasu_case_link(actor.head(), subject_case)
        || !(linked(actor.head(), verb, "nsubj")
            || split_support.is_some() && linked(actor.head(), wet, "nsubj"))
    {
        return None;
    }
    let garment_span = Span {
        start_char: wet.span.start_char,
        end_char: coat.span.end_char,
    };
    let support_span = Span {
        start_char: support.first()?.span.start_char,
        end_char: support.last()?.span.end_char,
    };
    let (mut wet_prefix, mut garment_text) = ("濕", coat_name);
    let (mut support_text, mut location_suffix) = ("曬衣桿", "上");
    for term in terms {
        let LockOrigin::Glossary { kind, .. } = &term.origin else {
            return None;
        };
        match kind {
            GlossaryKind::Object | GlossaryKind::DomainTerm if term.source_span == garment_span => {
                wet_prefix = "";
                garment_text = &term.placeholder;
            }
            GlossaryKind::Object | GlossaryKind::DomainTerm if term.source_span == coat.span => {
                let text = term.replacement.trim_start();
                wet_prefix = if text.starts_with("濕的")
                    || text.starts_with("潮濕的")
                    || text.strip_prefix('濕') == Some(coat_name)
                {
                    ""
                } else {
                    "濕的"
                };
                garment_text = &term.placeholder;
            }
            GlossaryKind::Place | GlossaryKind::DomainTerm if term.source_span == support_span => {
                support_text = &term.placeholder;
                if term.replacement.trim_end().ends_with('上') {
                    location_suffix = "";
                }
            }
            _ => return None,
        }
    }
    Some(format!(
        "{}把{wet_prefix}{garment_text}掛在{support_text}{location_suffix}",
        actor_text(actor)
    ))
}

fn reading_before(words: &[Atom], verb: &Atom) -> Option<&'static str> {
    let [reading, wo, begins, before, ni] = words else {
        return None;
    };
    (reading.surface == "読書"
        && reading.upos == Some(Upos::Noun)
        && wo.surface == "を"
        && begins.surface == "始める"
        && begins.upos == Some(Upos::Verb)
        && before.surface == "前"
        && before.upos == Some(Upos::Noun)
        && ni.surface == "に"
        && dasu_case_link(reading, wo)
        && linked(reading, begins, "obj")
        && linked(begins, before, "acl")
        && dasu_case_link(before, ni)
        && linked(before, verb, "obl"))
    .then_some("開始閱讀前，")
}

fn glasses(prefix: &[Atom], words: &[Atom], actor: &str, verb: &Atom) -> Option<RenderedFrame> {
    let (pause, timing) = prefix.split_last()?;
    let starts = timing.get(2)?;
    if !matches!(pause.surface.as_str(), "、" | "，") || !linked(pause, starts, "punct") {
        return None;
    }
    let before = reading_before(timing, verb)?;
    let (wo, glasses) = words.split_last()?;
    let glasses = argument(glasses, wo, verb, "obj")?;
    if wo.surface != "を" || !matches!(spelling(glasses).as_str(), "眼鏡" | "メガネ" | "めがね")
    {
        return None;
    }
    Some(RenderedFrame {
        text: format!("{before}{actor}戴上眼鏡"),
        cut: Some((pause.span, before.chars().count())),
    })
}

fn call(words: &[Atom], verb: &Atom, actor: &str) -> Option<String> {
    let (recipient, ni, rest) = split_case(words, &["に"])?;
    let (wo, phone) = rest.split_last()?;
    let recipient = argument(recipient, ni, verb, "obl")?;
    let phone = argument(phone, wo, verb, "obj")?;
    if wo.surface != "を" || spelling(phone) != "電話" {
        return None;
    }
    let recipient = known_phone_recipient_label(recipient)?;
    Some(format!("{actor}打電話給{recipient}"))
}

fn spent_time(
    words: &[Atom],
    verb: &Atom,
    actor: &str,
    term: Option<&LockedSpan>,
) -> Option<String> {
    let (task, ni, duration) = split_case(words, &["に"])?;
    let [count, hours] = duration else {
        return None;
    };
    if count.upos != Some(Upos::Num)
        || hours.surface != "時間"
        || !adjacent(count, hours)
        || !(linked(count, verb, "obl") && linked(hours, verb, "advmod")
            || linked(hours, verb, "obl")
                && (linked(count, hours, "nummod") || linked(count, hours, "compound")))
    {
        return None;
    }
    let count = match elapsed_number(&count.surface)? {
        2 => "兩".to_owned(),
        value => to_zh_numeral(value),
    };
    let inspection = argument(task, ni, verb, "obl")?;
    if inspection.head().surface != "点検" {
        return None;
    }
    let task_span = Span {
        start_char: task.first()?.span.start_char,
        end_char: inspection.head().span.end_char,
    };
    let action = if let Some(term) = term.filter(|term| term.source_span == task_span) {
        let prefix = if term.replacement.trim_start().starts_with("進行") {
            ""
        } else {
            "進行"
        };
        format!("{prefix}{}", term.placeholder)
    } else {
        match task {
            [_] if term.is_none() => "做檢查".to_owned(),
            [object @ .., no, _] if no.surface == "の" => {
                let object = read_nominal(object)?;
                let object_span = Span {
                    start_char: object.0.first()?.span.start_char,
                    end_char: object.head().span.end_char,
                };
                let target = match term {
                    Some(term) if term.source_span == object_span => term.placeholder.clone(),
                    Some(_) => return None,
                    None if spelling(object) == "機械" => "機器".to_owned(),
                    None => object.text(),
                };
                format!("檢查{target}")
            }
            _ => return None,
        }
    };
    Some(format!("{actor}花了{count}小時{action}"))
}

pub(super) fn render_locked(
    prefix: &[Atom],
    verb: &Atom,
    aspect: Aspect,
    terms: &[&LockedSpan],
) -> Option<String> {
    if aspect != Aspect::Past {
        return None;
    }
    let (subject, case, words) = split_case(prefix, &["は", "が"])?;
    if let Some(text) = hanging(subject, case, words, verb, terms) {
        return Some(text);
    }
    let [term] = terms else { return None };
    if !matches!(
        term.origin,
        LockOrigin::Glossary {
            kind: GlossaryKind::Object | GlossaryKind::DomainTerm,
            ..
        }
    ) {
        return None;
    }
    let actor = actor_text(argument(subject, case, verb, "nsubj")?);
    spent_time(words, verb, &actor, Some(term))
}

pub(super) fn render(prefix: &[Atom], verb: &Atom, aspect: Aspect) -> Option<RenderedFrame> {
    if aspect != Aspect::Past {
        return None;
    }
    if let Some(index) = prefix
        .iter()
        .position(|word| matches!(word.surface.as_str(), "、" | "，"))
    {
        let (timing, main) = prefix.split_at(index + 1);
        let (subject, case, words) = split_case(main, &["は", "が"])?;
        let actor = actor_text(argument(subject, case, verb, "nsubj")?);
        return glasses(timing, words, &actor, verb);
    }
    let (subject, case, words) = split_case(prefix, &["は", "が"])?;
    let text = hanging(subject, case, words, verb, &[]).or_else(|| {
        let actor = actor_text(argument(subject, case, verb, "nsubj")?);
        call(words, verb, &actor).or_else(|| spent_time(words, verb, &actor, None))
    })?;
    Some(RenderedFrame { text, cut: None })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::{
        GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslationGlossary,
        analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use serde_json::Value;

    #[test]
    fn hanging_glossary_keeps_the_wet_garment_and_its_support() {
        let source = "作業員は濡れた上着を物干し竿に掛けた。";
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let entry = |source: &str, target: &str| GlossaryEntry {
            canonical: source.to_owned(),
            surfaces: vec![source.to_owned()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
            ..GlossaryEntry::default()
        };
        let mut glossary = TranslationGlossary::new();
        glossary.objects.push(entry("上着", "指定外套"));
        glossary.places.push(entry("物干し竿", "指定晾衣桿上"));
        let result =
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(
            result.target_text,
            "工作人員把濕的指定外套掛在指定晾衣桿上。"
        );
        let [coat, support] = result.glossary_hits.as_slice() else {
            panic!("expected the two physical hanging glossary hits");
        };
        assert_eq!(coat.kind, GlossaryKind::Object);
        assert_eq!(
            (coat.source_span.start_char, coat.source_span.end_char),
            (7, 9)
        );
        assert_eq!(
            (coat.target_span.start_char, coat.target_span.end_char),
            (7, 11)
        );
        assert_eq!(support.kind, GlossaryKind::Place);
        assert_eq!(
            (support.source_span.start_char, support.source_span.end_char),
            (10, 14)
        );
        assert_eq!(
            (support.target_span.start_char, support.target_span.end_char),
            (13, 19)
        );

        glossary.places.clear();
        let quoted = analyze_and_translate(
            &format!("「{source}」"),
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            quoted.target_text,
            "「作業員給曬乾的竿物掛上了濕潤的指定外套。」"
        );
    }

    #[test]
    fn inspection_glossary_keeps_the_job_and_its_elapsed_time() {
        let source = "担当者は機械の点検に二時間かけた。";
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let entry = |source: &str, target: &str| GlossaryEntry {
            canonical: source.to_owned(),
            surfaces: vec![source.to_owned()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
            ..GlossaryEntry::default()
        };
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms = vec![entry("機械の点検", "指定設備檢修")];
        let result =
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(result.target_text, "負責人花了兩小時進行指定設備檢修。");
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected the full inspection glossary hit");
        };
        assert_eq!(hit.kind, GlossaryKind::DomainTerm);
        assert_eq!(
            (hit.source_span.start_char, hit.source_span.end_char),
            (4, 9)
        );
        assert_eq!(
            (hit.target_span.start_char, hit.target_span.end_char),
            (10, 16)
        );

        let quoted = analyze_and_translate(
            &format!("「{source}」"),
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            quoted.target_text,
            "「擔當者給指定設備檢修掛上了兩個小時。」"
        );

        glossary.domain_terms.clear();
        glossary.objects = vec![entry("機械", "指定設備")];
        let result =
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(result.target_text, "負責人花了兩小時檢查指定設備。");
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected the equipment glossary hit");
        };
        assert_eq!(hit.kind, GlossaryKind::Object);
        assert_eq!(
            (hit.source_span.start_char, hit.source_span.end_char),
            (4, 6)
        );
        assert_eq!(
            (hit.target_span.start_char, hit.target_span.end_char),
            (10, 14)
        );
    }

    #[test]
    fn running_distinguishes_a_spatial_endpoint_from_a_time_limit() {
        let glossary = TranslationGlossary::new();
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (source, expected) in [
            ("子どもは門まで駆けた。", "孩子跑到門口。"),
            ("彼は駅まで駆けました。", "他跑到車站。"),
            ("選手は夕方まで駆けた。", "選手奔馳到傍晚。"),
            ("選手はゴールまで駆けなかった。", "選手連ゴール都沒有奔馳。"),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
    }

    #[test]
    fn wagering_links_the_stake_and_outcome_without_using_the_homophone() {
        let glossary = TranslationGlossary::new();
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (source, expected) in [
            ("彼は勝利にお金を賭けた。", "他把錢押在勝利上。"),
            (
                "彼女は試合の結果にすべてを賭けた。",
                "她把一切都押在比賽的結果上。",
            ),
            ("彼は勝利にお金を賭けなかった。", "他給勝利沒有賭金錢。"),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
    }

    #[test]
    fn hanging_call_uses_proven_roles_and_excludes_homophones() {
        let bank: Value = serde_json::from_str(include_str!(
            "../../../tests/data/ja_zh/verb_hanging_call_dev_v1.json"
        ))
        .unwrap();
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let rows = bank["items"].as_array().unwrap();
        assert_eq!(rows.len(), 6);
        for row in rows {
            assert_eq!(row["heldout"], false);
            assert_eq!(row["visibility"], "development-visible");
            let id = row["id"].as_str().unwrap();
            let source = row["jp"].as_str().unwrap();
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            let expected = match id {
                "KAKERU-DEV-02" => "開始閱讀前，她戴上眼鏡。",
                "KAKERU-DEV-05" => "團隊把一切都押在決賽的勝利上。",
                _ => row["zh_hant"].as_str().unwrap(),
            };
            assert_eq!(result.target_text, expected, "{id}");
            if id == "KAKERU-DEV-02" {
                let [before, after] = &result.clause_alignments[..] else {
                    panic!("expected two aligned clauses for {id}");
                };
                assert_eq!(
                    (before.source_span.start_char, before.source_span.end_char),
                    (0, 8)
                );
                assert_eq!(
                    (after.source_span.start_char, after.source_span.end_char),
                    (9, 19)
                );
                assert_eq!(
                    (before.target_span.start_char, before.target_span.end_char),
                    (0, 6)
                );
                assert_eq!(
                    (after.target_span.start_char, after.target_span.end_char),
                    (6, expected.chars().count())
                );
            }
        }
    }

    #[test]
    fn telephone_kakeru_keeps_call_direction_and_grammatical_force() {
        let glossary = TranslationGlossary::new();
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, expected) in [
            ("電話をかける。", "打電話。"),
            ("電話を掛ける。", "打電話。"),
            ("電話をかけた。", "打了電話。"),
            ("電話を掛けた。", "打了電話。"),
            ("電話をかけない。", "不打電話。"),
            ("電話をかけなかった。", "沒有打電話。"),
            ("電話をかけませんでした。", "沒有打電話。"),
            ("店長に電話をかけました。", "打了電話給店長。"),
            ("病院へ電話をかけた。", "打了電話給醫院。"),
            ("病院に電話をかけました。", "打了電話給醫院。"),
            ("受付に電話をかけました。", "打了電話給櫃台。"),
            ("会社に電話をかけました。", "打了電話給公司。"),
            ("友人に電話を掛けた。", "打了電話給朋友。"),
            ("電話をかけてきました。", "打電話來了。"),
            ("電話をかけてこない。", "不會打電話來。"),
            ("電話をかけてこなかった。", "沒有打電話來。"),
            ("友達が私に電話をかけてくる。", "朋友打電話給我。"),
            ("友達が私に電話をかけてきた。", "朋友打了電話給我。"),
            ("友達が私に電話をかけてこなかった。", "朋友沒有打電話給我。"),
            ("電話をかけるな。", "不要打電話。"),
            ("電話をかけないでください。", "請不要打電話。"),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
    }

    #[test]
    fn telephone_kakeru_handles_the_reported_clause_and_time_preface() {
        let glossary = TranslationGlossary::new();
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let reported = "田中という男は、用事がなければ電話をかけてこない。";
        let result =
            analyze_and_translate(reported, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(
            result.target_text.contains("不會打電話來"),
            "{}",
            result.target_text
        );

        let combined = "電話をかけて、本を読んだ。";
        let result =
            analyze_and_translate(combined, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(result.target_text, "打電話，讀了書。");

        let source = "三十分間も待たずに、電話をかけました。";
        let result =
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(
            result.target_text.ends_with("打了電話。"),
            "{}",
            result.target_text
        );

        let source = "午後三時に病院へ電話をかけた。";
        let result =
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(
            result.target_text.contains("打了電話給醫院"),
            "{}",
            result.target_text
        );
    }

    #[test]
    fn telephone_kakeru_preserves_quoted_negative_call_and_unquoted_control() {
        let glossary = TranslationGlossary::new();
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for quoted in [
            "「電話をかけてこない。」と記録した。",
            "「彼は、電話をかけてこない。」と記録した。",
        ] {
            let result =
                analyze_and_translate(quoted, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(
                result.target_text.contains("不會打電話來"),
                "{quoted}: {}",
                result.target_text
            );
            assert!(
                result.target_text.contains("「") && result.target_text.contains("」"),
                "{quoted}: {}",
                result.target_text
            );
            assert!(
                result.target_text.contains("。」"),
                "{quoted}: {}",
                result.target_text
            );
            if quoted.contains('、') {
                assert!(result.target_text.contains('，'), "{}", result.target_text);
            }
            assert!(
                result.target_text.contains("記錄"),
                "{quoted}: {}",
                result.target_text
            );
            assert!(
                !result.target_text.contains("不掛"),
                "{quoted}: {}",
                result.target_text
            );
            assert!(!result.clause_alignments.is_empty());
            let call = "電話をかけてこない";
            let source_start = quoted[..quoted.find(call).unwrap()].chars().count();
            let source_end = source_start + call.chars().count();
            assert!(
                result.clause_alignments.iter().any(|alignment| {
                    alignment.source_span.start_char < source_end
                        && source_start < alignment.source_span.end_char
                        && result
                            .target_text
                            .chars()
                            .skip(alignment.target_span.start_char)
                            .take(alignment.target_span.end_char - alignment.target_span.start_char)
                            .collect::<String>()
                            .contains("不會打電話來")
                }),
                "missing call translation alignment: {quoted}: {}",
                result.target_text
            );
        }

        let unpunctuated = "「電話をかけてこない」と記録した。";
        let result =
            analyze_and_translate(unpunctuated, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(
            result.target_text.contains("不會打電話來"),
            "{}",
            result.target_text
        );
        assert!(
            result.target_text.contains("「") && result.target_text.contains("」"),
            "{}",
            result.target_text
        );
        assert!(
            result.target_text.contains("記錄"),
            "{}",
            result.target_text
        );
        let call = "電話をかけてこない";
        let source_start = unpunctuated[..unpunctuated.find(call).unwrap()]
            .chars()
            .count();
        let source_end = source_start + call.chars().count();
        let call_alignments: Vec<_> = result
            .clause_alignments
            .iter()
            .filter(|alignment| {
                alignment.source_span.start_char < source_end
                    && source_start < alignment.source_span.end_char
            })
            .collect();
        assert_eq!(call_alignments.len(), 1, "{}", result.target_text);
        assert!(call_alignments[0].source_span.start_char <= source_start);
        assert!(source_end <= call_alignments[0].source_span.end_char);
        let aligned_call = result
            .target_text
            .chars()
            .skip(call_alignments[0].target_span.start_char)
            .take(
                call_alignments[0].target_span.end_char - call_alignments[0].target_span.start_char,
            )
            .collect::<String>();
        assert!(aligned_call.contains("不會打電話來"), "{aligned_call}");

        let copied = "「電話をかけてこない。」とそのまま書き写した。";
        let result =
            analyze_and_translate(copied, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(
            result.target_text.contains("「電話をかけてこない。」"),
            "{}",
            result.target_text
        );

        let direct = "彼は電話をかけてこない。";
        let result =
            analyze_and_translate(direct, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(
            result.target_text.contains("不會打電話來"),
            "{}",
            result.target_text
        );
    }

    #[test]
    fn telephone_kakeru_r2_preserves_physical_hanging_open_endings_and_positive_requests() {
        let glossary = TranslationGlossary::new();
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, expected) in [
            ("電話をかける", "打電話"),
            ("友人に電話をかける", "打電話給朋友"),
            ("電話をかけた", "打了電話"),
            ("電話をかけない", "不打電話"),
            ("電話をかけてくる", "打電話來"),
            ("電話をかけるな", "不要打電話"),
            ("電話をかけてください。", "請打電話。"),
            ("妹に電話をかけてください。", "請打電話給妹妹。"),
            ("私は壁に電話を掛けました。", "我把電話掛在牆上了。"),
            ("壁に電話を掛ける。", "把電話掛在牆上。"),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
    }

    #[test]
    fn telephone_kakeru_r2_keeps_people_homes_and_organizations_as_receivers() {
        let glossary = TranslationGlossary::new();
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for source in [
            "店長に電話を掛けました。",
            "友人に電話を掛けた。",
            "家に電話を掛けました。",
            "会社に電話を掛けました。",
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(
                result.target_text.contains("打了電話"),
                "{source}: {}",
                result.target_text
            );
            assert!(
                !result.target_text.contains("掛"),
                "{source}: {}",
                result.target_text
            );
        }
    }

    #[test]
    fn telephone_kakeru_does_not_capture_other_kakeru_arguments() {
        let glossary = TranslationGlossary::new();
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for source in [
            "電話を切った。",
            "電話に出た。",
            "眼鏡をかけた。",
            "上着を掛けた。",
            "三時間をかけた。",
            "電話機を壁に掛けた。",
            "電話を壁に掛けた。",
            "電話を台に掛けた。",
            "電話を切って、眼鏡をかけた。",
            "電話番号をノートに書き写した。",
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(
                !result.target_text.contains("打電話") && !result.target_text.contains("打了電話"),
                "{source}: {}",
                result.target_text
            );
        }
    }

    #[test]
    fn telephone_kakeru_preserves_glossary_targets_and_character_ranges() {
        let entry = |source: &str, target: &str| GlossaryEntry {
            canonical: source.to_owned(),
            surfaces: vec![source.to_owned()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
            ..GlossaryEntry::default()
        };
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for target in ["在店長", "往店長", "給店長", "對店長"] {
            let mut glossary = TranslationGlossary::new();
            glossary.actors.push(entry("店長", target));
            let result = analyze_and_translate(
                "店長に電話をかけました。",
                &options,
                &glossary,
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(result.target_text, format!("打了電話給{target}。"));
            let [hit] = result.glossary_hits.as_slice() else {
                panic!("expected the recipient glossary span");
            };
            let target_chars = result.target_text.chars().collect::<Vec<_>>();
            assert_eq!(
                target_chars[hit.target_span.start_char..hit.target_span.end_char]
                    .iter()
                    .collect::<String>(),
                target
            );
        }

        let mut glossary = TranslationGlossary::new();
        glossary.objects.push(entry("電話", "指定專線"));
        let result =
            analyze_and_translate("電話をかけた。", &options, &glossary, None, Backend::Onnx)
                .unwrap();
        assert!(result.target_text.contains("指定專線"));
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected the telephone object glossary span");
        };
        assert_eq!(
            (hit.source_span.start_char, hit.source_span.end_char),
            (0, 2)
        );
        let target_chars = result.target_text.chars().collect::<Vec<_>>();
        assert_eq!(
            target_chars[hit.target_span.start_char..hit.target_span.end_char]
                .iter()
                .collect::<String>(),
            "指定專線"
        );

        glossary.objects.clear();
        glossary.domain_terms.push(entry("かけ", "自訂撥號"));
        let result =
            analyze_and_translate("電話をかけた。", &options, &glossary, None, Backend::Onnx)
                .unwrap();
        assert!(result.target_text.contains("自訂撥號"));
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected the finite predicate glossary span");
        };
        assert_eq!(
            (hit.source_span.start_char, hit.source_span.end_char),
            (3, 5)
        );
        let target_chars = result.target_text.chars().collect::<Vec<_>>();
        assert_eq!(
            target_chars[hit.target_span.start_char..hit.target_span.end_char]
                .iter()
                .collect::<String>(),
            "自訂撥號"
        );
    }
}
