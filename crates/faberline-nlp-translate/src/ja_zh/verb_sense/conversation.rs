//! Render ordinary 話をする and 話す with a proven partner or recipient.

use super::{
    Aspect, Atom, Upos, adjacent, aspect, core_non_punct, linked, negative_past, read_nominal,
    record,
};

fn recover_companion(prefix: &[Atom], action: &Atom) -> Option<Vec<Atom>> {
    let index = prefix.windows(3).position(|words| {
        matches!(words, [friend, copula, fused]
            if friend.surface == "友" && copula.surface == "だ" && fused.surface == "ちと"
                && friend.upos == Some(Upos::Noun) && copula.upos == Some(Upos::Aux)
                && fused.upos == Some(Upos::Adv)
                && adjacent(friend, copula) && adjacent(copula, fused)
                && linked(copula, friend, "cop")
                && linked(friend, action, "advcl") && linked(fused, action, "advmod")
                && fused.span.end_char == fused.span.start_char + 2)
    })?;
    let [friend, _, fused] = &prefix[index..index + 3] else {
        return None;
    };
    let mut noun = friend.clone();
    noun.surface = "友達".to_owned();
    noun.deprel = "obl".to_owned();
    noun.span.end_char = fused.span.start_char + 1;
    let mut case = fused.clone();
    case.surface = "と".to_owned();
    case.upos = Some(Upos::Adp);
    case.deprel = "case".to_owned();
    case.head = noun.doc_tok_idx;
    case.span.start_char = noun.span.end_char;
    let mut restored = prefix.to_vec();
    // In the split parse, an immediately preceding location can be attached
    // to 友 rather than to the conversation.
    if let [.., place, marker] = &mut restored[..index]
        && marker.surface == "で"
        && linked(marker, place, "case")
        && linked(place, friend, "obl")
    {
        place.head = action.doc_tok_idx;
    }
    restored.splice(index..index + 3, [noun, case]);
    Some(restored)
}

pub(in crate::ja_zh) fn plain(atoms: &[Atom]) -> Option<String> {
    if atoms.iter().any(|atom| atom.is_locked) {
        return None;
    }
    let body = core_non_punct(atoms);
    let [period] = &atoms[body.len()..] else {
        return None;
    };
    if period.surface != "。" {
        return None;
    }
    let root = body.iter().position(|atom| atom.deprel == "root")?;
    let action = &body[root];
    let lemma = action.lemma.as_deref().unwrap_or(&action.surface);
    let prefix = match (lemma, &body[..root]) {
        ("話す", prefix) => prefix,
        ("する", [prefix @ .., talk, object])
            if talk.surface == "話"
                && talk.upos == Some(Upos::Noun)
                && linked(talk, action, "obj")
                && object.surface == "を"
                && linked(object, talk, "case")
                && adjacent(talk, object)
                && adjacent(object, action) =>
        {
            prefix
        }
        _ => return None,
    };
    let mut actor = None;
    let mut place = None;
    let mut manner = None;
    let mut listener = None;
    let restored = recover_companion(prefix, action);
    let mut rest = restored.as_deref().unwrap_or(prefix);
    while !rest.is_empty() {
        if let [first, remaining @ ..] = rest
            && first.surface == "ゆっくり"
            && first.upos == Some(Upos::Adv)
            && linked(first, action, "advmod")
        {
            record(&mut manner, "慢慢地")?;
            rest = remaining;
            continue;
        }
        let end = rest
            .iter()
            .position(|atom| atom.deprel == "case" && atom.surface != "の")?;
        let noun = read_nominal(&rest[..end])?;
        let marker = &rest[end];
        let head = noun.head();
        if !adjacent(head, marker) || !linked(marker, head, "case") {
            return None;
        }
        match marker.surface.as_str() {
            "は" | "が" if linked(head, action, "nsubj") => record(&mut actor, noun.text())?,
            "で" if linked(head, action, "obl") && noun.place() => {
                record(&mut place, noun.text())?
            }
            "と" | "に" if linked(head, action, "obl") && noun.person() => {
                record(&mut listener, (noun.text(), marker.surface.as_str()))?;
            }
            _ => return None,
        }
        rest = &rest[end + 1..];
    }
    let (listener, case) = listener?;
    let reciprocal = case == "と";
    if reciprocal && lemma == "話す" {
        return None;
    }
    let tail = &body[root + 1..];
    let spoken = if reciprocal { "聊天" } else { "說話" };
    let (leading, words) = match (reciprocal, aspect(action, tail)) {
        (_, Some(Aspect::Plain)) => ("", spoken),
        (true, Some(Aspect::Past)) => ("", "聊了天"),
        (false, Some(Aspect::Past)) => ("", "說了話"),
        (_, Some(Aspect::Continuing)) => ("正在", spoken),
        (_, None) if negative_past(action, tail)? => ("沒有", spoken),
        (_, None) => ("不", spoken),
    };
    let mut text = actor.unwrap_or_default();
    if let Some(place) = place {
        text.push('在');
        text.push_str(&place);
    }
    text.push_str(leading);
    if let Some(manner) = manner {
        text.push_str(manner);
    }
    text.push(if reciprocal { '和' } else { '對' });
    text.push_str(&listener);
    text.push_str(words);
    text.push('。');
    Some(text)
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn ordinary_conversation_distinguishes_partners_and_recipients() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        let translate = |source| {
            analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap()
            .target_text
        };
        for (source, expected) in [
            ("駅で友だちと話をしました。", "在車站和朋友聊了天。"),
            ("教室で学生に話をしました。", "在教室對學生說了話。"),
            (
                "図書館で先生と話をしませんでした。",
                "在圖書館沒有和老師聊天。",
            ),
            (
                "先生は学生にゆっくり話しました。",
                "老師慢慢地對學生說了話。",
            ),
        ] {
            assert_eq!(translate(source), expected, "{source}");
        }
        let subject_matter = translate("教室で学生の話をしました。");
        assert!(!subject_matter.contains("和學生聊") && !subject_matter.contains("對學生說"));
    }
}
