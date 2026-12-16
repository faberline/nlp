//! Resolve an available consultation partner in a verified existential clause.
use super::{
    Atom, ClauseAlignment, Document, Upos, is_kana, render_clause_parts, translate_single_ja_term,
    verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn render_topic(prefix: &[Atom], consult: &Atom, can: &Atom) -> Option<String> {
    let topic = match prefix {
        [] => String::new(),
        [noun, case]
            if noun.upos == Some(Upos::Noun)
                && matches!(case.surface.as_str(), "について" | "を")
                && linked(case, "case", noun)
                && (linked(noun, "obl", can)
                    || linked(noun, "obj", can)
                    || linked(noun, "obl", consult)
                    || linked(noun, "obj", consult)) =>
        {
            translate_single_ja_term(&noun.surface, noun.lemma.as_deref(), noun.upos)
        }
        [modifier, no, noun, case]
            if modifier.upos == Some(Upos::Noun)
                && noun.upos == Some(Upos::Noun)
                && no.surface == "の"
                && matches!(case.surface.as_str(), "について" | "を")
                && linked(modifier, "nmod", noun)
                && linked(no, "case", modifier)
                && linked(case, "case", noun)
                && (linked(noun, "obl", can)
                    || linked(noun, "obj", can)
                    || linked(noun, "obl", consult)
                    || linked(noun, "obj", consult)) =>
        {
            let abstract_noun = noun.surface == "こと";
            let concern = noun.surface == "悩み";
            let modifier = translate_single_ja_term(
                &modifier.surface,
                modifier.lemma.as_deref(),
                modifier.upos,
            );
            let noun = translate_single_ja_term(&noun.surface, noun.lemma.as_deref(), noun.upos);
            if modifier.is_empty() || noun.is_empty() {
                return None;
            }
            if abstract_noun {
                modifier
            } else if concern {
                format!("{modifier}上的{noun}")
            } else {
                format!("{modifier}的{noun}")
            }
        }
        _ => return None,
    };
    if (!prefix.is_empty() && topic.is_empty()) || topic.chars().any(is_kana) {
        return None;
    }
    Some(topic)
}

fn render_found(
    atoms: &[Atom],
    prefix: &[Atom],
    rest: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [consult, can, partner, wo, found, past, end] = rest else {
        return None;
    };
    if !linked(consult, "compound", can)
        || can.surface != "できる"
        || !linked(can, "acl", partner)
        || !matches!(partner.surface.as_str(), "相手" | "人")
        || partner.upos != Some(Upos::Noun)
        || !linked(partner, "obj", found)
        || wo.surface != "を"
        || !linked(wo, "case", partner)
        || found.surface != "見つけ"
        || found.deprel != "root"
        || found.head.is_some()
        || past.surface != "た"
        || !linked(past, "aux", found)
        || end.surface != "。"
        || !linked(end, "punct", found)
    {
        return None;
    }
    let [person, wa, topic @ ..] = prefix else {
        return None;
    };
    if wa.surface != "は"
        || !linked(wa, "case", person)
        || !(linked(person, "nsubj", found) || linked(person, "nsubj", can))
        || !super::is_person_like_atom(person)
    {
        return None;
    }
    let owner = translate_single_ja_term(&person.surface, person.lemma.as_deref(), person.upos);
    if owner.is_empty() || owner.chars().any(is_kana) {
        return None;
    }
    let topic = render_topic(topic, consult, can)?;
    let relative = if topic.is_empty() {
        "可以商量的".to_owned()
    } else {
        format!("可以商量{topic}的")
    };
    let noun = if partner.surface == "相手" {
        "對象"
    } else {
        "人"
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("{owner}找到了{relative}{noun}。"))],
    )
}

fn render_search(
    atoms: &[Atom],
    prefix: &[Atom],
    rest: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [consult, can, partner, wo, search, te, root, tail @ ..] = rest else {
        return None;
    };
    if !linked(consult, "compound", can)
        || can.surface != "できる"
        || !linked(can, "acl", partner)
        || !matches!(partner.surface.as_str(), "相手" | "人")
        || partner.upos != Some(Upos::Noun)
        || !linked(partner, "obj", search)
        || wo.surface != "を"
        || !linked(wo, "case", partner)
        || search.surface != "探し"
        || !linked(search, "advcl", root)
        || te.surface != "て"
        || !linked(te, "mark", search)
        || !matches!(root.surface.as_str(), "いる" | "い")
        || root.deprel != "root"
        || root.head.is_some()
    {
        return None;
    }
    let (end, aux) = tail.split_last()?;
    if end.surface != "。"
        || !linked(end, "punct", root)
        || !(aux.is_empty() || matches!(aux, [a] if a.surface == "ます" && linked(a, "aux", root)))
    {
        return None;
    }
    let [person, wa, topic @ ..] = prefix else {
        return None;
    };
    if wa.surface != "は"
        || !linked(wa, "case", person)
        || !(linked(person, "nsubj", root) || linked(person, "nsubj", can))
        || !super::is_person_like_atom(person)
    {
        return None;
    }
    let owner = translate_single_ja_term(&person.surface, person.lemma.as_deref(), person.upos);
    if owner.is_empty() || owner.chars().any(is_kana) {
        return None;
    }
    let topic = render_topic(topic, consult, can)?;
    let relative = if topic.is_empty() {
        "可以商量的".to_owned()
    } else {
        format!("可以商量{topic}的")
    };
    let noun = if partner.surface == "相手" {
        "對象"
    } else {
        "人"
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("{owner}正在找{relative}{noun}。"))],
    )
}

fn word(atom: &Atom) -> Option<String> {
    let value = translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos);
    (!value.is_empty() && !value.chars().any(is_kana)).then_some(value)
}

// A relative predicate must have its own complete auxiliary chain.
fn relative_partner(rest: &[Atom]) -> Option<(&Atom, &Atom, &Atom, &str, usize)> {
    let [consult, can, tail @ ..] = rest else {
        return None;
    };
    if consult.surface != "相談" || !linked(consult, "compound", can) {
        return None;
    }
    let (ability, tail, consumed) = match tail {
        [negative, past, rest @ ..]
            if can.surface == "でき"
                && negative.surface == "なかっ"
                && past.surface == "た"
                && linked(negative, "aux", can)
                && linked(past, "aux", can) =>
        {
            ("當時無法商量", rest, 4)
        }
        [negative, rest @ ..]
            if can.surface == "でき"
                && negative.surface == "ない"
                && linked(negative, "aux", can) =>
        {
            ("無法商量", rest, 3)
        }
        _ if can.surface == "できる" => ("可以商量", tail, 2),
        _ => return None,
    };
    let partner = tail.first()?;
    if !matches!(partner.surface.as_str(), "相手" | "人")
        || partner.upos != Some(Upos::Noun)
        || !linked(can, "acl", partner)
    {
        return None;
    }
    Some((consult, can, partner, ability, consumed + 1))
}

fn partner_word(partner: &Atom) -> &'static str {
    if partner.surface == "相手" {
        "對象"
    } else {
        "人"
    }
}

fn condition(prefix: &[Atom], can: &Atom) -> Option<String> {
    let [predicate, middle @ .., when, ni] = prefix else {
        return None;
    };
    if when.surface != "とき"
        || ni.surface != "に"
        || !linked(ni, "case", when)
        || !linked(when, "obl", can)
        || !(linked(predicate, "acl", when) || linked(predicate, "amod", when))
        || middle.iter().any(|a| !linked(a, "aux", predicate))
    {
        return None;
    }
    let lemma = predicate.lemma.as_deref().unwrap_or(&predicate.surface);
    let meaning = if lemma == "困る" {
        "遇到困難".to_owned()
    } else {
        let value = super::lookup_curated_ja_word(lemma)
            .map(str::to_owned)
            .or_else(|| super::lookup_ja_lexicon_gloss(lemma, None, predicate.upos))?;
        if value.chars().any(is_kana) {
            return None;
        }
        value
    };
    let meaning = match middle {
        [] => meaning,
        [a] if a.surface == "た" => meaning,
        _ => return None,
    };
    Some(format!("{meaning}時"))
}

fn location(place: &[Atom], exist: &Atom) -> Option<String> {
    let [content @ .., ni] = place else {
        return None;
    };
    let head = content.last()?;
    if ni.surface != "に"
        || !linked(ni, "case", head)
        || !(linked(head, "obl", exist) || linked(head, "advcl", exist))
    {
        return None;
    }
    if let [near] = content
        && near.surface == "近く"
    {
        return Some("附近".to_owned());
    }
    let (modifier, compound) = match content {
        [modifier, no, rest @ ..]
            if no.surface == "の"
                && linked(no, "case", modifier)
                && linked(modifier, "nmod", head) =>
        {
            (Some(modifier), rest)
        }
        _ => (None, content),
    };
    if compound.is_empty()
        || !compound[..compound.len() - 1]
            .iter()
            .all(|a| linked(a, "compound", head))
        || !compound
            .iter()
            .all(|a| matches!(a.upos, Some(Upos::Noun | Upos::Propn)))
    {
        return None;
    }
    let surface: String = compound.iter().map(|a| a.surface.as_str()).collect();
    let lexical = faberline_nlp::lexicon::lookup_ja(&surface);
    let is_place = super::is_place_location_bunsetsu(compound)
        || lexical.as_ref().is_some_and(|entry| {
            entry.sem_class == Some(faberline_nlp::lexicon::SemanticClass::Location)
        })
        || surface == "部署";
    if !is_place {
        return None;
    }
    let name = if surface == "部署" {
        "部門".to_owned()
    } else {
        translate_single_ja_term(&surface, None, Some(Upos::Noun))
    };
    if name.is_empty() || name.chars().any(is_kana) || name == surface {
        return None;
    }
    match modifier {
        None => Some(name),
        Some(m) if m.surface == "隣" => Some(format!("隔壁{name}")),
        Some(m) => Some(format!("{}的{name}", word(m)?)),
    }
}

fn existence_tense(aux: &[Atom], exist: &Atom) -> Option<&'static str> {
    if aux.iter().any(|a| !linked(a, "aux", exist)) {
        return None;
    }
    match aux {
        [] => Some("有"),
        [a] if a.surface == "ます" => Some("有"),
        [a] if a.surface == "た" => Some("曾經有"),
        [a] if a.surface == "ない" => Some("沒有"),
        [a, b] if a.surface == "なかっ" && b.surface == "た" => Some("當時沒有"),
        [a, b] if a.surface == "まし" && b.surface == "た" => Some("曾經有"),
        [a, b] if a.surface == "ませ" && b.surface == "ん" => Some("沒有"),
        [a, b, c, d]
            if a.surface == "ませ"
                && b.surface == "ん"
                && c.surface == "でし"
                && d.surface == "た" =>
        {
            Some("當時沒有")
        }
        _ => None,
    }
}

fn render_location(
    atoms: &[Atom],
    prefix: &[Atom],
    rest: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let (_, _, partner, ability, consumed) = relative_partner(rest)?;
    let [case, tail @ ..] = &rest[consumed..] else {
        return None;
    };
    if !matches!(case.surface.as_str(), "が" | "は") || !linked(case, "case", partner) {
        return None;
    }
    let root_index = tail.iter().position(|a| a.deprel == "root")?;
    let (place, root_and_tail) = tail.split_at(root_index);
    let [exist, suffix @ ..] = root_and_tail else {
        return None;
    };
    let (end, aux) = suffix.split_last()?;
    if exist.lemma.as_deref() != Some("いる") && exist.surface != "いる" {
        return None;
    }
    if exist.head.is_some()
        || end.surface != "。"
        || !linked(end, "punct", exist)
        || !(linked(partner, "nsubj", exist)
            || place.last().is_some_and(|_| {
                place
                    .iter()
                    .any(|p| linked(partner, "nsubj", p) && linked(p, "advcl", exist))
            }))
    {
        return None;
    }
    let place = location(place, exist)?;
    let tense = existence_tense(aux, exist)?;
    let (person, when) = match prefix {
        [] => (String::new(), String::new()),
        [person, ga]
            if ga.surface == "が"
                && linked(ga, "case", person)
                && (linked(person, "nsubj", &rest[1]) || linked(person, "nsubj", &rest[0]))
                && super::is_person_like_atom(person) =>
        {
            (word(person)?, String::new())
        }
        _ => (String::new(), condition(prefix, &rest[1])?),
    };
    let relative = format!("{when}{person}{ability}的{}", partner_word(partner));
    let output = if case.surface == "は" {
        let relation = match tense {
            "有" => "在",
            "曾經有" => "曾經在",
            "沒有" => "不在",
            "當時沒有" => "當時不在",
            _ => return None,
        };
        format!("{relative}{relation}{place}。")
    } else {
        format!("{place}{tense}{relative}。")
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(doc, sentence, [(span, output)])
}

fn render_contact(
    atoms: &[Atom],
    prefix: &[Atom],
    rest: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let (_, can, partner, ability, consumed) = relative_partner(rest)?;
    let [ni, tail @ ..] = &rest[consumed..] else {
        return None;
    };
    if ni.surface != "に" || !linked(ni, "case", partner) {
        return None;
    }
    let root_index = tail.iter().position(|a| a.deprel == "root")?;
    let (before, root_and_tail) = tail.split_at(root_index);
    let [root, suffix @ ..] = root_and_tail else {
        return None;
    };
    let (end, aux) = suffix.split_last()?;
    if root.lemma.as_deref() != Some("する")
        || root.head.is_some()
        || end.surface != "。"
        || !linked(end, "punct", root)
        || aux.iter().any(|a| !linked(a, "aux", root))
    {
        return None;
    }
    let (action, adverbs) = before.split_last()?;
    if !(linked(action, "advcl", root) || linked(action, "compound", root))
        || !linked(partner, "obl", action) && !linked(partner, "obl", root)
    {
        return None;
    }
    let (present_verb, past_verb, negative_verb) = match action.surface.as_str() {
        "電話" => ("打電話給", "打了電話給", "沒打電話給"),
        "メール" => ("寄電子郵件給", "寄了電子郵件給", "沒有寄電子郵件給"),
        _ => return None,
    };
    let (verb, past) = match aux {
        [] => (present_verb, false),
        [a] if a.surface == "た" => (past_verb, true),
        [a] if a.surface == "ない" => (negative_verb, false),
        [a, b] if a.surface == "なかっ" && b.surface == "た" => (negative_verb, true),
        _ => return None,
    };
    let time = match adverbs {
        [] => "",
        [a] if linked(a, "advmod", action) || linked(a, "advmod", root) => match a.surface.as_str()
        {
            "昨日" => "昨天",
            "今日" => "今天",
            "明日" => "明天",
            "後で" if past => "後來",
            "後で" => "稍後",
            _ => return None,
        },
        _ => return None,
    };
    let output = format!("{time}{verb}{ability}的{}。", partner_word(partner));
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    if prefix.is_empty() {
        return render_clause_parts(doc, sentence, [(span, output)]);
    }
    // The negative contact idiom is an adjunct of the relative predicate.
    let [contact, ga, failed, neg, comma] = prefix else {
        return None;
    };
    if contact.surface != "連絡"
        || !linked(contact, "nsubj", failed)
        || ga.surface != "が"
        || !linked(ga, "case", contact)
        || failed.lemma.as_deref() != Some("取れる")
        || !linked(failed, "advcl", can)
        || neg.surface != "ず"
        || !linked(neg, "aux", failed)
        || comma.surface != "、"
        || !linked(comma, "punct", failed)
    {
        return None;
    }
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .filter(|c| c.sentence == sentence)
        .collect();
    let [first, second] = clauses.as_slice() else {
        return None;
    };
    if first.span.start_char != span.start_char
        || first.span.end_char != comma.span.start_char
        || second.span.start_char != comma.span.end_char
        || second.span.end_char != span.end_char
    {
        return None;
    }
    render_clause_parts(
        doc,
        sentence,
        [(first.span, "聯絡不上，".to_owned()), (second.span, output)],
    )
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if !doc.options.cpu_syntax || !doc.options.enrich_morphology {
        return None;
    }
    let consult_index = atoms.iter().position(|a| a.surface == "相談")?;
    let (prefix, rest) = atoms.split_at(consult_index);
    if let Some(result) = render_location(atoms, prefix, rest, doc, sentence, locks, chars) {
        return Some(result);
    }
    if let Some(result) = render_contact(atoms, prefix, rest, doc, sentence, locks, chars) {
        return Some(result);
    }
    if let Some(result) = render_found(atoms, prefix, rest, doc, sentence, locks, chars) {
        return Some(result);
    }
    if let Some(result) = render_search(atoms, prefix, rest, doc, sentence, locks, chars) {
        return Some(result);
    }
    let [consult, can, after_can @ ..] = rest else {
        return None;
    };
    let (ability, after_can) = match after_can {
        [negative, past, rest @ ..]
            if can.surface == "でき"
                && negative.surface == "なかっ"
                && past.surface == "た"
                && linked(negative, "aux", can)
                && linked(past, "aux", can) =>
        {
            ("當時無法商量", rest)
        }
        [negative, rest @ ..]
            if can.surface == "でき"
                && negative.surface == "ない"
                && linked(negative, "aux", can) =>
        {
            ("無法商量", rest)
        }
        _ if can.surface == "できる" => ("可以商量", after_can),
        _ => return None,
    };
    let [partner, ga, remainder @ ..] = after_can else {
        return None;
    };
    if !linked(consult, "compound", can)
        || !linked(can, "acl", partner)
        || !matches!(partner.surface.as_str(), "相手" | "人")
        || partner.upos != Some(Upos::Noun)
        || ga.surface != "が"
        || !linked(ga, "case", partner)
    {
        return None;
    }
    let (still, remainder) = match remainder {
        [a, rest @ ..] if a.surface == "まだ" => (Some(a), rest),
        _ => (None, remainder),
    };
    let [exist, tail @ ..] = remainder else {
        return None;
    };
    if !linked(partner, "nsubj", exist)
        || !matches!(exist.surface.as_str(), "いる" | "い")
        || exist.deprel != "root"
        || exist.head.is_some()
        || still.is_some_and(|a| !linked(a, "advmod", exist))
    {
        return None;
    }
    let (end, auxiliaries) = tail.split_last()?;
    if end.surface != "。"
        || !linked(end, "punct", exist)
        || auxiliaries.iter().any(|a| !linked(a, "aux", exist))
    {
        return None;
    }
    let existence = match auxiliaries {
        [] => "有",
        [a] if a.surface == "ます" => "有",
        [a] if a.surface == "た" => "曾經有",
        [a] if a.surface == "ない" => "沒有",
        [a, b] if a.surface == "なかっ" && b.surface == "た" => "曾經沒有",
        [a, b] if a.surface == "まし" && b.surface == "た" => "曾經有",
        [a, b] if a.surface == "ませ" && b.surface == "ん" => "沒有",
        [a, b, c, d]
            if a.surface == "ませ"
                && b.surface == "ん"
                && c.surface == "でし"
                && d.surface == "た" =>
        {
            "曾經沒有"
        }
        _ => return None,
    };
    if still.is_some() && !matches!(existence, "沒有" | "曾經沒有") {
        return None;
    }
    let (owner, prefix) = match prefix {
        [person, ni, wa, rest @ ..]
            if ni.surface == "に"
                && wa.surface == "は"
                && linked(ni, "case", person)
                && linked(wa, "case", person)
                && (linked(person, "nsubj", consult) || linked(person, "nsubj", can))
                && super::is_person_like_atom(person) =>
        {
            (
                translate_single_ja_term(&person.surface, person.lemma.as_deref(), person.upos),
                rest,
            )
        }
        [person, topic, rest @ ..]
            if matches!(topic.surface.as_str(), "は" | "が")
                && linked(topic, "case", person)
                && (linked(person, "nsubj", consult) || linked(person, "nsubj", can))
                && super::is_person_like_atom(person) =>
        {
            (
                translate_single_ja_term(&person.surface, person.lemma.as_deref(), person.upos),
                rest,
            )
        }
        _ => (String::new(), prefix),
    };
    if owner.chars().any(is_kana) {
        return None;
    }
    let (time, prefix) = match prefix {
        [time, wa, rest @ ..]
            if wa.surface == "は"
                && linked(wa, "case", time)
                && (linked(time, "nsubj", consult) || linked(time, "nsubj", can)) =>
        {
            let time = match time.surface.as_str() {
                "以前" => "以前",
                "昨年" => "去年",
                _ => return None,
            };
            (time, rest)
        }
        _ => ("", prefix),
    };
    let topic = render_topic(prefix, consult, can)?;
    let existence = if still.is_some() && existence == "曾經沒有" && time.is_empty() {
        "當時還沒有"
    } else if still.is_some() {
        "還沒有"
    } else if !time.is_empty() {
        match existence {
            "曾經有" => "有",
            "曾經沒有" => "沒有",
            other => other,
        }
    } else {
        existence
    };
    let relative = format!("{ability}{topic}的");
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    let noun = if partner.surface == "相手" {
        "對象"
    } else {
        "人"
    };
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("{owner}{time}{existence}{relative}{noun}。"))],
    )
}

#[cfg(test)]
mod tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;

    fn translate(source: &str, glossary: &TranslationGlossary) -> String {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            glossary,
            None,
            Backend::Onnx,
        )
        .unwrap()
        .target_text
    }

    #[test]
    fn available_consultation_partner_keeps_existence_and_time() {
        let glossary = TranslationGlossary::new();
        for (source, existence, time) in [
            ("相談できる相手がいる。", "有", ""),
            ("相談できる人がいない。", "沒有", ""),
            ("相談できる相手がいた。", "有", "曾經"),
            ("相談できる相手がいなかった。", "沒有", "曾經"),
            ("相談できる相手がいました。", "有", "曾經"),
            ("相談できる相手がいませんでした。", "沒有", "曾經"),
        ] {
            let output = translate(source, &glossary);
            assert!(
                output.contains(existence) && output.contains("可以商量"),
                "{source}: {output}"
            );
            if !time.is_empty() {
                assert!(output.contains(time), "{source}: {output}");
            }
        }
    }

    #[test]
    fn explicit_consulting_person_remains_the_owner() {
        let output = translate("私には相談できる相手がいる。", &TranslationGlossary::new());
        assert!(
            output.contains("我有") && output.contains("可以商量的對象"),
            "{output}"
        );
    }

    #[test]
    fn consultation_topic_and_time_remain_in_the_relative_clause() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "私には研究について相談できる相手がいる。",
                "我有可以商量研究的對象",
            ),
            ("以前は相談できる人がいなかった。", "以前沒有可以商量的人"),
            ("昨年は相談できる相手がいました。", "去年有可以商量的對象"),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn searching_for_a_partner_keeps_the_searcher_and_progress() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "私は研究について相談できる相手を探しています。",
                "我正在找可以商量研究的對象",
            ),
            (
                "父は仕事のことを相談できる相手を探している。",
                "父親正在找可以商量工作的對象",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn finding_a_partner_keeps_the_finder_and_past() {
        let output = translate(
            "私は研究について相談できる相手を見つけた。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("我找到了可以商量研究的對象"), "{output}");
    }

    #[test]
    fn still_negative_in_the_past_keeps_the_past_reference() {
        let output = translate(
            "私には相談できる相手がまだいなかった。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("我當時還沒有可以商量的對象"), "{output}");
    }

    #[test]
    fn compound_topic_preserves_the_concern() {
        let output = translate(
            "彼女には仕事の悩みについて相談できる人がいる。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("她有可以商量工作上的煩惱的人"), "{output}");
    }

    #[test]
    fn negative_relative_keeps_its_scope_and_time() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            ("私には相談できない相手がいる。", "我有無法商量的對象"),
            (
                "私には相談できなかった相手がいる。",
                "我有當時無法商量的對象",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn conditional_keeps_the_partner() {
        let output = translate(
            "困ったときに相談できる相手が近くにいる。",
            &TranslationGlossary::new(),
        );
        assert!(
            output.contains("附近有遇到困難時可以商量的對象"),
            "{output}"
        );
    }

    #[test]
    fn location_keeps_the_consultant_and_place() {
        let output = translate(
            "彼が相談できる相手は隣の部署にいる。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("他可以商量的對象在隔壁部門"), "{output}");
    }

    #[test]
    fn past_unavailable_partner_is_the_phone_recipient() {
        let output = translate(
            "相談できなかった相手に電話した。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("打了電話給當時無法商量的對象"), "{output}");
    }

    #[test]
    fn failed_contact_precedes_calling_the_partner() {
        let output = translate(
            "連絡が取れず、相談できなかった相手に後で電話した。",
            &TranslationGlossary::new(),
        );
        assert!(
            output.contains("聯絡不上") && output.contains("後來打了電話給當時無法商量的對象"),
            "{output}"
        );
    }

    #[test]
    fn condition_location_and_existence_keep_their_roles() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "困ったときに相談できる人が近くにいない。",
                "附近沒有遇到困難時可以商量的人",
            ),
            (
                "困ったときに相談できる相手が会社にいる。",
                "公司有遇到困難時可以商量的對象",
            ),
            ("彼女が相談できる人は病院にいる。", "她可以商量的人在醫院"),
            (
                "彼女が相談できる人は隣の部署にいなかった。",
                "她可以商量的人當時不在隔壁部門",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn contact_recipient_and_time_are_kept_with_their_predicates() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "相談できなかった人に昨日電話した。",
                "昨天打了電話給當時無法商量的人",
            ),
            (
                "連絡が取れず、相談できなかった人に後で電話した。",
                "聯絡不上，後來打了電話給當時無法商量的人",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn other_conditions_and_actions_are_composed() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "忙しいときに相談できる人が学校にいる。",
                "學校有忙碌時可以商量的人",
            ),
            (
                "相談できなかった人に昨日メールした。",
                "昨天寄了電子郵件給當時無法商量的人",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn location_and_action_have_independent_tense_and_polarity() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "相談できる人が会社にいませんでした。",
                "公司當時沒有可以商量的人",
            ),
            ("相談できる人が会社にいました。", "公司曾經有可以商量的人"),
            (
                "相談できなかった人に昨日メールしなかった。",
                "昨天沒有寄電子郵件給當時無法商量的人",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn location_does_not_change_the_scope_of_a_person_or_lock() {
        let glossary = TranslationGlossary::new();
        let output = translate("彼女だけが相談できる人は病院にいる。", &glossary);
        assert!(!output.contains("她可以商量的人在醫院"), "{output}");
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "病院".into(),
            surfaces: vec!["病院".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定醫院".into())]),
            ..GlossaryEntry::default()
        });
        let output = translate("彼女が相談できる人は病院にいる。", &glossary);
        assert!(output.contains("指定醫院"), "{output}");
    }

    #[test]
    fn actual_consulting_ability_and_explicit_recipient_remain_distinct() {
        let glossary = TranslationGlossary::new();
        for source in [
            "相談する人がいる。",
            "仕事ができる人がいる。",
            "彼に相談できる人がいる。",
        ] {
            let output = translate(source, &glossary);
            assert!(!output.contains("可以商量的對象"), "{source}: {output}");
        }
    }

    #[test]
    fn quotations_and_glossary_keep_priority() {
        let glossary = TranslationGlossary::new();
        let quoted = translate("「相談できる相手」という文字を入力した。", &glossary);
        assert!(quoted.contains("「相談できる相手」"), "{quoted}");
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "相談".into(),
            surfaces: vec!["相談".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定諮詢".into())]),
            ..GlossaryEntry::default()
        });
        let output = translate("相談できる相手がいる。", &glossary);
        assert!(output.contains("指定諮詢"), "{output}");
    }
}
