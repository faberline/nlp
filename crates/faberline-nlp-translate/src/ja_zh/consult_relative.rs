//! Resolve an available consultation partner in a verified existential clause.
use super::{
    Atom, ClauseAlignment, Document, Upos, is_kana, render_clause_parts, translate_single_ja_term,
    verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn noun_group(atoms: &[Atom]) -> Option<(String, String)> {
    let head = atoms.last()?;
    if !atoms
        .iter()
        .all(|a| matches!(a.upos, Some(Upos::Noun | Upos::Propn)))
        || !atoms[..atoms.len() - 1]
            .iter()
            .all(|a| linked(a, "compound", head))
    {
        return None;
    }
    let surface: String = atoms.iter().map(|a| a.surface.as_str()).collect();
    let meaning = match surface.as_str() {
        "進路" => "未來方向".to_owned(),
        _ => translate_single_ja_term(
            &surface,
            if atoms.len() == 1 {
                head.lemma.as_deref()
            } else {
                None
            },
            head.upos,
        ),
    };
    if meaning.is_empty() || meaning.chars().any(is_kana) {
        return None;
    }
    Some((surface, meaning))
}

fn render_topic(prefix: &[Atom], consult: &Atom, can: &Atom) -> Option<String> {
    if prefix.is_empty() {
        return Some(String::new());
    }
    let (case, content) = prefix.split_last()?;
    let head = content.last()?;
    if !matches!(case.surface.as_str(), "について" | "を")
        || !linked(case, "case", head)
        || !(linked(head, "obl", can)
            || linked(head, "obj", can)
            || linked(head, "obl", consult)
            || linked(head, "obj", consult))
    {
        return None;
    }
    if let Some(no_index) = content.iter().position(|a| a.surface == "の") {
        let (modifier, rest) = content.split_at(no_index);
        let [no, noun @ ..] = rest else { return None };
        let modifier_head = modifier.last()?;
        if !linked(modifier_head, "nmod", head) || !linked(no, "case", modifier_head) {
            return None;
        }
        let (modifier_surface, modifier) = noun_group(modifier)?;
        let (noun_surface, noun) = noun_group(noun)?;
        return Some(match (modifier_surface.as_str(), noun_surface.as_str()) {
            ("病気", "こと") => "病情".to_owned(),
            (_, "こと") => modifier,
            (_, "悩み") => format!("{modifier}上的{noun}"),
            _ => format!("{modifier}的{noun}"),
        });
    }
    noun_group(content).map(|(_, meaning)| meaning)
}

fn person_name(person: &[Atom]) -> Option<String> {
    match person {
        [single] if super::is_person_like_atom(single) => word(single),
        [name, honorific]
            if name.upos == Some(Upos::Propn)
                && honorific.surface == "さん"
                && linked(name, "compound", honorific) =>
        {
            word(name)
        }
        _ => None,
    }
}

fn relative_topic(prefix: &[Atom], consult: &Atom, can: &Atom, ability: &str) -> Option<String> {
    if let [time, rest @ ..] = prefix
        && linked(time, "advmod", can)
    {
        let tense = if ability.starts_with("當時") {
            MatrixTense::Past
        } else {
            MatrixTense::Present
        };
        let time = matrix_time(&prefix[..1], can, can, tense)?;
        let ability = ability.strip_prefix("當時").unwrap_or(ability);
        return Some(format!(
            "{time}{}",
            relative_topic(rest, consult, can, ability)?
        ));
    }
    if let Some(index) = prefix.iter().position(|a| a.surface == "が") {
        let (person, rest) = prefix.split_at(index);
        let [ga, topic @ ..] = rest else { return None };
        let head = person.last()?;
        if !linked(ga, "case", head) || !linked(head, "nsubj", can) {
            return None;
        }
        let person = person_name(person)?;
        let relative = relative_topic(topic, consult, can, ability)?;
        return Some(format!("{person}{relative}"));
    }
    render_topic(prefix, consult, can).map(|topic| format!("{ability}{topic}"))
}

fn actor_and_topic<'a>(
    prefix: &'a [Atom],
    matrix: &Atom,
    can: &Atom,
) -> Option<(String, &'a [Atom])> {
    if !prefix.iter().any(|a| a.surface == "は") {
        // The matrix subject is implicit. The caller still verifies the topic.
        return Some((String::new(), prefix));
    }
    let case_index = prefix.iter().position(|a| a.surface == "は")?;
    let (person, after) = prefix.split_at(case_index);
    let [wa, topic @ ..] = after else { return None };
    let head = person.last()?;
    if !linked(wa, "case", head) || !(linked(head, "nsubj", matrix) || linked(head, "nsubj", can)) {
        return None;
    }
    let name = person_name(person)?;
    Some((name, topic))
}

#[derive(Clone, Copy)]
enum MatrixTense {
    Present,
    Past,
    Negative,
    PastNegative,
}

fn matrix_tense(aux: &[Atom], root: &Atom) -> Option<MatrixTense> {
    if aux.iter().any(|a| !linked(a, "aux", root)) {
        return None;
    }
    use MatrixTense::*;
    match aux {
        [] => Some(Present),
        [a] if a.surface == "ます" => Some(Present),
        [a] if a.surface == "た" => Some(Past),
        [a] if a.surface == "ない" => Some(Negative),
        [a, b] if a.surface == "まし" && b.surface == "た" => Some(Past),
        [a, b] if a.surface == "なかっ" && b.surface == "た" => Some(PastNegative),
        [a, b] if a.surface == "ませ" && b.surface == "ん" => Some(Negative),
        [a, b, c, d]
            if a.surface == "ませ"
                && b.surface == "ん"
                && c.surface == "でし"
                && d.surface == "た" =>
        {
            Some(PastNegative)
        }
        _ => None,
    }
}

fn matrix_time(
    adverbs: &[Atom],
    root: &Atom,
    action: &Atom,
    tense: MatrixTense,
) -> Option<&'static str> {
    match adverbs {
        [] => Some(""),
        [a] if linked(a, "advmod", root) || linked(a, "advmod", action) => {
            match a.surface.as_str() {
                "昨日" => Some("昨天"),
                "今日" => Some("今天"),
                "明日" => Some("明天"),
                "昨年" => Some("去年"),
                "今年" => Some("今年"),
                "今" if matches!(tense, MatrixTense::Past | MatrixTense::PastNegative) => {
                    Some("當時")
                }
                "今" => Some("現在"),
                "後で" if matches!(tense, MatrixTense::Past | MatrixTense::PastNegative) => {
                    Some("後來")
                }
                "後で" => Some("稍後"),
                _ => None,
            }
        }
        _ => None,
    }
}

// A subject after the object belongs to the matrix verb only when its
// dependency points to that verb. Keep relative subjects in the prefix.
fn matrix_modifiers(
    modifiers: &[Atom],
    root: &Atom,
    action: &Atom,
    tense: MatrixTense,
) -> Option<(String, &'static str)> {
    if let Some(index) = modifiers
        .iter()
        .position(|a| matches!(a.surface.as_str(), "が" | "は"))
    {
        let (person, rest) = modifiers.split_at(index);
        let [case, time @ ..] = rest else { return None };
        let head = person.last()?;
        if !linked(case, "case", head)
            || !(linked(head, "nsubj", root) || linked(head, "nsubj", action))
        {
            return None;
        }
        return Some((
            person_name(person)?,
            matrix_time(time, root, action, tense)?,
        ));
    }
    Some((String::new(), matrix_time(modifiers, root, action, tense)?))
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
    let (consult, can, partner, ability, consumed) = relative_partner(rest)?;
    let [wo, after_wo @ ..] = &rest[consumed..] else {
        return None;
    };
    let found_index = after_wo.iter().position(|a| a.deprel == "root")?;
    let (adverbs, found_and_tail) = after_wo.split_at(found_index);
    let [found, tail @ ..] = found_and_tail else {
        return None;
    };
    let (end, aux) = tail.split_last()?;
    if !linked(partner, "obj", found)
        || wo.surface != "を"
        || !linked(wo, "case", partner)
        || found.lemma.as_deref() != Some("見つける")
        || found.deprel != "root"
        || found.head.is_some()
        || end.surface != "。"
        || !linked(end, "punct", found)
    {
        return None;
    }
    let tense = matrix_tense(aux, found)?;
    let (matrix_person, time) = matrix_modifiers(adverbs, found, found, tense)?;
    let verb = match tense {
        MatrixTense::Present => "找到",
        MatrixTense::Past => "找到了",
        MatrixTense::Negative => "不會找到",
        MatrixTense::PastNegative => "沒有找到",
    };
    let (owner, topic) = actor_and_topic(prefix, found, can)?;
    if !owner.is_empty() && !matrix_person.is_empty() {
        return None;
    }
    let owner = if owner.is_empty() {
        matrix_person
    } else {
        owner
    };
    let relative = format!("{}的", relative_topic(topic, consult, can, ability)?);
    let noun = partner_word(partner);
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("{owner}{time}{verb}{relative}{noun}。"))],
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
    let (consult, can, partner, ability, consumed) = relative_partner(rest)?;
    let [wo, after_wo @ ..] = &rest[consumed..] else {
        return None;
    };
    let search_index = after_wo
        .iter()
        .position(|a| a.lemma.as_deref() == Some("探す"))?;
    let (adverbs, search_and_tail) = after_wo.split_at(search_index);
    let [search, tail @ ..] = search_and_tail else {
        return None;
    };
    if !linked(partner, "obj", search)
        || wo.surface != "を"
        || !linked(wo, "case", partner)
        || search.lemma.as_deref() != Some("探す")
    {
        return None;
    }
    let (root, tail, progressive) = if search.deprel == "root" && search.head.is_none() {
        (search, tail, false)
    } else {
        let [te, root, tail @ ..] = tail else {
            return None;
        };
        if !linked(search, "advcl", root)
            || te.surface != "て"
            || !linked(te, "mark", search)
            || (root.lemma.as_deref() != Some("いる") && root.surface != "いる")
            || root.deprel != "root"
            || root.head.is_some()
        {
            return None;
        }
        (root, tail, true)
    };
    let (end, aux) = tail.split_last()?;
    if end.surface != "。" || !linked(end, "punct", root) {
        return None;
    }
    let tense = matrix_tense(aux, root)?;
    let (matrix_person, time) = matrix_modifiers(adverbs, root, search, tense)?;
    let verb = match (progressive, tense) {
        (true, MatrixTense::Present) => "正在找",
        (true, MatrixTense::Past) if !time.is_empty() => "正在找",
        (true, MatrixTense::Past) => "當時正在找",
        (true, MatrixTense::Negative) => "沒有在找",
        (true, MatrixTense::PastNegative) if !time.is_empty() => "沒有在找",
        (true, MatrixTense::PastNegative) => "當時沒有在找",
        (false, MatrixTense::Present) => "找",
        (false, MatrixTense::Past) => "找了",
        (false, MatrixTense::Negative) => "不找",
        (false, MatrixTense::PastNegative) => "沒有找",
    };
    let (owner, topic) = actor_and_topic(prefix, root, can)?;
    if !owner.is_empty() && !matrix_person.is_empty() {
        return None;
    }
    let owner = if owner.is_empty() {
        matrix_person
    } else {
        owner
    };
    let relative = format!("{}的", relative_topic(topic, consult, can, ability)?);
    let noun = partner_word(partner);
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("{owner}{time}{verb}{relative}{noun}。"))],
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
    if (root.lemma.as_deref() != Some("する") && root.surface != "する")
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
    let (present_verb, past_verb, negative_verb, past_negative_verb) = match action.surface.as_str()
    {
        "電話" => ("打電話給", "打了電話給", "不打電話給", "沒打電話給"),
        "メール" => (
            "寄電子郵件給",
            "寄了電子郵件給",
            "不寄電子郵件給",
            "沒有寄電子郵件給",
        ),
        _ => return None,
    };
    let (verb, past) = match aux {
        [] => (present_verb, false),
        [a] if a.surface == "ます" => (present_verb, false),
        [a] if a.surface == "た" => (past_verb, true),
        [a] if a.surface == "ない" => (negative_verb, false),
        [a, b] if a.surface == "まし" && b.surface == "た" => (past_verb, true),
        [a, b] if a.surface == "ませ" && b.surface == "ん" => (negative_verb, false),
        [a, b] if a.surface == "なかっ" && b.surface == "た" => (past_negative_verb, true),
        [a, b, c, d]
            if a.surface == "ませ"
                && b.surface == "ん"
                && c.surface == "でし"
                && d.surface == "た" =>
        {
            (past_negative_verb, true)
        }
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
    fn matrix_actions_keep_time_and_negation_separate() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "相談できる相手に明日電話する。",
                "明天打電話給可以商量的對象",
            ),
            (
                "相談できる相手に明日電話しない。",
                "明天不打電話給可以商量的對象",
            ),
            (
                "相談できる相手に昨日電話した。",
                "昨天打了電話給可以商量的對象",
            ),
            (
                "相談できる相手に昨日電話しなかった。",
                "昨天沒打電話給可以商量的對象",
            ),
            (
                "相談できる相手に明日メールする。",
                "明天寄電子郵件給可以商量的對象",
            ),
            (
                "相談できる相手に明日メールしない。",
                "明天不寄電子郵件給可以商量的對象",
            ),
            (
                "相談できる相手に昨日メールした。",
                "昨天寄了電子郵件給可以商量的對象",
            ),
            (
                "相談できる相手に昨日メールしなかった。",
                "昨天沒有寄電子郵件給可以商量的對象",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn polite_action_tenses_keep_their_polarity() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "相談できる相手に明日電話します。",
                "明天打電話給可以商量的對象",
            ),
            (
                "相談できる相手に明日電話しません。",
                "明天不打電話給可以商量的對象",
            ),
            (
                "相談できる相手に昨日メールしました。",
                "昨天寄了電子郵件給可以商量的對象",
            ),
            (
                "相談できる相手に昨日メールしませんでした。",
                "昨天沒有寄電子郵件給可以商量的對象",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn compound_words_and_names_keep_search_roles() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "私は進路について相談できる相手を探しています。",
                "我正在找可以商量",
            ),
            (
                "田中さんは仕事の悩みを相談できる相手を見つけた。",
                "找到了可以商量工作上的煩惱的對象",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
            if source.starts_with("田中") {
                assert!(output.contains("田中"), "{output}");
            }
            if source.contains("進路") {
                assert!(output.contains("方向"), "{output}");
            }
        }
    }

    #[test]
    fn nominalized_illness_is_a_topic_not_an_action() {
        let output = translate(
            "彼女には病気のことを相談できる人がまだいない。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("她還沒有可以商量病情的人"), "{output}");
    }

    #[test]
    fn textual_mentions_keep_their_original_characters() {
        let glossary = TranslationGlossary::new();
        for (source, literal) in [
            ("「相談できる人」は入力例の一部です。", "「相談できる人」"),
            ("「明日は休み」は例文の一部です。", "「明日は休み」"),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(literal), "{source}: {output}");
        }
    }

    #[test]
    fn textual_mentions_keep_the_outer_membership_relation_and_locks() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "「相談できる人」は入力例の一部です。",
                "「相談できる人」是輸入範例的一部分",
            ),
            (
                "「明日は休み」は例文の一部です。",
                "「明日は休み」是例句的一部分",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "入力例".into(),
            surfaces: vec!["入力例".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定範例".into())]),
            ..GlossaryEntry::default()
        });
        let output = translate("「相談できる人」は入力例の一部です。", &glossary);
        assert!(
            output.contains("「相談できる人」") && output.contains("指定範例"),
            "{output}"
        );
    }

    #[test]
    fn search_and_finding_do_not_invent_an_unstated_subject() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            ("相談できる相手を探している。", "正在找可以商量的對象"),
            ("相談できる人を探しています。", "正在找可以商量的人"),
            ("相談できる相手を見つけた。", "找到了可以商量的對象"),
            ("相談できる人を見つけた。", "找到了可以商量的人"),
            (
                "仕事について相談できる相手を探している。",
                "正在找可以商量工作的對象",
            ),
            ("相談できない人を探している。", "正在找無法商量的人"),
            ("私は相談できる人を探している。", "我正在找可以商量的人"),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
            if !source.starts_with("私は") {
                assert!(
                    !output.contains("我正在") && !output.contains("我找到了"),
                    "{output}"
                );
            }
        }
    }

    #[test]
    fn quoted_mentions_apply_internal_and_external_glossary_locks() {
        for (source, target, expected) in [
            ("相談", "指定詞", "「指定詞できる人」是輸入範例的一部分"),
            ("できる人", "指定人物", "「相談指定人物」是輸入範例的一部分"),
            ("相談できる人", "指定全句", "「指定全句」是輸入範例的一部分"),
            ("入力例", "指定範例", "「相談できる人」是指定範例的一部分"),
        ] {
            let mut glossary = TranslationGlossary::new();
            glossary.domain_terms.push(GlossaryEntry {
                canonical: source.into(),
                surfaces: vec![source.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                ..GlossaryEntry::default()
            });
            let output = translate("「相談できる人」は入力例の一部です。", &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn quoted_speech_does_not_become_a_membership_mention() {
        let output = translate("「明日は休み」と伝えた。", &TranslationGlossary::new());
        assert!(!output.contains("的一部分"), "{output}");
        assert!(!output.contains("是例句"), "{output}");
    }

    #[test]
    fn relative_subject_does_not_become_the_searcher() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            ("彼が相談できる相手を探している。", "正在找他可以商量的對象"),
            (
                "私は彼女が相談できる人を見つけた。",
                "我找到了她可以商量的人",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn multiple_quote_locks_preserve_the_unlocked_text() {
        let mut glossary = TranslationGlossary::new();
        for (source, target) in [
            ("相談", "指定詞"),
            ("人", "指定人物"),
            ("入力例", "指定範例"),
        ] {
            glossary.domain_terms.push(GlossaryEntry {
                canonical: source.into(),
                surfaces: vec![source.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                ..GlossaryEntry::default()
            });
        }
        let output = translate("「相談できる人」は入力例の一部です。", &glossary);
        assert!(
            output.contains("「指定詞できる指定人物」是指定範例的一部分"),
            "{output}"
        );
    }

    #[test]
    fn plain_membership_keeps_the_literal_and_polarity() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "「相談できる人」は入力例の一部だった。",
                "「相談できる人」曾是輸入範例的一部分",
            ),
            (
                "「相談できる人」は入力例の一部ではなかった。",
                "「相談できる人」當時不是輸入範例的一部分",
            ),
            (
                "「明日は休み」は例文の一部だったか。",
                "「明日は休み」曾是例句的一部分嗎",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn mention_punctuation_locks_are_emitted_once_at_their_source_roles() {
        for (localize_quotes, localize_entities) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.localize_quotes = localize_quotes;
            options.localize_entities = localize_entities;
            let unmarked = analyze_and_translate(
                "「相談できる人」は入力例の一部ですか。",
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(
                unmarked.target_text,
                "「相談できる人」是輸入範例的一部分嗎？"
            );
            for (source, term, target, expected) in [
                (
                    "「相談できる人」は入力例の一部ですか。",
                    "か。",
                    "？",
                    "「相談できる人」是輸入範例的一部分？",
                ),
                (
                    "「相談できる人」は入力例の一部ですか。",
                    "か。",
                    "嗎？",
                    "「相談できる人」是輸入範例的一部分嗎？",
                ),
                (
                    "「相談できる人」は入力例の一部ですか。",
                    "か。",
                    "！",
                    "「相談できる人」是輸入範例的一部分！",
                ),
                (
                    "「相談できる人」は入力例の一部ですか。",
                    "。",
                    "！",
                    "「相談できる人」是輸入範例的一部分嗎！",
                ),
                (
                    "「相談できる人」は入力例の一部ですか。",
                    "。",
                    "？",
                    "「相談できる人」是輸入範例的一部分嗎？",
                ),
                (
                    "「相談できる人」は入力例の一部ですか。",
                    "か",
                    "？",
                    "「相談できる人」是輸入範例的一部分？",
                ),
                (
                    "「相談できる人」は入力例の一部ですか。",
                    "か",
                    "嗎",
                    "「相談できる人」是輸入範例的一部分嗎？",
                ),
                (
                    "「相談できる人」は入力例の一部ですか。",
                    "か",
                    "指定疑問",
                    "「相談できる人」是輸入範例的一部分指定疑問？",
                ),
                (
                    "「相談できる人」は入力例の一部です。",
                    "。",
                    "！",
                    "「相談できる人」是輸入範例的一部分！",
                ),
                (
                    "『明日は休み』は例文の一部ですか。",
                    "か。",
                    "？",
                    "『明日は休み』是例句的一部分？",
                ),
                (
                    "「相談できる人」は入力例の一部ですか。",
                    "一部ですか。",
                    "指定述語",
                    "「相談できる人」輸入範例的指定述語",
                ),
            ] {
                let mut glossary = TranslationGlossary::new();
                glossary.domain_terms.push(GlossaryEntry {
                    canonical: term.into(),
                    surfaces: vec![term.into()],
                    targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                    ..GlossaryEntry::default()
                });
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(
                    result.target_text, expected,
                    "{term}, localize_quotes={localize_quotes}"
                );
                assert_eq!(result.glossary_hits.len(), 1, "{term}");
                let hit = &result.glossary_hits[0];
                let source_chars: Vec<_> = source.chars().collect();
                let target_chars: Vec<_> = result.target_text.chars().collect();
                assert_eq!(
                    source_chars[hit.source_span.start_char..hit.source_span.end_char]
                        .iter()
                        .collect::<String>(),
                    term
                );
                assert_eq!(
                    target_chars[hit.target_span.start_char..hit.target_span.end_char]
                        .iter()
                        .collect::<String>(),
                    target
                );
                assert!(
                    !result
                        .unknown
                        .iter()
                        .any(|u| u.kind == crate::TranslateUnknownKind::PlaceholderRepaired)
                );
            }
        }
    }

    #[test]
    fn separate_question_and_stop_locks_both_keep_their_targets() {
        let mut glossary = TranslationGlossary::new();
        for (source, target) in [("か", "指定疑問"), ("。", "！")] {
            glossary.domain_terms.push(GlossaryEntry {
                canonical: source.into(),
                surfaces: vec![source.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                ..GlossaryEntry::default()
            });
        }
        let result = analyze_and_translate(
            "「相談できる人」は入力例の一部ですか。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            result.target_text,
            "「相談できる人」是輸入範例的一部分指定疑問！"
        );
        assert_eq!(result.glossary_hits.len(), 2);
        assert!(
            !result
                .unknown
                .iter()
                .any(|u| u.kind == crate::TranslateUnknownKind::PlaceholderRepaired)
        );
    }

    #[test]
    fn glossary_can_cover_copula_and_punctuation() {
        for (source, target, expected) in [
            ("入力例の一部です", "指定範圍", "「相談できる人」指定範圍。"),
            ("入力例の一部です。", "指定整句", "「相談できる人」指定整句"),
            (
                "一部です",
                "指定述語",
                "「相談できる人」輸入範例的指定述語。",
            ),
        ] {
            let mut glossary = TranslationGlossary::new();
            glossary.domain_terms.push(GlossaryEntry {
                canonical: source.into(),
                surfaces: vec![source.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                ..GlossaryEntry::default()
            });
            let output = translate("「相談できる人」は入力例の一部です。", &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn fronted_relative_object_keeps_the_matrix_subject() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "父が昨日相談できなかった相手を彼女が今日探している。",
                "她今天正在找父親昨天無法商量的對象",
            ),
            (
                "母が昨年相談できなかった人を彼が今日見つけなかった。",
                "他今天沒有找到母親去年無法商量的人",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn glossary_can_span_the_membership_phrase() {
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "入力例の一部".into(),
            surfaces: vec!["入力例の一部".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定1".into())]),
            ..GlossaryEntry::default()
        });
        let output = translate("「相談できる人」は入力例の一部です。", &glossary);
        assert!(output.contains("「相談できる人」是指定1"), "{output}");
    }

    #[test]
    fn cross_phrase_lock_and_inner_lock_keep_negative_membership() {
        let mut glossary = TranslationGlossary::new();
        for (source, target) in [("相談", "指定詞"), ("入力例の一部", "指定1")] {
            glossary.domain_terms.push(GlossaryEntry {
                canonical: source.into(),
                surfaces: vec![source.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                ..GlossaryEntry::default()
            });
        }
        let output = translate("「相談できる人」は入力例の一部ではなかった。", &glossary);
        assert!(
            output.contains("「指定詞できる人」當時不是指定1"),
            "{output}"
        );
    }

    #[test]
    fn nested_mentions_keep_delimiters_and_glossary_locks() {
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "相談".into(),
            surfaces: vec!["相談".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定詞".into())]),
            ..GlossaryEntry::default()
        });
        let output = translate("「『相談できる人』」は入力例の一部です。", &glossary);
        assert!(
            output.contains("「『指定詞できる人』」是輸入範例的一部分"),
            "{output}"
        );
    }

    #[test]
    fn separate_people_and_times_stay_with_their_predicates() {
        let output = translate(
            "彼女は父が昨日相談できなかった相手を今日探している。",
            &TranslationGlossary::new(),
        );
        assert!(
            output.contains("她今天正在找爸爸昨天無法商量的對象")
                || output.contains("她今天正在找父親昨天無法商量的對象"),
            "{output}"
        );
        let output = translate(
            "彼は母が昨年相談できなかった人を今日探している。",
            &TranslationGlossary::new(),
        );
        assert!(
            output.contains("他今天正在找母親去年無法商量的人"),
            "{output}"
        );
    }

    #[test]
    fn mention_copula_keeps_polarity_time_and_question() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "「相談できる人」は入力例の一部ではありません。",
                "「相談できる人」不是輸入範例的一部分",
            ),
            (
                "「相談できる人」は入力例の一部でした。",
                "「相談できる人」曾是輸入範例的一部分",
            ),
            (
                "「相談できる人」は入力例の一部ですか。",
                "「相談できる人」是輸入範例的一部分嗎",
            ),
            (
                "「明日は休み」は例文の一部ではありませんでしたか。",
                "「明日は休み」當時不是例句的一部分嗎",
            ),
            (
                "「明日は休み」は例文の一部ではない。",
                "「明日は休み」不是例句的一部分",
            ),
            (
                "「明日は休み」は例文の一部だった。",
                "「明日は休み」曾是例句的一部分",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn mention_outer_partial_locks_keep_the_rest_of_the_sentence() {
        for (source, target, expected) in [
            ("入力", "指定範圍", "「相談できる人」是指定範圍範例的一部分"),
            ("一部", "指定一部", "「相談できる人」是輸入範例的指定一部"),
        ] {
            let mut glossary = TranslationGlossary::new();
            glossary.domain_terms.push(GlossaryEntry {
                canonical: source.into(),
                surfaces: vec![source.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                ..GlossaryEntry::default()
            });
            let output = translate("「相談できる人」は入力例の一部です。", &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn search_and_find_keep_matrix_tense_and_polarity() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            ("相談できる相手を探していない。", "沒有在找可以商量的對象"),
            ("相談できる人を探していた。", "當時正在找可以商量的人"),
            ("相談できる相手を見つけなかった。", "沒有找到可以商量的對象"),
            (
                "私は相談できる人を見つけなかった。",
                "我沒有找到可以商量的人",
            ),
            (
                "彼が相談できる相手を探していなかった。",
                "當時沒有在找他可以商量的對象",
            ),
            (
                "私は彼女が相談できる人を見つけなかった。",
                "我沒有找到她可以商量的人",
            ),
            (
                "相談できる相手を昨日見つけなかった。",
                "昨天沒有找到可以商量的對象",
            ),
            (
                "私は相談できる相手を探しませんでした。",
                "我沒有找可以商量的對象",
            ),
            ("相談できる人を探さない。", "不找可以商量的人"),
            ("相談できる人を探した。", "找了可以商量的人"),
            ("相談できる人を昨日探していた。", "昨天正在找可以商量的人"),
            (
                "私は相談できる人を昨日探していなかった。",
                "我昨天沒有在找可以商量的人",
            ),
            (
                "私は昨日相談できなかった相手を探していた。",
                "我當時正在找昨天無法商量的對象",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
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
