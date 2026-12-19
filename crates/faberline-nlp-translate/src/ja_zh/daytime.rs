use super::{
    Atom, Document, GlossaryKind, LockedSpan, SpanLockTable, Upos, is_daypart_surface,
    predicate_glossary, selects_time_value, source_time_head,
};

const GLOSSARY_DAYTIME: &str = "__ja_glossary_daytime";
const GLOSSARY_TIME_PHRASE: &str = "__ja_glossary_daytime_phrase";
const DAYTIME: &str = "__ja_activity_daytime";
const COURSE_TIME: &str = "__ja_course_time";

pub(super) fn glossary_role(chars: &[char]) -> Option<&'static str> {
    match chars {
        ['日', '中'] => Some(GLOSSARY_DAYTIME),
        ['日', '中', 'に'] | ['日', '中', 'に', 'は' | 'も'] => Some(GLOSSARY_TIME_PHRASE),
        _ => None,
    }
}

pub(super) fn is_modifier(atom: &Atom) -> bool {
    atom.is_locked && matches!(atom.lemma.as_deref(), Some(DAYTIME | COURSE_TIME))
}

pub(super) fn full_glossary_lock<'a>(
    chars: &[char],
    locks: &'a SpanLockTable,
) -> Option<&'a LockedSpan> {
    let [lock] = locks.locks.as_slice() else {
        return None;
    };
    (predicate_glossary::kind(lock) == Some(GlossaryKind::DomainTerm)
        && chars.get(lock.source_span.start_char..lock.source_span.end_char)
            == Some(&['日', '中', 'に']))
    .then_some(lock)
}

pub(super) fn lock_full_daytime(
    atoms: &mut [Atom],
    doc: &Document,
    lock: &LockedSpan,
) -> Option<()> {
    let index = atoms.iter().position(|atom| {
        atom.surface == "日中" && atom.span.start_char == lock.source_span.start_char
    })?;
    // Confirm the native reading first. The same spelling can denote Japan and China.
    let mut native = atoms.to_vec();
    bind(&mut native, atoms, doc);
    if !native
        .iter()
        .any(|atom| atom.span == lock.source_span && atom.lemma.as_deref() == Some(DAYTIME))
    {
        return None;
    }
    // Mask only the noun for rendering so the ordinary binder still sees に and its owner.
    let day = &mut atoms[index];
    day.surface.clone_from(&lock.placeholder);
    day.lemma = Some(GLOSSARY_DAYTIME.to_owned());
    day.is_locked = true;
    Some(())
}

// A glossary entry covering 日中に can be analyzed as a verb. Recover
// the real head directly for advcl, or through the modified noun for acl.
pub(super) fn restore_glossary_attachment(atoms: &mut [Atom]) {
    for i in 0..atoms.len() {
        let day = &atoms[i];
        if day.lemma.as_deref() != Some(GLOSSARY_TIME_PHRASE) || day.doc_tok_idx.is_none() {
            continue;
        }
        let owner = match day.deprel.as_str() {
            "advcl" => day.head,
            "acl" => atoms
                .iter()
                .find(|a| {
                    a.doc_tok_idx.is_some()
                        && a.doc_tok_idx == day.head
                        && a.upos == Some(Upos::Noun)
                        && matches!(a.deprel.as_str(), "obj" | "obl" | "nsubj")
                })
                .and_then(|noun| noun.head),
            _ => continue,
        };
        let Some(verb) = atoms.iter().find(|a| {
            a.doc_tok_idx.is_some() && a.doc_tok_idx == owner && a.upos == Some(Upos::Verb)
        }) else {
            continue;
        };
        let (day_id, owner) = (day.doc_tok_idx, verb.doc_tok_idx);
        atoms[i].head = owner;
        atoms[i].deprel = "obl".to_owned();
        for a in &mut atoms[..i] {
            if a.head == day_id && a.deprel == "nsubj" {
                a.head = owner;
            }
        }
        if let Some(comma) = atoms.get_mut(i + 1)
            && comma.head == day_id
            && comma.deprel == "punct"
            && !comma.is_locked
            && matches!(comma.surface.as_str(), "、" | "，" | ",")
        {
            comma.head = owner;
        }
    }
}

#[cfg(test)]
mod course_time_tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    fn translate(source: &str, hint: Option<TargetVariant>) -> String {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = hint;
        analyze_and_translate(
            source,
            &options,
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap()
        .target_text
    }

    #[test]
    fn course_time_follows_the_action_on_either_side_of_a_known_event() {
        for hint in [None, Some(TargetVariant::Ja)] {
            for (source, expected) in [
                ("先生は授業前に資料を読みました。", "老師上課前讀了資料。"),
                ("先生は授業後に資料を読みました。", "老師下課後讀了資料。"),
                ("先生は会議前に資料を読みました。", "老師會議前讀了資料。"),
                ("先生は会議後に資料を読みました。", "老師會議後讀了資料。"),
                (
                    "授業後、私は先生にノートを渡しました。",
                    "下課後，我把筆記本交給老師。",
                ),
            ] {
                assert_eq!(translate(source, hint), expected, "{source}");
            }
            let two_actions = translate(
                "先生は授業後に佐藤さんへ連絡し、田中さんに資料を渡しました。",
                hint,
            );
            let (first, second) = two_actions.split_once('，').unwrap();
            assert!(
                first.contains("下課後") && first.contains("佐藤"),
                "{two_actions}"
            );
            assert!(
                second.contains("田中") && !second.contains("下課後"),
                "{two_actions}"
            );
        }
    }

    #[test]
    fn course_time_preserves_spatial_and_written_uses() {
        for hint in [None, Some(TargetVariant::Ja)] {
            for (source, expected) in [
                (
                    "先生は教室の前で資料を読みました。",
                    "老師在教室前面讀了資料。",
                ),
                (
                    "先生は学校前に資料を読みました。",
                    "老師在學校前面讀了資料。",
                ),
            ] {
                assert_eq!(translate(source, hint), expected, "{source}");
            }
            let written = "紙に「授業後に資料を読んだ」と一字ずつそのまま写しました。";
            let target = translate(written, hint);
            assert!(target.contains("「授業後に資料を読んだ」"), "{target}");
        }
    }
}

// A 会 meeting may be tokenized as 説明 + 会. Only the object of this
// particular verb establishes its event reading of 開く.
fn meeting_object<'a>(source: &'a [Atom], verb: &Atom) -> Option<&'a str> {
    let noun = source.iter().find(|n| {
        !n.is_locked
            && n.head == verb.doc_tok_idx
            && n.deprel == "obj"
            && matches!(n.surface.as_str(), "会議" | "会合" | "会" | "大会")
    })?;
    Some(&noun.surface)
}

pub(super) fn meeting_verb(source: &[Atom], day: &Atom) -> Option<(super::Span, &'static str)> {
    if day.lemma.as_deref() != Some(DAYTIME) {
        return None;
    }
    let verb = source
        .iter()
        .find(|a| !a.is_locked && a.doc_tok_idx == day.head)?;
    if !matches!(
        verb.lemma.as_deref().unwrap_or(&verb.surface),
        "開く" | "開催" | "開催する"
    ) {
        return None;
    }
    let label = match meeting_object(source, verb)? {
        "会議" | "会合" => "召開",
        _ => "舉辦",
    };
    Some((verb.span, label))
}

// A separate destination or addressee for this verb leaves 日中 free to
// modify the event. A participant of another predicate cannot do so.
fn other_goal<'a>(
    source: &'a [Atom],
    day: &Atom,
    verb: &Atom,
    day_also: bool,
) -> Option<(&'a Atom, &'a Atom)> {
    source.windows(2).find_map(|pair| {
        let noun = &pair[0];
        let case = &pair[1];
        let focus = source.iter().find(|a| {
            !a.is_locked
                && a.head == noun.doc_tok_idx
                && a.deprel == "case"
                && matches!(a.surface.as_str(), "は" | "も")
                && a.span.start_char == case.span.end_char
        });
        (noun.doc_tok_idx.is_some()
            && noun.doc_tok_idx != day.doc_tok_idx
            && noun.head == verb.doc_tok_idx
            && (matches!(noun.deprel.as_str(), "iobj" | "obl")
                || noun.deprel == "nsubj" && focus.is_some())
            // 日中にも…米国にも can coordinate two political recipients.
            && !(day_also && focus.is_some_and(|p| p.surface == "も"))
            && !source_time_head(noun)
            && !is_daypart_surface(&noun.surface)
            && noun.surface != "日中"
            && !case.is_locked
            && case.deprel == "case"
            && case.head == noun.doc_tok_idx
            && matches!(case.surface.as_str(), "に" | "へ"))
        .then_some((noun, case))
    })
}

// A second へ can name a shipping destination. Only prefer 給 when
// its own head is a person, including a caller-designated actor.
fn personal_addressee(noun: &Atom, source: &[Atom], doc: &super::Document) -> bool {
    if noun.is_locked {
        return super::honorific::is_bound_person(noun);
    }
    let is_person = |a: &Atom| {
        a.doc_tok_idx
            .and_then(|id| doc.tokens.get(id))
            .is_some_and(|t| t.span == a.span && t.sem_class == Some(super::SemanticClass::Person))
    };
    is_person(noun)
        || noun.upos != Some(Upos::Propn) && super::is_demonstrative_person_noun(noun)
        || (super::is_honorific_suffix(&noun.surface) || noun.surface == "者")
            && source.iter().any(|a| {
                a.head == noun.doc_tok_idx
                    && a.deprel == "compound"
                    && (noun.surface == "者" || is_person(a))
            })
}

// With 送る, a person marked by へ is an addressee when the same verb has an
// overt object. Keep place names and へ on other predicates as destinations.
fn bind_shipping_addressee(atoms: &mut [Atom], source: &[Atom], doc: &super::Document) {
    for case in source {
        if case.is_locked || case.surface != "へ" || case.deprel != "case" {
            continue;
        }
        let Some(noun) = source.iter().find(|noun| noun.doc_tok_idx == case.head) else {
            continue;
        };
        let Some(owner) = noun.head else { continue };
        if !matches!(noun.deprel.as_str(), "obl" | "iobj") || !personal_addressee(noun, source, doc)
        {
            continue;
        }
        let sends_object = source.iter().any(|atom| {
            !atom.is_locked
                && atom.head == Some(owner)
                && atom.deprel == "obj"
                && atom.upos == Some(Upos::Noun)
                && atom.surface != "生活"
                && atom.surface != "日々"
                && atom.surface != "人生"
                && source.iter().any(|particle| {
                    !particle.is_locked
                        && particle.surface == "を"
                        && particle.deprel == "case"
                        && particle.head == atom.doc_tok_idx
                })
        });
        let is_send = source.iter().any(|verb| {
            !verb.is_locked
                && verb.doc_tok_idx == Some(owner)
                && verb.upos == Some(Upos::Verb)
                && verb.lemma.as_deref() == Some("送る")
        });
        if !sends_object || !is_send {
            continue;
        }
        if let Some(rendered_case) = atoms
            .iter_mut()
            .find(|atom| !atom.is_locked && atom.span == case.span)
        {
            rendered_case.surface = "に".to_owned();
        }
    }
}

// A date used as the topic supplies the day whose daytime is meant.
// Distribution can omit the recipients, as long as the same verb has
// an overt distributed object. A date alone cannot settle a request.
fn dated_distribution(source: &[Atom], day_index: usize, verb: &Atom) -> bool {
    let lemma = verb.lemma.as_deref().unwrap_or(&verb.surface);
    if !matches!(lemma.strip_suffix("する").unwrap_or(lemma), "配る" | "配布") {
        return false;
    }
    let [.., date, topic] = &source[..day_index] else {
        return false;
    };
    !date.is_locked
        && date.doc_tok_idx.is_some()
        && date.head == verb.doc_tok_idx
        && (matches!(
            date.surface.as_str(),
            "今日" | "本日" | "昨日" | "一昨日" | "明日" | "明後日" | "当日"
        ) || super::deadline_weekday(&date.surface).is_some())
        && !topic.is_locked
        && matches!(topic.surface.as_str(), "は" | "も")
        && topic.deprel == "case"
        && topic.head == date.doc_tok_idx
        && topic.span.end_char == source[day_index].span.start_char
        && source.iter().any(|a| {
            a.head == verb.doc_tok_idx
                && a.deprel == "obj"
                && a.doc_tok_idx.is_some()
                && source.iter().any(|p| {
                    !p.is_locked
                        && p.surface == "を"
                        && p.deprel == "case"
                        && p.head == a.doc_tok_idx
                })
        })
}

// An unfilled participant or destination of these predicates can denote
// Japan and China. The contrast is lexical even when both parses use obl.
fn selects_participant(stem: &str) -> bool {
    matches!(
        stem,
        "送る"
            | "送付"
            | "郵送"
            | "発送"
            | "届ける"
            | "渡す"
            | "配る"
            | "配布"
            | "与える"
            | "贈る"
            | "伝える"
            | "知らせる"
            | "頼む"
            | "求める"
            | "要請"
            | "提案"
            | "打診"
            | "勧告"
            | "要求"
            | "依頼"
            | "期待"
            | "呼びかける"
            | "働きかける"
            | "輸出"
            | "輸入"
            | "投資"
            | "侵攻"
            | "抗議"
            | "制裁"
            | "譲渡"
    )
}

fn parallel_goals(source: &[Atom], day: &Atom, owner: usize) -> bool {
    source.windows(3).any(|p| {
        let (other, case, also) = (&p[0], &p[1], &p[2]);
        other.head == Some(owner)
            && other.doc_tok_idx != day.doc_tok_idx
            && !source_time_head(other)
            && !is_daypart_surface(&other.surface)
            && !case.is_locked
            && case.surface == "に"
            && case.deprel == "case"
            && case.head == other.doc_tok_idx
            && !also.is_locked
            && also.surface == "も"
            && also.deprel == "case"
            && also.head == other.doc_tok_idx
    })
}

fn passive_or_causative(source: &[Atom], owner: usize) -> bool {
    source.iter().any(|a| {
        a.head == Some(owner)
            && !a.is_locked
            && matches!(
                a.lemma.as_deref().unwrap_or(&a.surface),
                "れる" | "られる" | "せる" | "させる"
            )
    })
}

// The analyzer can split 日中にも as 日 + 中にも. Keep both source tokens
// in the marker's span without manufacturing syntax tokens for に and も.
fn form(a: &Atom, next: &Atom, following: Option<&Atom>) -> Option<(usize, usize, bool)> {
    if a.lemma.as_deref() == Some(GLOSSARY_TIME_PHRASE) {
        return Some((a.span.end_char, a.head?, false));
    }
    let glossary_day = a.lemma.as_deref() == Some(GLOSSARY_DAYTIME);
    if a.is_locked && !glossary_day
        || next.is_locked
        || a.span.end_char != next.span.start_char
        || a.doc_tok_idx.is_none()
        || next.doc_tok_idx.is_none()
    {
        return None;
    }
    if a.surface == "日"
        && next.surface == "中にも"
        && a.head == next.doc_tok_idx
        && a.deprel == "advmod"
        && next.deprel == "advmod"
    {
        return Some((next.span.end_char, next.head?, true));
    }
    if !(glossary_day || a.surface == "日中" && matches!(a.upos, Some(Upos::Noun | Upos::Adv)))
        || next.surface != "に"
        || next.upos != Some(Upos::Adp)
        || next.deprel != "case"
        || next.head != a.doc_tok_idx
    {
        return None;
    }
    let focus = following.filter(|f| {
        !f.is_locked
            && matches!(f.surface.as_str(), "は" | "も")
            && f.deprel == "case"
            && f.head == a.doc_tok_idx
            && f.span.start_char == next.span.end_char
    });
    if !(matches!(a.deprel.as_str(), "obl" | "iobj" | "advmod")
        || focus.is_some() && a.deprel == "nsubj")
    {
        return None;
    }
    Some((
        focus.unwrap_or(next).span.end_char,
        a.head?,
        focus.is_some_and(|f| f.surface == "も"),
    ))
}

// 前に can describe a place even when the noun and case have the same
// dependencies as a time phrase. Resolve only established event nouns.
fn course_time_labels(noun: &Atom) -> Option<(&'static str, &'static str)> {
    if noun.is_locked || noun.upos != Some(Upos::Noun) || noun.doc_tok_idx.is_none() {
        return None;
    }
    match noun.surface.as_str() {
        "授業" => Some(("上課前", "下課後")),
        "会議" => Some(("會議前", "會議後")),
        _ => None,
    }
}

pub(super) fn course_time<'a>(
    noun: &Atom,
    tail: &'a [Atom],
    source: &[Atom],
) -> Option<(&'a Atom, usize, &'static str)> {
    let (before, after) = course_time_labels(noun)?;
    let [marker, rest @ ..] = tail else {
        return None;
    };
    if marker.is_locked
        || marker.doc_tok_idx.is_none()
        || noun.span.end_char != marker.span.start_char
        || source.iter().any(|a| {
            a.head == noun.doc_tok_idx && matches!(a.deprel.as_str(), "amod" | "nmod" | "compound")
        })
    {
        return None;
    }

    let owner = marker.head?;
    let (last, label) = match marker.surface.as_str() {
        "後に" if marker.deprel == "advmod" && noun.deprel == "obl" && noun.head == Some(owner) => {
            (marker, after)
        }
        "前" if matches!(marker.deprel.as_str(), "obl" | "iobj")
            && noun.deprel == "compound"
            && noun.head == marker.doc_tok_idx =>
        {
            let case = rest.first().filter(|case| {
                !case.is_locked
                    && case.surface == "に"
                    && case.upos == Some(Upos::Adp)
                    && case.deprel == "case"
                    && case.head == marker.doc_tok_idx
                    && marker.span.end_char == case.span.start_char
            })?;
            (case, before)
        }
        _ => return None,
    };
    if source.iter().any(|a| {
        a.span.start_char == last.span.end_char
            && a.deprel == "case"
            && (a.head == noun.doc_tok_idx || a.head == marker.doc_tok_idx)
    }) {
        return None;
    }
    source
        .iter()
        .any(|verb| {
            !verb.is_locked
                && verb.doc_tok_idx == Some(owner)
                && verb.upos == Some(Upos::Verb)
                && last.span.end_char <= verb.span.start_char
        })
        .then_some((last, owner, label))
}

pub(super) fn mark_locked_course_time(atom: &mut Atom, governor: usize) {
    let mut time = time_modifier(atom, atom.span.end_char, governor, false);
    time.lemma = Some(COURSE_TIME.to_owned());
    *atom = time;
}

fn bind_course_time(atoms: &mut Vec<Atom>, source: &[Atom]) {
    for (i, noun) in source.iter().enumerate().rev() {
        let Some((last, owner, label)) = course_time(noun, &source[i + 1..], source) else {
            continue;
        };
        let Some(start) = atoms
            .iter()
            .position(|a| a.span.start_char == noun.span.start_char)
        else {
            continue;
        };
        let Some(end) = atoms[start..]
            .iter()
            .position(|a| a.span.end_char == last.span.end_char)
        else {
            continue;
        };
        let range = start..=start + end;
        if atoms[range.clone()].iter().any(|a| a.is_locked) {
            continue;
        }
        let mut time = time_modifier(noun, last.span.end_char, owner, false);
        time.surface = label.to_owned();
        time.lemma = Some(COURSE_TIME.to_owned());
        atoms.splice(range, [time]);
    }
}

// A written pause can put the initial time phrase in its own clause.
// Resolve it before splitting the sentence, using the following action.
pub(super) fn bind_leading_course_time(atoms: &mut Vec<Atom>) {
    if let Some((end, owner, label)) = leading_event_end(atoms) {
        let mut time = time_modifier(&atoms[0], atoms[end].span.end_char, owner, false);
        time.surface = label.to_owned();
        time.lemma = Some(COURSE_TIME.to_owned());
        atoms.splice(..=end, [time]);
        return;
    }
    let [noun, marker, comma, following @ ..] = atoms.as_slice() else {
        return;
    };
    let Some((_, label)) = course_time_labels(noun) else {
        return;
    };
    let Some(owner) = marker.head else {
        return;
    };
    if marker.is_locked
        || marker.doc_tok_idx.is_none()
        || marker.surface != "後"
        || marker.deprel != "advmod"
        || noun.deprel != "obl"
        || noun.head != Some(owner)
        || noun.span.end_char != marker.span.start_char
        || marker.span.end_char != comma.span.start_char
        || comma.is_locked
        || comma.deprel != "punct"
        || !matches!(comma.surface.as_str(), "、" | "，" | ",")
        || !following
            .iter()
            .take_while(|atom| !super::is_punct_atom(atom))
            .any(|atom| {
                !atom.is_locked && atom.doc_tok_idx == Some(owner) && atom.upos == Some(Upos::Verb)
            })
    {
        return;
    }
    let mut time = time_modifier(noun, marker.span.end_char, owner, false);
    time.surface = label.to_owned();
    time.lemma = Some(COURSE_TIME.to_owned());
    atoms.splice(..2, [time]);
}

fn leading_event_end(atoms: &[Atom]) -> Option<(usize, usize, &'static str)> {
    let [event, genitive, end, case, comma, following @ ..] = atoms else {
        return None;
    };
    course_time_labels(event)?;
    let owner = end.head?;
    let mut local = following
        .iter()
        .take_while(|atom| !super::is_punct_atom(atom));
    let label = match event.surface.as_str() {
        "授業" => "下課時",
        "会議" => "會議結束時",
        _ => return None,
    };
    // The analyzer can attach the event noun to the immediately following
    // subject. The contiguous genitive and the endpoint's own case still
    // have to establish one time phrase owned by the next action.
    let genitive_owner = event.head.is_some_and(|head| {
        end.doc_tok_idx == Some(head)
            || matches!(following, [subject, topic, ..]
                if subject.doc_tok_idx == Some(head) && subject.head == Some(owner)
                    && subject.deprel == "nsubj" && matches!(topic.surface.as_str(), "は" | "が")
                    && super::dasu_case_link(subject, topic))
    });
    (event.deprel == "nmod"
        && genitive_owner
        && genitive.surface == "の"
        && super::dasu_case_link(event, genitive)
        && genitive.span.end_char == end.span.start_char
        && !end.is_locked
        && end.doc_tok_idx.is_some()
        && end.surface == "終わり"
        && end.deprel == "obl"
        && case.surface == "に"
        && super::dasu_case_link(end, case)
        && case.span.end_char == comma.span.start_char
        && !comma.is_locked
        && comma.deprel == "punct"
        && matches!(comma.surface.as_str(), "、" | "，" | ",")
        && local.any(|atom| {
            !atom.is_locked && atom.doc_tok_idx == Some(owner) && atom.upos == Some(Upos::Verb)
        }))
    .then_some((3, owner, label))
}

pub(super) fn bind(atoms: &mut Vec<Atom>, source: &[Atom], doc: &super::Document) {
    bind_course_time(atoms, source);
    bind_shipping_addressee(atoms, source, doc);
    for (idx, word) in source.iter().enumerate().rev() {
        let Some((end, owner, also)) = source
            .get(idx + 1)
            .and_then(|case| form(word, case, source.get(idx + 2)))
        else {
            continue;
        };
        if source
            .get(..idx)
            .and_then(|prev| prev.last())
            .is_some_and(|prev| {
                prev.span.end_char == word.span.start_char
                    && (prev.upos == Some(Upos::Num) || prev.is_locked)
            })
        {
            continue;
        }
        let Some(verb) = source
            .iter()
            .find(|a| !a.is_locked && a.doc_tok_idx == Some(owner) && a.upos == Some(Upos::Verb))
        else {
            continue;
        };
        // Passive agents and causees can occupy に even with a reading verb.
        if passive_or_causative(source, owner) {
            continue;
        }
        // The parser sometimes assigns the matrix topic to a nested relative
        // verb. Leave the two predicates to the relative-clause renderer.
        if verb.deprel == "acl"
            && source.iter().any(|a| {
                a.head == Some(owner)
                    && a.deprel == "nsubj"
                    && source
                        .iter()
                        .any(|p| p.head == a.doc_tok_idx && p.deprel == "case" && p.surface == "は")
            })
        {
            continue;
        }
        let lemma = verb.lemma.as_deref().unwrap_or(&verb.surface);
        let stem = lemma.strip_suffix("する").unwrap_or(lemma);
        let recipient = other_goal(source, word, verb, also);
        // A market can be opened to two countries. A shop opening for the
        // day and a meeting being held instead have an event-time modifier.
        let takes_participant = selects_participant(stem)
            || matches!(stem, "開く" | "開放")
                && source.iter().any(|n| {
                    !n.is_locked
                        && n.head == verb.doc_tok_idx
                        && n.deprel == "obj"
                        && n.surface == "市場"
                })
            || stem.is_empty()
                && source.iter().any(|n| {
                    !n.is_locked && n.head == Some(owner) && selects_participant(&n.surface)
                });
        if selects_time_value(lemma)
            || also
                && matches!(stem, "出す" | "提出" | super::application_form::SUBMIT)
                && parallel_goals(source, word, owner)
            || takes_participant && recipient.is_none() && !dated_distribution(source, idx, verb)
        {
            continue;
        }
        let Some(start) = atoms
            .iter()
            .position(|a| a.span.start_char == word.span.start_char)
        else {
            continue;
        };
        let Some(last) = atoms[start..].iter().position(|a| a.span.end_char == end) else {
            continue;
        };
        let range = start..=start + last;
        if atoms[range.clone()].iter().any(|a| {
            a.is_locked
                && !matches!(
                    a.lemma.as_deref(),
                    Some(GLOSSARY_DAYTIME | GLOSSARY_TIME_PHRASE)
                )
        }) {
            continue;
        }
        if takes_participant
            && let Some((_, case)) = recipient.filter(|(noun, case)| {
                case.surface == "へ" && personal_addressee(noun, source, doc)
            })
            && let Some(direction) = atoms
                .iter_mut()
                .find(|a| !a.is_locked && a.span == case.span)
        {
            direction.surface = "に".to_owned();
        }
        atoms.splice(range, [time_modifier(word, end, owner, also)]);
    }
    bind_saury_meal(atoms, source);
}

fn case_for(noun: &Atom, case: &Atom, particle: &str) -> bool {
    !noun.is_locked
        && !case.is_locked
        && noun.doc_tok_idx.is_some()
        && case.head == noun.doc_tok_idx
        && case.deprel == "case"
        && case.surface == particle
        && noun.span.end_char == case.span.start_char
}

fn meal_name<'a>(previous: Option<&'a Atom>, meal: &'a Atom) -> Option<(&'a Atom, &'static str)> {
    match meal.surface.as_str() {
        "朝食" | "朝ご飯" => Some((meal, "早餐")),
        "昼食" | "昼ご飯" => Some((meal, "午餐")),
        "夕食" | "晩ご飯" => Some((meal, "晚餐")),
        "ご飯" => {
            let part = previous.filter(|part| {
                !part.is_locked
                    && (part.deprel == "compound" && part.head == meal.doc_tok_idx
                        || part.deprel == "advmod" && part.head == meal.head)
                    && part.span.end_char == meal.span.start_char
            })?;
            match part.surface.as_str() {
                "朝" => Some((part, "早餐")),
                "昼" => Some((part, "午餐")),
                "晩" => Some((part, "晚餐")),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Read only source-linked meal occasions and food-serving recipients.
pub(super) fn meal_clause(source: &[Atom], doc: &Document, chars: &[char]) -> Option<String> {
    let [first, marker, second, object_case, verb, past] = source else {
        return None;
    };
    if verb.doc_tok_idx.is_none()
        || verb.deprel != "root"
        || verb.head.is_some()
        || verb.is_locked
        || past.is_locked
        || past.surface != "た"
        || past.deprel != "aux"
        || past.head != verb.doc_tok_idx
        || source
            .windows(2)
            .any(|p| p[0].span.end_char != p[1].span.start_char)
    {
        return None;
    }
    let linked_to_verb = |a: &Atom, rel: &str| a.deprel == rel && a.head == verb.doc_tok_idx;
    let food = |a: &Atom| {
        if a.is_locked
            || a.upos != Some(Upos::Noun)
            || !matches!(
                a.surface.as_str(),
                "カレー" | "スープ" | "パン" | "料理" | "弁当" | "ご飯" | "サンマ" | "うどん"
            )
        {
            return None;
        }
        let text = super::translate_single_ja_term(&a.surface, a.lemma.as_deref(), a.upos);
        (!text.is_empty() && !text.chars().any(super::is_kana)).then_some(text)
    };
    let meal = |a: &Atom| meal_name(None, a).map(|(_, label)| label);
    let name = |a: &Atom| {
        if a.lemma.as_deref() != Some("__ja_honorific_name")
            || !a.is_locked
            || !a.surface.ends_with("さん")
            || !doc.entities.iter().any(|entity| {
                entity.kind == faberline_nlp::doc::EntityKind::Name && entity.span == a.span
            })
            || doc.entities.iter().any(|entity| {
                entity.kind != faberline_nlp::doc::EntityKind::Name
                    && entity.span.start_char < a.span.end_char
                    && a.span.start_char < entity.span.end_char
            })
            || !chars
                .get(a.span.start_char..a.span.end_char)?
                .iter()
                .copied()
                .eq(a.surface.chars())
        {
            return None;
        }
        Some(a.surface.clone())
    };
    match verb.lemma.as_deref() {
        Some("食べる")
            if case_for(first, marker, "を")
                && linked_to_verb(first, "obj")
                && case_for(second, object_case, "に")
                && linked_to_verb(second, "obl") =>
        {
            Some(format!("{}吃了{}", meal(second)?, food(first)?))
        }
        Some("食べる")
            if marker.surface == "と"
                && !marker.is_locked
                && marker.deprel == "case"
                && marker.head == first.doc_tok_idx
                && first.doc_tok_idx.is_some()
                && linked_to_verb(first, "obl")
                && case_for(second, object_case, "を")
                && linked_to_verb(second, "obj") =>
        {
            let person = name(first).or_else(|| {
                (!first.is_locked && personal_addressee(first, source, doc)).then(|| {
                    super::translate_single_ja_term(
                        &first.surface,
                        first.lemma.as_deref(),
                        first.upos,
                    )
                })
            })?;
            if person.is_empty() || (!first.is_locked && person.chars().any(super::is_kana)) {
                return None;
            }
            Some(format!("跟{person}吃了{}", meal(second)?))
        }
        Some("出す")
            if case_for(first, marker, "に")
                && linked_to_verb(first, "obl")
                && case_for(second, object_case, "を")
                && linked_to_verb(second, "obj") =>
        {
            let dish = food(second)?;
            if let Some(occasion) = meal(first) {
                Some(format!("{occasion}端上了{dish}"))
            } else if personal_addressee(first, source, doc) {
                let person = super::translate_single_ja_term(
                    &first.surface,
                    first.lemma.as_deref(),
                    first.upos,
                );
                if person.is_empty() || person.chars().any(super::is_kana) {
                    return None;
                }
                Some(format!("把{dish}端給{person}了"))
            } else {
                None
            }
        }
        _ => None,
    }
}

// The meal and the fish must both belong to this one cooking action. An
// object belonging to a nearby verb cannot disambiguate the meal's に.
fn bind_saury_meal(atoms: &mut Vec<Atom>, source: &[Atom]) {
    for (idx, pair) in source.windows(2).enumerate().rev() {
        let [meal, case] = pair else { continue };
        if meal.upos != Some(Upos::Noun) || meal.deprel != "obl" || !case_for(meal, case, "に") {
            continue;
        }
        let Some((first, label)) = meal_name(idx.checked_sub(1).map(|i| &source[i]), meal) else {
            continue;
        };
        let Some(owner) = meal.head else { continue };
        let end = case.span.end_char;
        if source.iter().any(|a| {
            a.head == meal.doc_tok_idx
                && (matches!(a.deprel.as_str(), "nmod" | "amod")
                    || a.deprel == "case" && a.span.start_char == end)
        }) || passive_or_causative(source, owner)
        {
            continue;
        }
        let Some(verb) = source
            .iter()
            .find(|a| !a.is_locked && a.doc_tok_idx == Some(owner) && a.upos == Some(Upos::Verb))
        else {
            continue;
        };
        let verb_label = match verb.lemma.as_deref().unwrap_or(&verb.surface) {
            "焼く" => Some("烤"),
            "煮る" => Some("煮"),
            "食べる" => None,
            _ => continue,
        };
        let Some(fish) = source.windows(2).find_map(|pair| {
            let [fish, case] = pair else { return None };
            (fish.upos == Some(Upos::Noun)
                && fish.deprel == "obj"
                && fish.head == Some(owner)
                && fish.lemma.as_deref().unwrap_or(&fish.surface) == "サンマ"
                && fish.span.start_char >= end
                && case.span.end_char <= verb.span.start_char
                && case_for(fish, case, "を"))
            .then_some(fish)
        }) else {
            continue;
        };
        let Some(start) = atoms
            .iter()
            .position(|a| a.span.start_char == first.span.start_char)
        else {
            continue;
        };
        let Some(last) = atoms[start..].iter().position(|a| a.span.end_char == end) else {
            continue;
        };
        let range = start..=start + last;
        let Some(fish) = atoms
            .iter()
            .position(|a| !a.is_locked && a.span == fish.span)
        else {
            continue;
        };
        let Some(verb) = atoms
            .iter()
            .position(|a| !a.is_locked && a.span == verb.span)
        else {
            continue;
        };
        if atoms[range.clone()].iter().any(|a| a.is_locked) {
            continue;
        }
        atoms[fish].surface = "秋刀魚".to_owned();
        atoms[fish].is_locked = true;
        if let Some(label) = verb_label {
            atoms[verb].surface = label.to_owned();
            atoms[verb].is_locked = true;
        }
        let mut modifier = time_modifier(meal, end, owner, false);
        modifier.span.start_char = first.span.start_char;
        modifier.surface = label.to_owned();
        atoms.splice(range, [modifier]);
    }
}

fn time_modifier(word: &Atom, end: usize, owner: usize, also: bool) -> Atom {
    let mut day = word.clone();
    if !day.is_locked {
        day.surface = "白天".to_owned();
    }
    if also {
        day.surface.push('也');
    }
    day.lemma = Some(DAYTIME.to_owned());
    day.span.end_char = end;
    day.head = Some(owner);
    day.deprel = "advmod".to_owned();
    day.upos = Some(Upos::Adv);
    day.is_locked = true;
    day
}

// Identify the time before selecting the filing or extraction sense of 出す.
// A comma in a series of actions can depend on the final verb. The time and
// the form must instead share the actual action's own dependency node.
pub(super) fn bind_form_time(atoms: &mut Vec<Atom>, chars: &[char], doc: &super::Document) {
    for i in (0..atoms.len().saturating_sub(1)).rev() {
        let word = &atoms[i];
        let Some((end, owner, also)) = atoms
            .get(i + 1)
            .and_then(|case| form(word, case, atoms.get(i + 2)))
        else {
            continue;
        };
        if i.checked_sub(1).is_some_and(|idx| {
            let a = &atoms[idx];
            a.span.end_char == word.span.start_char && (a.upos == Some(Upos::Num) || a.is_locked)
        }) {
            continue;
        }
        let Some(action) = atoms.iter().position(|a| a.doc_tok_idx == Some(owner)) else {
            continue;
        };
        if action <= i
            || passive_or_causative(atoms, owner)
            || !super::application_form::has_form_object(atoms, &atoms[action], chars)
        {
            continue;
        }
        let Some(last) = (i..action).find(|&j| atoms[j].span.end_char == end) else {
            continue;
        };
        if also && parallel_goals(atoms, word, owner) {
            super::application_form::paired_recipients(atoms, i, last, owner, doc);
            continue;
        }
        if !super::application_form::has_form_role(atoms, owner, chars) {
            continue;
        }
        let pause = atoms.get(last + 1).is_some_and(|a| {
            !a.is_locked
                && a.deprel == "punct"
                && a.span.start_char == end
                && matches!(a.surface.as_str(), "、" | "，" | ",")
        });
        let tail = last + usize::from(pause);
        if atoms[tail + 1..action]
            .iter()
            .any(|a| super::is_punct_atom(a) || a.upos == Some(Upos::Verb) || a.deprel == "nsubj")
        {
            continue;
        }
        let day = time_modifier(word, end, owner, also);
        atoms.splice(i..=tail, [day]);
    }
}

// A pause between two modifiers need not end the clause: in 日中に、患者に
// 送った the time, recipient and pause all depend on the same sending verb.
pub(super) fn join_recipient_pauses(atoms: &mut Vec<Atom>) {
    for split in (1..atoms.len()).rev() {
        let comma = &atoms[split];
        if comma.is_locked
            || comma.deprel != "punct"
            || !matches!(comma.surface.as_str(), "、" | "，" | ",")
        {
            continue;
        }
        let Some(owner) = comma.head else { continue };
        let Some(offset) = atoms[split + 1..].iter().position(|a| {
            a.doc_tok_idx == Some(owner) && !a.is_locked && a.upos == Some(Upos::Verb)
        }) else {
            continue;
        };
        let verb_index = split + 1 + offset;
        let verb = &atoms[verb_index];
        let lemma = verb.lemma.as_deref().unwrap_or(&verb.surface);
        if !selects_participant(lemma.strip_suffix("する").unwrap_or(lemma))
            || atoms[split + 1..verb_index].iter().any(|a| {
                super::is_punct_atom(a)
                    || a.upos == Some(Upos::Verb)
                    || a.deprel == "nsubj"
                        && !atoms[split + 1..verb_index].iter().any(|p| {
                            !p.is_locked
                                && p.deprel == "case"
                                && p.head == a.doc_tok_idx
                                && matches!(p.surface.as_str(), "を" | "に" | "へ")
                        })
            })
        {
            continue;
        }
        let joins = (split.saturating_sub(3)..split).any(|idx| {
            let day = &atoms[idx];
            let Some((end, head, also)) = form(day, &atoms[idx + 1], atoms.get(idx + 2)) else {
                return false;
            };
            end == comma.span.start_char
                && head == owner
                && !atoms[..idx].last().is_some_and(|a| {
                    a.span.end_char == day.span.start_char
                        && (a.upos == Some(Upos::Num) || a.is_locked)
                })
                && (dated_distribution(atoms, idx, verb)
                    || other_goal(atoms, day, verb, also).is_some_and(|(_, case)| {
                        comma.span.end_char <= case.span.start_char
                            && case.span.end_char <= verb.span.start_char
                    }))
        });
        if joins {
            atoms.remove(split);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn meal_and_recipient_roles_keep_their_own_meaning() {
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, expected) in [
                ("夕食にスープを出した。", "晚餐端上了湯。"),
                ("先生にスープを出した。", "把湯端給老師了。"),
                ("昨日、パンを朝食に食べた。", "昨天，早餐吃了麵包。"),
                ("昨日、友人と昼食を食べた。", "昨天，跟朋友吃了午餐。"),
                ("友人に書類を出した。", "給朋友拿出了書類。"),
                (
                    "昨日、スープを昼食に食べなかった。",
                    "昨天，給晝食沒有吃湯。",
                ),
                (
                    "彼は「夕食にスープを出した。」と言った。",
                    "他「給夕食拿出了湯。」說了。",
                ),
            ] {
                let result = analyze_and_translate(
                    source,
                    &options,
                    &TranslationGlossary::new(),
                    None,
                    Backend::Onnx,
                )
                .unwrap();
                assert_eq!(result.target_text, expected, "{source}");
            }
        }
    }

    #[test]
    fn a_meal_and_its_fish_object_follow_the_same_cooking_action() {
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
            ("夕食にさんまを焼きました。", "晚餐烤了秋刀魚。"),
            ("昼ご飯にさんまを食べました。", "午餐吃了秋刀魚。"),
            ("朝食にさんまを煮ました。", "早餐煮了秋刀魚。"),
            ("夕食にさんまを焼きませんでした。", "晚餐沒有烤秋刀魚。"),
        ] {
            assert_eq!(translate(source), expected, "{source}");
        }
        assert!(
            translate("紙に「夕食にさんまを焼きました」と一字ずつそのまま写しました。")
                .contains("「夕食にさんまを焼きました」")
        );
        for source in [
            "明石家さんまがテレビに出ました。",
            "夕食に魚を買い、台所でさんまを焼きました。",
        ] {
            assert!(!translate(source).contains("秋刀魚"), "{source}");
        }
    }
}
