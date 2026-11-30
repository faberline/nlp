//! Select the use of a written application and the sense of 出す from its
//! own object, destination and source. Preserve the ordinary predicate path.
use super::{
    Atom, ClauseAlignment, Document, GlossaryKind, LOCKED_OBJECT_ATOM, LockedSpan, Span,
    SpanLockTable, Token, Upos, build_sentence_atoms, calendar, dasu_case_link, direct_quote_time,
    is_clock_atom, predicate_glossary, translate_single_ja_term,
};

const FORM_NOUNS: [&str; 3] = ["申込書", "申込み書", "申し込み書"];
const PROTECTED_FORM_OBJECT: &str = "__ja_protected_application_form_object";

pub(super) const SUBMIT: &str = "__ja_submit_application";
pub(super) const CAN_SUBMIT: &str = "__ja_can_submit_application";
pub(super) const OFFICE: &str = "__ja_application_recipient";
pub(super) const SHARED_FORM_RECIPIENT: &str = "__ja_shared_form_recipient";
pub(super) const TIME_QUESTION: &str = "__ja_application_time_question";
pub(super) const CONTRAST: &str = "__ja_application_contrast";
pub(super) const LOCKED_ADJUNCT: &str = "__ja_application_locked_adjunct";
pub(super) const EXTRACTION_MANNER: &str = "__ja_application_extraction_manner";
const PRESENT_RECIPIENT: &str = "__ja_located_application_recipient";
pub(super) const PURPOSE: &str = "__ja_application_purpose";
pub(super) const RENT: &str = "__ja_rent_home";
pub(super) const ATTEND: &str = "__ja_attend_course";
pub(super) const PROTECTED_VERB: &str = "__ja_protected_purpose_verb";

fn spelling(a: &Atom, chars: &[char]) -> String {
    chars[a.span.start_char..a.span.end_char].iter().collect()
}

fn form_start(atoms: &[Atom], end: usize, chars: &[char]) -> Option<usize> {
    let form = &atoms[end];
    if !matches!(form.upos, Some(Upos::Noun | Upos::Propn)) {
        return None;
    }
    if !form.is_locked && !form.surface.ends_with('書') {
        return None;
    }
    let raw = spelling(form, chars);
    if FORM_NOUNS.contains(&raw.as_str()) {
        return Some(end);
    }
    if raw != "書" || end == 0 {
        return None;
    }
    let prefix = &atoms[end - 1];
    (prefix.head == form.doc_tok_idx
        && prefix.deprel == "compound"
        && prefix.span.end_char == form.span.start_char
        && matches!(
            spelling(prefix, chars).as_str(),
            "申込" | "申込み" | "申し込み"
        ))
    .then_some(end - 1)
}

fn purpose(
    atoms: &[Atom],
    start: usize,
    form: &Atom,
    chars: &[char],
) -> Option<(usize, &'static str)> {
    let i = start.checked_sub(1)?;
    let last = &atoms[i];
    let i = if last.surface == "の" {
        let index = i.checked_sub(1)?;
        let owner = &atoms[index];
        if !dasu_case_link(owner, last) || owner.head != form.doc_tok_idx || owner.deprel != "nmod"
        {
            return None;
        }
        index
    } else if last.deprel == "compound" && last.head == form.doc_tok_idx {
        i
    } else {
        return None;
    };
    let owner = &atoms[i];
    let label = spelling(owner, chars);
    let subject = atoms[..i].iter().any(|a| {
        a.head == owner.doc_tok_idx && a.deprel == "compound" && taught_subject(&spelling(a, chars))
    });
    Some((i, named_purpose(&label, subject)?))
}

fn taught_subject(name: &str) -> bool {
    matches!(
        name,
        "日本語" | "英語" | "会話" | "料理" | "音楽" | "水泳" | "書道" | "絵画" | "ダンス"
    )
}

fn named_purpose(label: &str, subject: bool) -> Option<&'static str> {
    if ["講座", "コース", "講習", "授業", "研修"]
        .iter()
        .any(|name| label.ends_with(name))
        || label
            .strip_suffix("教室")
            .is_some_and(|name| subject || taught_subject(name))
    {
        return Some("課程報名表");
    }
    [
        ("大会", "大會報名表"),
        ("イベント", "活動報名表"),
        ("セミナー", "研討會報名表"),
        ("入居", "入住申請表"),
        ("住宅", "住宅申請表"),
    ]
    .into_iter()
    .find_map(|(end, text)| label.ends_with(end).then_some(text))
}

// The glossary can make a protected qualified noun one source token.
// Its visible case and source spelling identify the filing argument.
fn covered_purpose(form: &Atom, chars: &[char]) -> bool {
    form.is_locked && qualified_form(&spelling(form, chars))
}

pub(super) fn render_housing_mail(
    atoms: &[Atom],
    chars: &[char],
    doc: &Document,
    sentence: usize,
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [
        day,
        ni,
        pause,
        subject,
        topic,
        companion,
        with,
        together_word,
        together_case,
        nearby,
        no,
        destination,
        direction,
        form_parts @ ..,
        wo,
        action,
        polite,
        past,
        period,
    ] = atoms
    else {
        return None;
    };
    let action_id = action.doc_tok_idx?;
    let nearby_id = nearby.doc_tok_idx?;
    // An adnominal 近く can absorb the event's earlier arguments in the
    // source parse. Their own case links and the postal goal establish one
    // shipment. Keep the original time/clause split for alignment.
    if atoms.iter().any(|a| a.is_locked)
        || atoms
            .windows(2)
            .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
        || day.surface != "日中"
        || day.deprel != "obl"
        || ni.surface != "に"
        || !dasu_case_link(day, ni)
        || pause.surface != "、"
        || pause.deprel != "punct"
        || pause.head != Some(action_id)
        || subject.upos != Some(Upos::Pron)
        || !super::is_motion_actor(subject)
        || subject.deprel != "nsubj"
        || topic.surface != "は"
        || !dasu_case_link(subject, topic)
        || [day, subject, companion, together_word]
            .iter()
            .any(|a| a.head != Some(nearby_id))
        || together(atoms, nearby_id)
            != Some((
                together_word.doc_tok_idx?,
                Some((companion.doc_tok_idx?, true)),
            ))
        || with.surface != "と"
        || together_case.surface != "に"
        || nearby.surface != "近く"
        || nearby.lemma.as_deref() != Some("近い")
        || nearby.upos != Some(Upos::Adj)
        || nearby.deprel != "nmod"
        || nearby.head != destination.doc_tok_idx
        || no.surface != "の"
        || !dasu_case_link(nearby, no)
        || destination.surface != "郵便局"
        || destination.upos != Some(Upos::Noun)
        || destination.deprel != "obl"
        || destination.head != Some(action_id)
        || direction.surface != "へ"
        || !dasu_case_link(destination, direction)
        || action.upos != Some(Upos::Verb)
        || action.deprel != "root"
        || action.lemma.as_deref() != Some("送る")
        || polite.surface != "まし"
        || past.surface != "た"
        || [polite, past]
            .iter()
            .any(|a| a.upos != Some(Upos::Aux) || a.deprel != "aux" || a.head != Some(action_id))
        || period.surface != "。"
    {
        return None;
    }
    let form = form_parts.last()?;
    if form.deprel != "obj"
        || form.head != Some(action_id)
        || wo.surface != "を"
        || !dasu_case_link(form, wo)
    {
        return None;
    }
    let start = form_start(atoms, atoms.len() - 6, chars)?;
    let (qualifier, label) = purpose(atoms, start, form, chars)?;
    if atoms[qualifier].span != form_parts.first()?.span || label != "入住申請表" {
        return None;
    }

    let time_text = "白天，";
    let body = format!(
        "{}和{}一起把{label}寄到附近的{}。",
        localize_noun(subject),
        localize_noun(companion),
        localize_noun(destination),
    );
    render_paused_form(
        chars,
        doc,
        sentence,
        [[day, ni], [subject, period]],
        [time_text, &body],
    )
}

pub(super) fn render_housing_filing(
    atoms: &[Atom],
    chars: &[char],
    doc: &Document,
    sentence: usize,
) -> Option<(String, Vec<ClauseAlignment>)> {
    let split = match atoms {
        [day, _, ..] if day.surface == "日中" => 2,
        [_, _, day, _, ..] if day.surface == "日中" => 4,
        _ => return None,
    };
    let (prefix, body) = atoms.split_at(split);
    let [
        pause,
        building,
        no,
        counter,
        at,
        arrival,
        arrived,
        staff,
        role,
        form_parts @ ..,
        wo,
        action,
        polite,
        past,
        period,
    ] = body
    else {
        return None;
    };

    let arrival_id = arrival.doc_tok_idx?;
    let staff_id = staff.doc_tok_idx?;
    let action_id = action.doc_tok_idx?;
    // The pause belongs to the filing predicate even when the parser attaches
    // its preceding time and topic to the later adnominal arrival.
    let (day, ni, filer) = match prefix {
        [filer, topic, day, ni]
            if role.surface == "に"
                && staff.deprel == "obl"
                && filer.upos == Some(Upos::Pron)
                && super::is_motion_actor(filer)
                && filer.deprel == "nsubj"
                && filer.head == Some(arrival_id)
                && topic.surface == "は"
                && dasu_case_link(filer, topic) =>
        {
            (day, ni, Some(filer))
        }
        [day, ni] if role.surface == "が" && staff.deprel == "nsubj" => (day, ni, None),
        _ => return None,
    };
    if day.upos != Some(Upos::Noun)
        || day.deprel != "obl"
        || day.head != Some(arrival_id)
        || ni.surface != "に"
        || !dasu_case_link(day, ni)
        || pause.surface != "、"
        || pause.deprel != "punct"
        || pause.head != Some(action_id)
        || building.upos != Some(Upos::Noun)
        || building.deprel != "nmod"
        || building.head != counter.doc_tok_idx
        || no.surface != "の"
        || !dasu_case_link(building, no)
        || counter.upos != Some(Upos::Noun)
        || counter.deprel != "obl"
        || counter.head != Some(arrival_id)
        || at.surface != "に"
        || !dasu_case_link(counter, at)
        || arrival.upos != Some(Upos::Verb)
        || arrival.lemma.as_deref() != Some("来る")
        || arrival.deprel != "acl"
        || arrival.head != Some(staff_id)
        || !attached_past(arrived, arrival_id)
        || staff.head != Some(action_id)
        || !filing_person(staff)
        || !dasu_case_link(staff, role)
        || action.upos != Some(Upos::Verb)
        || action.lemma.as_deref() != Some("出す")
        || action.deprel != "root"
        || polite.surface != "まし"
        || polite.upos != Some(Upos::Aux)
        || polite.deprel != "aux"
        || polite.head != Some(action_id)
        || !attached_past(past, action_id)
        || period.surface != "。"
        || atoms.iter().any(|a| a.is_locked)
        || atoms
            .windows(2)
            .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
    {
        return None;
    }
    let form = form_parts.last()?;
    if form.deprel != "obj"
        || form.head != Some(action_id)
        || wo.surface != "を"
        || !dasu_case_link(form, wo)
    {
        return None;
    }
    let start = form_start(atoms, atoms.len() - 6, chars)?;
    let (qualifier, label) = purpose(atoms, start, form, chars)?;
    if atoms[qualifier].span != form_parts.first()?.span
        || !matches!(label, "入住申請表" | "住宅申請表")
    {
        return None;
    }

    let place = match building.surface.as_str() {
        "建物" | "建築物" => "建築物".to_owned(),
        "ビル" => localize_noun(building),
        _ if super::return_endpoint::is_place(building) => localize_noun(building),
        _ => return None,
    };
    let counter_text = match counter.surface.as_str() {
        "受付" => super::reception::COUNTER,
        "窓口" => "窗口",
        _ => return None,
    };
    let description = format!("來到{place}的{counter_text}的{}", localize_noun(staff));
    let (opening, filing) = if let Some(person) = filer {
        (
            format!("白天，{}", localize_noun(person)),
            format!("把{label}交給{description}。"),
        )
    } else {
        ("白天，".to_owned(), format!("{description}提交了{label}。"))
    };
    render_paused_form(
        chars,
        doc,
        sentence,
        [[filer.unwrap_or(day), ni], [building, period]],
        [&opening, &filing],
    )
}

fn localize_noun(a: &Atom) -> String {
    translate_single_ja_term(&a.surface, a.lemma.as_deref(), a.upos)
}

fn attached_past(atom: &Atom, owner: usize) -> bool {
    atom.surface == "た"
        && atom.upos == Some(Upos::Aux)
        && atom.deprel == "aux"
        && atom.head == Some(owner)
}

fn render_paused_form(
    chars: &[char],
    doc: &Document,
    sentence: usize,
    [[first, first_end], [second, second_end]]: [[&Atom; 2]; 2],
    [opening, body]: [&str; 2],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if super::ordinary_quote::sentence_touches_quote(chars, doc, sentence) {
        return None;
    }
    let mut clauses = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence);
    let (first_clause, before_pause) = clauses.next()?;
    let (second_clause, after_pause) = clauses.next()?;
    if clauses.next().is_some()
        || before_pause.span.start_char != first.span.start_char
        || before_pause.span.end_char != first_end.span.end_char
        || after_pause.span.start_char != second.span.start_char
        || after_pause.span.end_char != second_end.span.end_char
    {
        return None;
    }
    let split = opening.chars().count();
    let end = split + body.chars().count();
    Some((
        format!("{opening}{body}"),
        vec![
            ClauseAlignment {
                clause: first_clause,
                sentence,
                source_span: before_pause.span,
                target_span: Span {
                    start_char: 0,
                    end_char: split,
                },
            },
            ClauseAlignment {
                clause: second_clause,
                sentence,
                source_span: after_pause.span,
                target_span: Span {
                    start_char: split,
                    end_char: end,
                },
            },
        ],
    ))
}

fn qualified_form(raw: &str) -> bool {
    FORM_NOUNS
        .iter()
        .find_map(|ending| raw.strip_suffix(ending))
        .and_then(|name| named_purpose(name.strip_suffix('の').unwrap_or(name), false))
        .is_some()
}

struct FilingGlossary {
    form: usize,
    date: Option<usize>,
    qualified: bool,
}

fn is_date_glossary(lock: &LockedSpan, chars: &[char]) -> bool {
    predicate_glossary::kind(lock) == Some(GlossaryKind::DomainTerm)
        && matches!(
            chars.get(lock.source_span.start_char..lock.source_span.end_char),
            Some(
                ['何', '日']
                    | ['何', '日', 'に']
                    | ['何', '日', 'ま', 'で']
                    | ['何', '日', 'ま', 'で', 'に']
            )
        )
}

fn single_date_glossary(locks: &SpanLockTable, chars: &[char]) -> Option<Span> {
    let [date] = locks.locks.as_slice() else {
        return None;
    };
    is_date_glossary(date, chars).then_some(date.source_span)
}

fn filing_glossary(locks: &SpanLockTable, chars: &[char]) -> Option<FilingGlossary> {
    let (form, date) = match locks.locks.as_slice() {
        [_] => (0, None),
        [first, _] if is_date_glossary(first, chars) => (1, Some(0)),
        [_, second] if is_date_glossary(second, chars) => (0, Some(1)),
        _ => return None,
    };
    let lock = &locks.locks[form];
    if !matches!(
        predicate_glossary::kind(lock),
        Some(GlossaryKind::Object | GlossaryKind::DomainTerm)
    ) {
        return None;
    }
    let source = chars.get(lock.source_span.start_char..lock.source_span.end_char)?;
    let noun = match source {
        [noun @ .., 'を'] => noun,
        noun if date.is_some() => noun,
        _ => return None,
    };
    let noun: String = noun.iter().collect();
    let qualified = qualified_form(&noun);
    (qualified || FORM_NOUNS.contains(&noun.as_str())).then_some(FilingGlossary {
        form,
        date,
        qualified,
    })
}

pub(super) fn may_restore_glossary(
    locks: &SpanLockTable,
    chars: &[char],
    sentence: &[char],
) -> bool {
    sentence.contains(&'出')
        && !sentence
            .iter()
            .any(|c| matches!(c, '「' | '」' | '『' | '』' | '"' | '“' | '”'))
        && (single_date_glossary(locks, chars).is_some() || filing_glossary(locks, chars).is_some())
}

pub(super) struct FilingRenderLocks {
    pub(super) table: SpanLockTable,
    date: Option<Span>,
    domain_form: Option<Span>,
}

impl FilingRenderLocks {
    pub(super) fn apply(&self, atoms: &mut [Atom]) {
        for atom in atoms.iter_mut().filter(|atom| atom.is_locked) {
            if Some(atom.span) == self.date {
                atom.upos = Some(Upos::Noun);
                atom.lemma = Some(TIME_QUESTION.to_owned());
            } else if Some(atom.span) == self.domain_form {
                atom.lemma = Some(PROTECTED_FORM_OBJECT.to_owned());
            }
        }
    }
}

pub(super) fn glossary_render_locks(
    sentence: usize,
    doc: &Document,
    tokens: &[&Token],
    chars: &[char],
    locks: &SpanLockTable,
) -> Option<FilingRenderLocks> {
    if let Some(date_lock) = single_date_glossary(locks, chars) {
        let original =
            build_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
        let date = original.iter().find_map(|verb| {
            let action = verb.doc_tok_idx?;
            if !has_form_object(&original, verb, chars) {
                return None;
            }
            let span = calendar::filing_date_question(&original, date_lock, action)?;
            let has_recipient = filing_recipient(&original, action, chars).is_some();
            (!physical_argument(&original, action, chars, doc, has_recipient)).then_some(span)
        })?;
        let mut table = locks.clone();
        // Restore the native particles for rendering. Public hits keep the full term.
        table.locks[0].source_span = date;
        return Some(FilingRenderLocks {
            table,
            date: Some(date),
            domain_form: None,
        });
    }

    let glossary = filing_glossary(locks, chars)?;
    let form_span = locks.locks[glossary.form].source_span;
    let original = build_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    let (form_end, action) = original.windows(2).enumerate().find_map(|(end, pair)| {
        let [form, case] = pair else { return None };
        if (case.span.end_char != form_span.end_char
            && (glossary.date.is_none() || form.span.end_char != form_span.end_char))
            || case.surface != "を"
            || form.deprel != "obj"
            || !dasu_case_link(form, case)
        {
            return None;
        }
        let noun = form_start(&original, end, chars)?;
        let first = if glossary.qualified {
            let (owner, _) = purpose(&original, noun, form, chars)?;
            noun_start(&original, owner)
        } else {
            noun
        };
        let action = form.head?;
        (original[first].span.start_char == form_span.start_char
            && original.iter().any(|atom| {
                atom.doc_tok_idx == Some(action) && filing_reading(atom, &original).is_some()
            }))
        .then_some((form.span.end_char, action))
    })?;
    let mut table = locks.clone();
    // Only shorten the rendering spans. Public hits use the original table.
    table.locks[glossary.form].source_span.end_char = form_end;
    let date = if let Some(index) = glossary.date {
        let span =
            calendar::filing_date_question(&original, locks.locks[index].source_span, action)?;
        table.locks[index].source_span = span;
        Some(span)
    } else {
        None
    };
    let form = &table.locks[glossary.form];
    let domain_form = (predicate_glossary::kind(form) == Some(GlossaryKind::DomainTerm))
        .then_some(form.source_span);
    Some(FilingRenderLocks {
        table,
        date,
        domain_form,
    })
}

pub(super) fn is_locked_form_object(
    object: &Atom,
    chars: &[char],
    doc: &Document,
    locks: &SpanLockTable,
) -> bool {
    if !object.is_locked || object.deprel != "obj" {
        return false;
    }
    if !matches!(
        object.lemma.as_deref(),
        Some(LOCKED_OBJECT_ATOM | PROTECTED_FORM_OBJECT)
    ) && !single_domain_form_lock(object, doc, locks)
    {
        return false;
    }
    let raw = spelling(object, chars);
    FORM_NOUNS.contains(&raw.as_str()) || qualified_form(&raw)
}

// A noun-only domain term keeps its original case marker in the sentence.
fn single_domain_form_lock(object: &Atom, doc: &Document, locks: &SpanLockTable) -> bool {
    let [lock] = locks.locks.as_slice() else {
        return false;
    };
    predicate_glossary::kind(lock) == Some(GlossaryKind::DomainTerm)
        && lock.source_span == object.span
        && lock.placeholder == object.surface
        && object
            .doc_tok_idx
            .and_then(|id| doc.tokens.get(id))
            .is_some_and(|token| token.span.end_char == object.span.end_char)
        && doc
            .tokens
            .binary_search_by_key(&object.span.start_char, |token| token.span.start_char)
            .is_ok()
}

fn writable_surface(atoms: &[Atom], end: usize) -> bool {
    let form = &atoms[end];
    atoms
        .get(end + 1)
        .is_some_and(|c| c.surface == "に" && dasu_case_link(form, c))
        && atoms.iter().any(|a| {
            a.doc_tok_idx == form.head
                && !a.is_locked
                && matches!(
                    a.lemma.as_deref().unwrap_or(&a.surface),
                    "書く" | "記入" | "記載"
                )
        })
        && atoms
            .iter()
            .any(|a| a.head == form.head && a.deprel == "obj")
}

fn filing_reading(a: &Atom, atoms: &[Atom]) -> Option<&'static str> {
    if a.is_locked || a.upos != Some(Upos::Verb) {
        return None;
    }
    match a.lemma.as_deref().unwrap_or(&a.surface) {
        "出す" | "提出" => Some(SUBMIT),
        "出せる" => Some(CAN_SUBMIT),
        "出せ"
            if atoms.iter().any(|aux| {
                aux.head == a.doc_tok_idx
                    && aux.deprel == "aux"
                    && !aux.is_locked
                    && matches!(
                        aux.surface.as_str(),
                        "ます" | "まし" | "ませ" | "ました" | "ません"
                    )
            }) =>
        {
            Some(CAN_SUBMIT)
        }
        _ => None,
    }
}

// An office or person receives the document only when its case belongs to this action.
fn recipient(atoms: &[Atom], case: usize, verb: usize, chars: &[char]) -> bool {
    let Some(i) = case.checked_sub(1) else {
        return false;
    };
    let noun = &atoms[i];
    if noun.head != Some(verb) || !dasu_case_link(noun, &atoms[case]) {
        return false;
    }
    let mut first = i;
    while first > 0
        && atoms[first - 1].head == noun.doc_tok_idx
        && atoms[first - 1].deprel == "compound"
        && atoms[first - 1].span.end_char == atoms[first].span.start_char
    {
        first -= 1
    }
    let raw: String = chars[atoms[first].span.start_char..noun.span.end_char]
        .iter()
        .collect();
    is_person(noun, chars)
        || (first < i && super::is_honorific_suffix(&noun.surface))
        || matches!(
            raw.as_str(),
            "受付" | "窓口" | "事務局" | "事務室" | "管理会社" | "担当者" | "係員"
        )
}

// Read the noun that bears the case. A landlord can receive a document
// or accompany its bearer. In 大家のかばん the case belongs to the bag.
fn filing_person(noun: &Atom) -> bool {
    super::is_companion_person(noun)
        || (noun.upos == Some(Upos::Noun)
            && faberline_nlp::lexicon::ja::lookup_ja_gloss(&noun.surface, noun.upos)
                == Some("房東"))
}

fn is_person(noun: &Atom, chars: &[char]) -> bool {
    if matches!(
        noun.lemma.as_deref(),
        Some(PRESENT_RECIPIENT | super::LOCKED_RESIDENT_ATOM)
    ) {
        return true;
    }
    if !noun.is_locked {
        return filing_person(noun);
    }
    let mut original = noun.clone();
    original.upos = Some(Upos::Noun);
    let raw = spelling(noun, chars);
    // A whole glossary entry is one noun in the source document. Its
    // final noun still distinguishes a recipient from that person's desk.
    let name = [
        "にいる",
        "にいた",
        "にいない",
        "にいなかった",
        "に来る",
        "に来た",
        "の",
    ]
    .iter()
    .filter_map(|suffix| raw.rsplit_once(suffix))
    .max_by_key(|(prefix, _)| prefix.len())
    .map_or(raw.as_str(), |(_, head)| head);
    original.surface = name.to_owned();
    matches!(name, "担当者" | "係員") || filing_person(&original)
}

fn is_container(name: &str) -> bool {
    [
        "かばん",
        "鞄",
        "バッグ",
        "箱",
        "封筒",
        "引き出し",
        "ポケット",
    ]
    .iter()
    .any(|end| name.ends_with(end))
}

fn container_source(raw: &str) -> bool {
    raw.strip_suffix("から").is_some_and(is_container)
}

// A second recipient, a named companion or a physical container establishes
// what role belongs to the form's own 出す. A later sending verb cannot supply it.
pub(super) fn has_form_object(atoms: &[Atom], verb: &Atom, chars: &[char]) -> bool {
    let Some(id) = verb.doc_tok_idx else {
        return false;
    };
    filing_reading(verb, atoms).is_some()
        && atoms.windows(2).enumerate().any(|(i, p)| {
            p[0].deprel == "obj"
                && p[0].head == Some(id)
                && p[1].surface == "を"
                && dasu_case_link(&p[0], &p[1])
                && (form_start(atoms, i, chars).is_some() || covered_purpose(&p[0], chars))
        })
}

pub(super) fn has_form_role(atoms: &[Atom], id: usize, chars: &[char]) -> bool {
    filing_recipient(atoms, id, chars).is_some()
        || matches!(together(atoms, id), Some((_, Some((_, true)))))
        || atoms.windows(2).any(|p| {
            p[0].head == Some(id)
                && !p[1].is_locked
                && p[1].surface == "から"
                && dasu_case_link(&p[0], &p[1])
                && is_container(&spelling(&p[0], chars))
        })
}

pub(super) fn files_course_form_at_counter(
    atoms: &[Atom],
    subject: &Atom,
    chars: &[char],
    doc: &Document,
) -> bool {
    let Some(id) = subject.head else { return false };
    if subject.deprel != "nsubj"
        || !atoms.iter().any(|action| {
            action.doc_tok_idx == Some(id)
                && action.deprel == "root"
                && action.lemma.as_deref() == Some("出す")
                && filing_reading(action, atoms) == Some(SUBMIT)
        })
    {
        return false;
    }
    let Some(office) = filing_recipient(atoms, id, chars) else {
        return false;
    };
    matches!(atoms[office].surface.as_str(), "受付" | "窓口")
        && atoms[office].deprel == "obl"
        && atoms[office + 1].surface == "に"
        && !physical_argument(atoms, id, chars, doc, true)
        && atoms.windows(2).enumerate().any(|(index, pair)| {
            let [form, wo] = pair else { return false };
            form.head == Some(id)
                && form.deprel == "obj"
                && wo.surface == "を"
                && dasu_case_link(form, wo)
                && form_start(atoms, index, chars)
                    .and_then(|start| purpose(atoms, start, form, chars))
                    .is_some_and(|(_, label)| label == "課程報名表")
        })
}

// Coordinate place names only with an overt second にも and a common action.
// Preserve an external name's original placeholder within the resulting phrase.
pub(super) fn paired_recipients(
    atoms: &mut Vec<Atom>,
    start: usize,
    day_end: usize,
    id: usize,
    doc: &Document,
) -> bool {
    let Some([other, case, also]) = atoms.get(day_end + 1..day_end + 4) else {
        return false;
    };
    if atoms[day_end].span.end_char != other.span.start_char
        || other.head != Some(id)
        || !other
            .doc_tok_idx
            .and_then(|t| doc.tokens.get(t))
            .is_some_and(|t| {
                t.upos == Some(Upos::Propn)
                    && t.sem_class == Some(faberline_nlp::doc::SemanticClass::Location)
            })
        || other.is_locked && other.lemma.as_deref() != Some(super::LOCKED_PLACE_ATOM)
        || case.is_locked
        || case.surface != "に"
        || !dasu_case_link(other, case)
        || also.is_locked
        || also.surface != "も"
        || also.deprel != "case"
        || also.head != other.doc_tok_idx
        || also.span.start_char != case.span.end_char
    {
        return false;
    }
    let first = &atoms[start];
    let left = if first.is_locked {
        &first.surface
    } else {
        "日中"
    };
    let right = if other.is_locked {
        other.surface.clone()
    } else {
        super::translate_single_ja_term(&other.surface, other.lemma.as_deref(), other.upos)
    };
    let mut noun = other.clone();
    noun.span.start_char = first.span.start_char;
    noun.surface = format!("{left}和{right}");
    noun.lemma = Some(PRESENT_RECIPIENT.to_owned());
    noun.deprel = "obl".to_owned();
    noun.is_locked = true;
    let mut particle = case.clone();
    particle.span.end_char = also.span.end_char;
    atoms.splice(start..day_end + 4, [noun, particle]);
    true
}

fn physical_argument(
    atoms: &[Atom],
    verb: usize,
    chars: &[char],
    doc: &Document,
    has_recipient: bool,
) -> bool {
    // A glossary entry may include the container's source particle.
    if atoms.iter().any(|a| {
        a.is_locked
            && (a.head == Some(verb)
                || (a.deprel == "case"
                    && a.head
                        .and_then(|h| doc.syntax.iter().find(|s| s.token == h))
                        .is_some_and(|s| s.head == Some(verb))))
            && container_source(&spelling(a, chars))
    }) {
        return true;
    }
    atoms.windows(2).enumerate().any(|(i, pair)| {
        let [noun, case] = pair else { return false };
        if noun.head != Some(verb) || !dasu_case_link(noun, case) {
            return false;
        }
        let raw = spelling(noun, chars);
        if has_recipient && case.surface == "に" && purpose_head(atoms, noun, doc).is_some() {
            return false;
        }
        let temporal = direct_quote_time(noun, doc).is_some()
            || is_clock_atom(noun)
            || noun.lemma.as_deref() == Some(TIME_QUESTION)
            || matches!(
                raw.as_str(),
                "日" | "月" | "年" | "時" | "分" | "翌日" | "平日"
            )
            || [
                "月曜日",
                "火曜日",
                "水曜日",
                "木曜日",
                "金曜日",
                "土曜日",
                "日曜日",
            ]
            .contains(&raw.as_str())
            || ["日", "時", "月", "年"].iter().any(|s| {
                raw.strip_suffix(s)
                    .and_then(crate::opaque::parse_cjk_or_ascii_num)
                    .is_some()
            });
        match case.surface.as_str() {
            "から" => !temporal && noun.upos != Some(Upos::Verb),
            "に" if raw == "一緒" => false,
            "に" | "へ" => !temporal && !recipient(atoms, i + 1, verb, chars),
            _ => false,
        }
    })
}

fn purpose_head<'a>(atoms: &'a [Atom], reason: &Atom, doc: &Document) -> Option<&'a Atom> {
    if reason.is_locked || reason.surface != "ため" {
        return None;
    }
    atoms.iter().find(|v| {
        v.deprel == "acl"
            && v.head == reason.doc_tok_idx
            && ((!v.is_locked && v.upos == Some(Upos::Verb))
                || (v.is_locked
                    && v.doc_tok_idx
                        .and_then(|i| doc.tokens.get(i))
                        .is_some_and(|t| t.upos == Some(Upos::Verb) && t.span == v.span)))
    })
}

fn bind_filing_purpose(atoms: &mut Vec<Atom>, doc: &Document, chars: &[char]) {
    for i in (1..atoms.len().saturating_sub(1)).rev() {
        let Some(reason) = atoms.get(i) else { continue };
        let Some(ni) = atoms
            .get(i + 1)
            .filter(|ni| ni.surface == "に" && dasu_case_link(reason, ni))
        else {
            continue;
        };
        let Some(verb) = purpose_head(atoms, reason, doc) else {
            continue;
        };
        let Some(outer) = atoms.iter().find(|a| a.doc_tok_idx == reason.head) else {
            continue;
        };
        let physical_form = filing_reading(outer, atoms).is_some()
            && atoms.iter().enumerate().any(|(k, a)| {
                a.deprel == "obj"
                    && a.head == outer.doc_tok_idx
                    && (covered_purpose(a, chars) || form_start(atoms, k, chars).is_some())
            })
            && atoms.windows(2).any(|p| {
                p[0].head == outer.doc_tok_idx
                    && p[1].surface == "から"
                    && dasu_case_link(&p[0], &p[1])
            });
        if !physical_form && !matches!(outer.lemma.as_deref(), Some(SUBMIT | CAN_SUBMIT)) {
            continue;
        }
        let inner = verb.doc_tok_idx;
        let outer = outer.doc_tok_idx;
        let Some(sentence) = verb
            .doc_tok_idx
            .and_then(|h| doc.syntax.iter().find(|n| n.token == h))
            .map(|n| n.sentence)
        else {
            continue;
        };
        // A preceding は is the matrix topic. Include the objects of the
        // purpose predicate in the embedded clause, leaving that topic outside.
        let start = atoms[..i]
            .iter()
            .rposition(|a| a.surface == "は" || matches!(a.upos, Some(Upos::Punct)))
            .map_or(0, |k| k + 1);
        if !atoms[start..i].iter().any(|a| a.doc_tok_idx == inner)
            || atoms[start..i]
                .iter()
                .any(|a| a.head == outer && a.deprel == "obj")
        {
            continue;
        }
        let ctx = super::ClauseDiscourseCtx {
            source_chars: chars,
            ..Default::default()
        };
        let mut clause = atoms[start..=i].to_vec();
        if verb.is_locked
            && let Some(v) = clause.iter_mut().find(|a| a.doc_tok_idx == inner)
        {
            v.upos = Some(Upos::Verb);
            v.is_locked = false;
            v.lemma = Some(PROTECTED_VERB.to_owned());
        }
        // In a housing application, 部屋を借りる is renting a room. An
        // unrelated loan or a glossary-protected verb keeps its own reading.
        if verb.lemma.as_deref().unwrap_or(&verb.surface) == "借りる"
            && clause.iter().any(|a| {
                a.deprel == "obj"
                    && a.head == inner
                    && matches!(
                        spelling(a, chars).as_str(),
                        "部屋" | "家" | "住宅" | "アパート"
                    )
            })
            && atoms.iter().any(|a| {
                a.deprel == "obj" && a.head == outer && {
                    let raw = spelling(a, chars);
                    ["申込書", "申込み書", "申し込み書"]
                        .iter()
                        .find_map(|suffix| raw.strip_suffix(suffix))
                        .is_some_and(|qualifier| {
                            matches!(qualifier.trim_end_matches('の'), "住宅" | "入居")
                        })
                }
            })
            && let Some(borrow) = clause.iter_mut().find(|a| a.doc_tok_idx == inner)
        {
            borrow.lemma = Some(RENT.to_owned());
        }
        if verb.lemma.as_deref().unwrap_or(&verb.surface) == "受ける"
            && clause.iter().any(|a| {
                a.deprel == "obj"
                    && a.head == inner
                    && matches!(
                        spelling(a, chars).as_str(),
                        "授業" | "講座" | "講習" | "研修"
                    )
            })
            && let Some(take) = clause.iter_mut().find(|a| a.doc_tok_idx == inner)
        {
            take.lemma = Some(ATTEND.to_owned());
        }
        let Some((text, _)) = super::try_translate_purposive_tame(
            &clause,
            doc,
            sentence,
            &ctx,
            super::TargetVariant::ZhHant,
        ) else {
            continue;
        };
        let mut phrase = reason.clone();
        phrase.surface = text;
        phrase.lemma = Some(PURPOSE.to_owned());
        phrase.upos = Some(Upos::Adv);
        phrase.deprel = "advmod".to_owned();
        phrase.is_locked = true;
        phrase.span.start_char = atoms[start].span.start_char;
        phrase.span.end_char = ni.span.end_char;
        for subject in &mut atoms[..start] {
            if subject.deprel == "nsubj" && subject.head == inner {
                subject.head = outer
            }
        }
        atoms.splice(start..=i + 1, [phrase]);
    }
}

fn mark_filing_time(atoms: &mut [Atom], verb: usize, chars: &[char]) {
    for i in 0..atoms.len().saturating_sub(1) {
        let (noun, case) = (&atoms[i], &atoms[i + 1]);
        if noun.head != Some(verb) || case.surface != "に" || !dasu_case_link(noun, case) {
            continue;
        }
        let raw = spelling(noun, chars);
        let time = if noun.is_locked {
            raw.rsplit_once('の')
                .and_then(|(qualifier, head)| {
                    let mut day = noun.clone();
                    day.is_locked = false;
                    day.upos = Some(Upos::Noun);
                    day.surface = qualifier.to_owned();
                    day.lemma = None;
                    super::render_temporal_made_atom(&day).map(|_| head)
                })
                .unwrap_or(raw.as_str())
        } else {
            raw.as_str()
        };
        let text = match time {
            "何時" => "幾點",
            "いつ" => "什麼時候",
            _ => continue,
        };
        let noun = &mut atoms[i];
        if !noun.is_locked {
            noun.surface = text.to_owned();
        }
        noun.is_locked = true;
        noun.lemma = Some(TIME_QUESTION.to_owned());
    }
}

fn office_name(a: &mut Atom) {
    if a.is_locked {
        return;
    }
    let name = match a.surface.as_str() {
        "窓口" => "窗口",
        "受付" => super::reception::COUNTER,
        _ => return,
    };
    a.surface = name.to_owned();
    a.is_locked = true;
}

fn localize_box_source(atoms: &mut [Atom], verb: usize, unqualified_form: bool) {
    let Some((index, owner)) = atoms.windows(2).enumerate().find_map(|(index, group)| {
        let [container, from] = group else {
            return None;
        };
        if container.is_locked
            || container.surface != "箱"
            || container.upos != Some(Upos::Noun)
            || container.head != Some(verb)
            || container.deprel != "obl"
            || from.surface != "から"
            || !dasu_case_link(container, from)
        {
            return None;
        }
        if let [.., owner, no] = &atoms[..index]
            && no.surface == "の"
            && no.span.end_char == container.span.start_char
        {
            return (!owner.is_locked
                && (owner.surface == "受付" || unqualified_form && owner.surface == "机")
                && owner.upos == Some(Upos::Noun)
                && owner.head == container.doc_tok_idx
                && owner.deprel == "nmod"
                && dasu_case_link(owner, no)
                && !atoms.iter().any(|modifier| {
                    modifier.head == owner.doc_tok_idx && modifier.deprel != "case"
                }))
            .then_some((index, Some(index - 2)));
        }
        // Require a bare box when there is no verified genitive. Preserve a
        // caller's protected prefix or another modifier on the box.
        (unqualified_form
            && !atoms[..index].last().is_some_and(|previous| {
                previous.is_locked && previous.span.end_char == container.span.start_char
            })
            && !atoms.iter().any(|modifier| {
                modifier.head == container.doc_tok_idx && modifier.deprel != "case"
            }))
        .then_some((index, None))
    }) else {
        return;
    };
    if let Some(owner) = owner {
        let owner = &mut atoms[owner];
        if owner.surface == "机" {
            owner.surface = "書桌上".to_owned();
            owner.is_locked = true;
        } else {
            office_name(owner);
        }
    }
    let container = &mut atoms[index];
    container.surface = "箱子裡".to_owned();
    container.is_locked = true;
}

// In 表を窓口にいる人に出す the parser may attach を to the intransitive
// いる. The form belongs to 出す; the place belongs to the person.
fn noun_start(atoms: &[Atom], end: usize) -> usize {
    let mut start = end;
    while start > 0
        && atoms[start - 1].deprel == "compound"
        && atoms[start - 1].head == atoms[end].doc_tok_idx
        && atoms[start - 1].span.end_char == atoms[start].span.start_char
    {
        start -= 1;
    }
    start
}

fn noun_text(words: &[Atom], chars: &[char]) -> String {
    let text = |a: &Atom| {
        if a.is_locked {
            a.surface.clone()
        } else {
            super::translate_single_ja_term(&a.surface, a.lemma.as_deref(), a.upos)
        }
    };
    if words.iter().any(|a| a.is_locked) {
        return words.iter().map(text).collect();
    }
    let raw: String = chars[words[0].span.start_char..words.last().unwrap().span.end_char]
        .iter()
        .collect();
    match raw.as_str() {
        "受付" => super::reception::COUNTER.to_owned(),
        "窓口" => "窗口".to_owned(),
        "管理会社" => "管理公司".to_owned(),
        "担当者" => "負責人".to_owned(),
        "担当" => "負責".to_owned(),
        _ => super::translate_single_ja_term(&raw, None, Some(Upos::Noun)),
    }
}

fn relative_time(
    atoms: &[Atom],
    end: usize,
    predicate: &Atom,
    doc: &Document,
    chars: &[char],
) -> Option<(usize, String)> {
    let last = end.checked_sub(1)?;
    let marker = &atoms[last];
    let (i, case) = if matches!(marker.surface.as_str(), "に" | "から" | "まで" | "は") {
        let i = last.checked_sub(1)?;
        (i, marker.surface.as_str())
    } else {
        (last, "")
    };
    let time = &atoms[i];
    // Merging 午前・九時 can drop its token id. The case particle
    // still points to the original clock head in the source document.
    let merged_clock = is_clock_atom(time)
        && marker.head.is_some_and(|id| {
            doc.tokens.get(id).is_some_and(|t| {
                time.span.start_char <= t.span.start_char && t.span.end_char <= time.span.end_char
            }) && doc.syntax.iter().any(|n| {
                n.token == id
                    && n.head == predicate.doc_tok_idx
                    && matches!(n.deprel.as_str(), "advmod" | "obl")
            })
        });
    if !merged_clock
        && (time.head != predicate.doc_tok_idx
            || !(matches!(time.deprel.as_str(), "advmod" | "obl")
                || (case == "は" && time.deprel == "nsubj"))
            || (!case.is_empty() && !dasu_case_link(time, marker)))
    {
        return None;
    }
    let label = |a: &Atom| {
        if is_clock_atom(a) {
            return Some(a.surface.clone());
        }
        let source = spelling(a, chars);
        let known = match source.as_str() {
            "今朝" => Some("今天早上".to_owned()),
            "今夜" | "今晩" => Some("今晚".to_owned()),
            "昨夜" | "昨晩" => Some("昨晚".to_owned()),
            _ if case == "は"
                && source
                    .strip_suffix('日')
                    .and_then(crate::opaque::parse_cjk_or_ascii_num)
                    .is_some_and(|day| (1..=31).contains(&day)) =>
            {
                Some(source.clone())
            }
            _ => {
                let (prefix, clock) = source
                    .strip_prefix("午前")
                    .map(|s| ("上午", s))
                    .or_else(|| source.strip_prefix("午後").map(|s| ("下午", s)))
                    .unwrap_or(("", source.as_str()));
                clock
                    .strip_suffix('時')
                    .and_then(super::clock_number)
                    .map(|hour| format!("{prefix}{}點", super::clock_hour_text(hour)))
            }
        };
        if let Some(value) = known {
            return Some(if a.is_locked && !is_clock_atom(a) {
                a.surface.clone()
            } else {
                value
            });
        }
        if let Some(text) = super::render_temporal_made_atom(a) {
            return Some(text);
        }
        if !a.is_locked {
            return direct_quote_time(a, doc).or_else(|| {
                // An adverb attached to いる modifies the person's presence.
                (a.upos == Some(Upos::Adv) && a.deprel == "advmod").then(|| {
                    super::translate_single_ja_term(&a.surface, a.lemma.as_deref(), a.upos)
                })
            });
        }
        let mut source = a.clone();
        source.is_locked = false;
        source.surface = spelling(a, chars);
        source.upos = Some(Upos::Noun);
        source.lemma = None;
        let adverb = a.deprel == "advmod"
            && faberline_nlp::lexicon::lookup_ja(&source.surface)
                .is_some_and(|h| h.upos_candidates.contains(&Upos::Adv));
        (adverb
            || direct_quote_time(&source, doc).is_some()
            || super::render_temporal_made_atom(&source).is_some())
        .then(|| a.surface.clone())
    };
    let mut text = label(time)?;
    let mut start = i;
    if i >= 2
        && atoms[i - 1].surface == "の"
        && dasu_case_link(&atoms[i - 2], &atoms[i - 1])
        && (atoms[i - 2].head == time.doc_tok_idx
            || (matches!(spelling(time, chars).as_str(), "朝" | "昼" | "夜")
                && atoms[i - 2].deprel == "nmod"
                && atoms
                    .get(end)
                    .is_some_and(|place| atoms[i - 2].head == place.doc_tok_idx)))
        && let Some(prefix) = label(&atoms[i - 2])
    {
        text = prefix + &text;
        start -= 2;
    } else if i > 0
        && matches!(spelling(&atoms[i - 1], chars).as_str(), "午前" | "午後")
        && (atoms[i - 1].head == time.doc_tok_idx || atoms[i - 1].head == predicate.doc_tok_idx)
        && let Some(prefix) = label(&atoms[i - 1])
    {
        text = prefix + &text;
        start -= 1;
    }
    match case {
        "から" => text = format!("自{text}起"),
        "まで" => text = format!("直到{text}"),
        _ => {}
    }
    Some((start, text))
}

fn recipient_description(
    atoms: &[Atom],
    modified: usize,
    chars: &[char],
) -> (usize, usize, String) {
    let mut i = modified;
    let mut start = noun_start(atoms, i);
    let counter = &atoms[i];
    let raw_counter = spelling(counter, chars);
    let number = i.checked_sub(1).filter(|&k| {
        let num = &atoms[k];
        matches!(raw_counter.as_str(), "人" | "名")
            && num.head == counter.doc_tok_idx
            && num.span.end_char == counter.span.start_char
            && matches!(num.deprel.as_str(), "nummod" | "compound")
            && crate::opaque::parse_cjk_or_ascii_num(&super::normalize_decimal_digits(&spelling(
                num, chars,
            )))
            .is_some()
    });
    let mut count = String::new();
    let mut unit = None;
    if let Some(k) = number {
        start = k;
        if atoms[k].is_locked {
            count = atoms[k].surface.clone();
        } else {
            count = super::render_joint_people(&atoms[k].surface)
                .trim_end_matches('人')
                .to_owned();
        }
        unit = Some(counter);
    } else if counter.is_locked
        && raw_counter.strip_suffix(['人', '名']).is_some_and(|n| {
            crate::opaque::parse_cjk_or_ascii_num(&super::normalize_decimal_digits(n)).is_some()
        })
    {
        count = counter.surface.clone();
    }
    let mut name = if count.is_empty() {
        noun_text(&atoms[start..=i], chars)
    } else {
        String::new()
    };
    while atoms[i].deprel == "nmod"
        && atoms
            .get(i + 1)
            .is_some_and(|no| no.surface == "の" && dasu_case_link(&atoms[i], no))
    {
        let Some(n) = atoms.iter().position(|a| a.doc_tok_idx == atoms[i].head) else {
            break;
        };
        if n <= i + 1 || noun_start(atoms, n) != i + 2 {
            break;
        }
        if !name.is_empty() {
            name.push('的');
        }
        name.push_str(&noun_text(&atoms[i + 2..=n], chars));
        i = n;
    }
    if let Some(unit) = unit {
        count.push_str(if unit.is_locked {
            &unit.surface
        } else if name.is_empty() {
            "人"
        } else {
            "位"
        });
    }
    (start, i, count + &name)
}

fn located_recipient(atoms: &mut Vec<Atom>, chars: &[char], doc: &Document) {
    for be_idx in (2..atoms.len()).rev() {
        let Some(be) = atoms.get(be_idx) else {
            continue;
        };
        let action = be.lemma.as_deref().unwrap_or(&be.surface);
        if be.is_locked || !matches!(action, "いる" | "居る" | "来る") || be.deprel != "acl" {
            continue;
        }
        // In 待っていた職員 the location is attached to 待つ. The
        // auxiliary いる still modifies the recipient.
        let activity = atoms
            .get(be_idx - 2)
            .filter(|v| {
                !v.is_locked
                    && v.head == be.doc_tok_idx
                    && v.deprel == "advcl"
                    && atoms[be_idx - 1].surface == "て"
                    && atoms[be_idx - 1].head == v.doc_tok_idx
            })
            .and_then(|v| match v.lemma.as_deref() {
                Some("待つ") => Some((v, "等候")),
                Some("勤める" | "働く") => Some((v, "工作")),
                _ => None,
            });
        let (event, suffix) = activity.unwrap_or((be, ""));
        let event_idx = if activity.is_some() {
            be_idx - 2
        } else {
            be_idx
        };
        let (end_place, after) = relative_time(atoms, event_idx, event, doc, chars)
            .unwrap_or((event_idx, String::new()));
        if end_place < 2 {
            continue;
        }
        let place = &atoms[end_place - 2];
        let ni = &atoms[end_place - 1];
        if !(ni.surface == "に" || (activity.is_some() && ni.surface == "で"))
            || !dasu_case_link(place, ni)
            || place.head != event.doc_tok_idx
        {
            continue;
        }
        let Some(modified) = atoms.iter().position(|a| a.doc_tok_idx == be.head) else {
            continue;
        };
        let (start_person, person_idx, role) = recipient_description(atoms, modified, chars);
        if start_person <= be_idx {
            continue;
        }
        let person = &atoms[person_idx];
        let Some(to) = atoms.get(person_idx + 1) else {
            continue;
        };
        if !matches!(to.surface.as_str(), "に" | "へ" | "と") || !dasu_case_link(person, to) {
            continue;
        }
        let Some(outer) = person.head.filter(|id| {
            atoms
                .iter()
                .any(|v| v.doc_tok_idx == Some(*id) && filing_reading(v, atoms).is_some())
        }) else {
            continue;
        };
        let accompanies = to.surface == "と"
            && together(atoms, outer)
                .and_then(|(_, noun)| noun)
                .is_some_and(|(id, _)| person.doc_tok_idx == Some(id));
        if (to.surface == "と" && !accompanies) || !recipient(atoms, person_idx + 1, outer, chars)
        {
            continue;
        }
        let inflection = &atoms[be_idx + 1..start_person];
        if !inflection
            .iter()
            .all(|a| !a.is_locked && a.head == be.doc_tok_idx && a.deprel == "aux")
        {
            continue;
        }
        let conjugation = inflection
            .iter()
            .map(|a| a.surface.as_str())
            .collect::<String>();
        let relation = match (action == "来る", conjugation.as_str()) {
            (false, form) => match super::reception::location_relation(form) {
                Some(text) => text,
                None => continue,
            },
            (true, "" | "た") => "來到",
            (true, "ない") => "不來",
            (true, "なかった") => "沒來",
            _ => continue,
        };
        let place_first = noun_start(atoms, end_place - 2);
        let (first, before) = relative_time(atoms, place_first, event, doc, chars)
            .unwrap_or((place_first, String::new()));
        let form = (0..atoms.len()).find(|&k| {
            atoms[k].deprel == "obj"
                && ((k < first && atoms[k].head == event.doc_tok_idx)
                    || ((k < first || k > person_idx) && atoms[k].head == Some(outer)))
                && atoms
                    .get(k + 1)
                    .is_some_and(|c| c.surface == "を" && dasu_case_link(&atoms[k], c))
                && (form_start(atoms, k, chars).is_some() || covered_purpose(&atoms[k], chars))
        });
        // The first predicate may link to the relative いる. Keep its
        // own form and connect the two actions through the recipient.
        let preceding = (0..first).rev().find(|&v| {
            let action = &atoms[v];
            action.deprel == "advcl"
                && (action.head == event.doc_tok_idx || action.head == Some(outer))
                && linked_clause(atoms, v)
                && (0..v).any(|k| {
                    atoms[k].deprel == "obj"
                        && atoms[k].head == action.doc_tok_idx
                        && atoms
                            .get(k + 1)
                            .is_some_and(|a| a.surface == "を" && dasu_case_link(&atoms[k], a))
                        && (form_start(atoms, k, chars).is_some()
                            || covered_purpose(&atoms[k], chars))
                })
        });
        if form.is_none() && preceding.is_none() {
            continue;
        }
        let mut receiver = person.clone();
        let location = noun_text(&atoms[place_first..end_place - 1], chars);
        let time = before + &after;
        let relation = if time.is_empty() {
            relation
        } else {
            relation.trim_start_matches("當時")
        };
        receiver.surface = format!("{time}{relation}{location}{suffix}的{role}");
        receiver.lemma = Some(PRESENT_RECIPIENT.to_owned());
        receiver.is_locked = true;
        receiver.span.start_char = atoms[first].span.start_char;
        let inner = event.doc_tok_idx;
        for i in 0..first {
            if atoms[i].deprel == "nsubj"
                && atoms[i].head == inner
                && atoms
                    .get(i + 1)
                    .is_some_and(|case| case.surface == "は" && dasu_case_link(&atoms[i], case))
            {
                atoms[i].head = Some(outer);
            }
        }
        if let Some(form) = form {
            atoms[form].head = Some(outer);
        }
        if let Some(v) = preceding {
            atoms[v].head = Some(outer);
        }
        atoms.splice(first..=person_idx, [receiver]);
    }
}

fn filing_recipient(atoms: &[Atom], verb: usize, chars: &[char]) -> Option<usize> {
    atoms.iter().enumerate().find_map(|(i, a)| {
        (matches!(a.surface.as_str(), "に" | "へ") && recipient(atoms, i, verb, chars))
            .then(|| i - 1)
    })
}

// 一緒に belongs to the filing action. An immediately preceding Nと
// can name the person or item that accompanies the application.
pub(super) fn together(atoms: &[Atom], verb: usize) -> Option<(usize, Option<(usize, bool)>)> {
    let i = atoms.windows(2).position(|pair| {
        let [word, case] = pair else { return false };
        !word.is_locked
            && word.surface == "一緒"
            && word.head == Some(verb)
            && case.surface == "に"
            && dasu_case_link(word, case)
    })?;
    let companion = i.checked_sub(2).and_then(|start| {
        let noun = &atoms[start];
        let to = &atoms[start + 1];
        (noun.head == Some(verb)
            && to.surface == "と"
            && dasu_case_link(noun, to)
            && to.span.end_char == atoms[i].span.start_char)
            .then_some((
                noun.doc_tok_idx?,
                filing_person(noun)
                    || (super::is_honorific_suffix(&noun.surface)
                        && start.checked_sub(1).is_some_and(|n| {
                            atoms[n].head == noun.doc_tok_idx && atoms[n].deprel == "compound"
                        }))
                    || matches!(
                        noun.lemma.as_deref(),
                        Some(super::LOCKED_RESIDENT_ATOM | PRESENT_RECIPIENT)
                    ),
            ))
    });
    Some((atoms[i].doc_tok_idx?, companion))
}

pub(super) fn counted_recipient(source: &[Atom], end: &Atom, chars: &[char]) -> Option<String> {
    source.iter().enumerate().find_map(|(i, unit)| {
        if unit.head != end.doc_tok_idx
            || unit.deprel != "nmod"
            || unit.span.end_char > chars.len()
            || !matches!(spelling(unit, chars).as_str(), "人" | "名")
        {
            return None;
        }
        let (first, last, label) = recipient_description(source, i, chars);
        let extra_modifier = source.iter().enumerate().any(|(j, a)| {
            !(first..=last).contains(&j)
                && matches!(
                    a.deprel.as_str(),
                    "nmod" | "acl" | "amod" | "compound" | "det"
                )
                && source[first..=last]
                    .iter()
                    .any(|part| part.doc_tok_idx == a.head)
        });
        (first < i && source[last].doc_tok_idx == end.doc_tok_idx && !extra_modifier)
            .then_some(label)
    })
}

pub(super) fn companion_label(
    source: &[Atom],
    id: usize,
    person: bool,
    group: &super::Bunsetsu,
    target: super::TargetVariant,
    chars: &[char],
) -> Option<String> {
    let end = source.iter().position(|a| a.doc_tok_idx == Some(id))?;
    let person = person
        || (source[end].is_locked
            && source[end].span.end_char <= chars.len()
            && is_person(&source[end], chars));
    let mut start = end;
    while let Some(i) = start.checked_sub(1) {
        let before = &source[i];
        let attached = matches!(
            before.deprel.as_str(),
            "nmod" | "amod" | "compound" | "nummod" | "det"
        ) && source[start..=end]
            .iter()
            .any(|a| a.doc_tok_idx == before.head);
        let genitive = before.surface == "の"
            && i > 0
            && dasu_case_link(&source[i - 1], before)
            && source[start..=end]
                .iter()
                .any(|a| a.doc_tok_idx == source[i - 1].head);
        if !attached && !genitive {
            break;
        }
        start = i;
    }
    let counted = (start..=end).find_map(|i| {
        if !person
            || source[end].span.end_char > chars.len()
            || !matches!(spelling(&source[i], chars).as_str(), "人" | "名")
        {
            return None;
        }
        let (first, last, text) = recipient_description(source, i, chars);
        (first == start && last == end).then_some(text)
    });
    let noun = counted.unwrap_or_else(|| {
        let mut noun = group.clone();
        noun.atoms = source[start..=end].to_vec();
        super::render_bunsetsu_np(&noun, target)
    });
    Some(if person {
        format!("和{noun}一起")
    } else {
        format!("連同{noun}")
    })
}

fn mark_recipient(atoms: &mut [Atom], i: usize, role: &str) {
    let person = atoms[i].doc_tok_idx;
    for modifier in &mut atoms[..i] {
        if modifier.head == person && modifier.deprel == "nmod" {
            office_name(modifier);
        }
    }
    office_name(&mut atoms[i]);
    atoms[i].lemma = Some(role.to_owned());
}

// A coordinated action can keep the preceding action's object. Both the
// link between the verbs and the receiving argument belong to the source.
fn contrast_link(atoms: &[Atom], verb: usize) -> Option<usize> {
    let action = &atoms[verb];
    let id = action.doc_tok_idx?;
    if action.is_locked || action.upos != Some(Upos::Verb) {
        return None;
    }
    let link = (verb + 1..atoms.len()).find(|&i| {
        let a = &atoms[i];
        a.is_locked || a.head != Some(id) || a.deprel != "aux" || a.upos != Some(Upos::Aux)
    })?;
    let mark = &atoms[link];
    (!mark.is_locked
        && mark.head == Some(id)
        && ((mark.surface == "が" && matches!(mark.deprel.as_str(), "case" | "mark"))
            || (matches!(mark.surface.as_str(), "けれど" | "けれども" | "けど")
                && mark.deprel == "mark")))
        .then_some(link)
}

fn linked_clause(atoms: &[Atom], verb: usize) -> bool {
    atoms
        .get(verb + 1)
        .is_some_and(|a| !a.is_locked && matches!(a.surface.as_str(), "て" | "、" | ","))
        || contrast_link(atoms, verb).is_some()
}

fn mark_form_contrasts(atoms: &mut [Atom], chars: &[char]) {
    for i in 0..atoms.len() {
        let form = &atoms[i];
        if form.deprel != "obj"
            || !atoms
                .get(i + 1)
                .is_some_and(|a| a.surface == "を" && dasu_case_link(form, a))
            || (form_start(atoms, i, chars).is_none() && !covered_purpose(form, chars))
        {
            continue;
        }
        let Some(v) = (i + 1..atoms.len()).find(|&k| atoms[k].doc_tok_idx == form.head) else {
            continue;
        };
        let Some(link) = contrast_link(atoms, v) else {
            continue;
        };
        // が after this finite action attaches to the verb. が on a
        // noun is the subject marker and keeps its original analysis.
        if atoms[link].surface == "が"
            && matches!(atoms[v].deprel.as_str(), "nsubj" | "advcl")
            && atoms[link + 1..]
                .iter()
                .any(|a| a.doc_tok_idx.is_some() && a.doc_tok_idx == atoms[v].head)
        {
            atoms[v].deprel = "advcl".to_owned();
            atoms[link].upos = Some(Upos::Sconj);
            atoms[link].deprel = "mark".to_owned();
            atoms[link].lemma = Some(CONTRAST.to_owned());
        }
    }
}

// A complete glossary phrase can be tagged as a relative verb on the
// application, its recipient, or the container it is taken from.
fn bind_locked_adjunct(atoms: &mut [Atom], action: usize, form: usize, chars: &[char]) {
    for i in 0..atoms.len() {
        let manner = &atoms[i];
        if !manner.is_locked || !manner.surface.starts_with("[[PH") {
            continue;
        }
        let raw = spelling(manner, chars);
        let source = raw.strip_suffix('は').unwrap_or(&raw);
        let from_container = container_source(source);
        if !from_container
            && !source
                .strip_suffix("と一緒に")
                .is_some_and(|s| !s.is_empty())
        {
            continue;
        }
        let parent = manner.head;
        let recipient = atoms
            .iter()
            .position(|a| a.doc_tok_idx.is_some() && a.doc_tok_idx == parent);
        let on_argument =
            manner.deprel == "acl" || (manner.deprel == "compound" && recipient == Some(form));
        let verb = if on_argument {
            recipient.and_then(|r| atoms[r].head)
        } else {
            parent
        };
        let Some(v) = verb else { continue };
        let Some(next) = (i + 1..atoms.len()).find(|&k| atoms[k].doc_tok_idx == Some(v)) else {
            continue;
        };
        let office = filing_recipient(atoms, v, chars);
        let form_argument = action == next
            && recipient.is_some_and(|r| {
                r == form
                    || atoms.get(r + 1).is_some_and(|case| {
                        case.surface == "から" && dasu_case_link(&atoms[r], case)
                    })
            });
        if filing_reading(&atoms[next], atoms).is_none()
            || (on_argument && (office.is_none() || office != recipient) && !form_argument)
            || (action != next && (from_container || office.is_none()))
            || atoms[action.min(i)..next].iter().any(super::is_quote_mark)
        {
            continue;
        }
        let adjunct = manner.doc_tok_idx;
        if action != next
            && (action >= i
                || atoms[action].head != adjunct
                || !linked_clause(atoms, action)
                || atoms.iter().any(|a| a.head == Some(v) && a.deprel == "obj"))
        {
            continue;
        }
        let previous = atoms[action].doc_tok_idx;
        for a in &mut atoms[..i] {
            if a.head == adjunct
                && (a.doc_tok_idx == previous
                    || matches!(a.deprel.as_str(), "nsubj" | "advmod" | "obl"))
            {
                a.head = Some(v);
            }
        }
        atoms[i].head = Some(v);
        atoms[i].deprel = "advmod".to_owned();
        atoms[i].upos = Some(Upos::Adv);
        atoms[i].lemma = Some(LOCKED_ADJUNCT.to_owned());
    }
}

fn mark_shared_form(
    atoms: &mut [Atom],
    form: usize,
    first: usize,
    chars: &[char],
    doc: &Document,
) -> Option<()> {
    // A verbal noun such as 印刷 can govern the form while its light
    // verb する carries the clause link.
    let first = match atoms.get(first + 1) {
        Some(light)
            if !light.is_locked
                && light.lemma.as_deref() == Some("する")
                && atoms[first].deprel == "advcl"
                && atoms[first].head == light.doc_tok_idx =>
        {
            first + 1
        }
        _ => first,
    };
    let previous = &atoms[first];
    let after = previous.deprel == "obl"
        && atoms.get(first + 1..first + 3).is_some_and(|p| {
            p[0].surface == "て"
                && p[1].surface == "から"
                && p.iter()
                    .all(|a| a.head == previous.doc_tok_idx && !a.is_locked)
        });
    if form >= first
        || (previous.deprel != "advcl" && !after)
        || previous.is_locked
        || !linked_clause(atoms, first)
        || atoms.windows(2).any(|w| {
            w[0].head == previous.doc_tok_idx
                && w[1].surface == "と"
                && dasu_case_link(&w[0], &w[1])
                && !previous
                    .doc_tok_idx
                    .and_then(|v| together(atoms, v))
                    .and_then(|(_, companion)| companion)
                    .is_some_and(|(id, _)| w[0].doc_tok_idx == Some(id))
        })
    {
        return None;
    }
    let mut next = (first + 1..atoms.len()).find(|&i| atoms[i].doc_tok_idx == previous.head)?;
    // An adjective on the accompanying item can become the parser's
    // next predicate. Its item must link to the same 一緒に filing.
    if atoms[next].deprel == "amod" {
        let item = atoms.iter().find(|a| a.doc_tok_idx == atoms[next].head)?;
        let owner = item.head?;
        let (_, companion) = together(atoms, owner)?;
        if companion.map(|(id, _)| id) != item.doc_tok_idx {
            return None;
        }
        next = (next + 1..atoms.len()).find(|&i| atoms[i].doc_tok_idx == Some(owner))?;
    }
    let reading = filing_reading(&atoms[next], atoms)?;
    let verb = atoms[next].doc_tok_idx?;
    let office = filing_recipient(atoms, verb, chars)?;
    if atoms[form + 1..next]
        .iter()
        .any(|a| super::is_quote_mark(a) || matches!(a.surface.as_str(), "“" | "”" | "\""))
        || atoms
            .iter()
            .any(|a| a.head == Some(verb) && a.deprel == "obj")
    {
        return None;
    }
    // A new subject cancels the shared object. A time topicalized with は
    // can receive the same subject tag without introducing another actor.
    let manner = together(atoms, verb).map(|(id, _)| id);
    let mut times = Vec::new();
    for (i, a) in atoms.iter().enumerate().filter(|(i, a)| {
        *i != office
            && a.doc_tok_idx != manner
            && a.head == Some(verb)
            && a.deprel == "nsubj"
            && a.span.start_char > previous.span.end_char
    }) {
        let wa = atoms.get(i + 1)?;
        if wa.surface != "は" || !dasu_case_link(a, wa) {
            return None;
        }
        let (start, time) = relative_time(atoms, i + 2, &atoms[next], doc, chars)?;
        if start == i && !a.is_locked {
            times.push((i, time));
        }
    }
    mark_filing_time(atoms, verb, chars);
    if physical_argument(atoms, verb, chars, doc, true) {
        return None;
    }
    for (i, time) in times {
        atoms[i].surface = time;
        atoms[i].is_locked = true;
    }
    atoms[next].lemma = Some(reading.to_owned());
    mark_recipient(atoms, office, SHARED_FORM_RECIPIENT);
    Some(())
}

pub(super) fn normalize(atoms: &mut Vec<Atom>, chars: &[char], doc: &Document) {
    mark_form_contrasts(atoms, chars);
    located_recipient(atoms, chars, doc);
    for end in (0..atoms.len()).rev() {
        let Some(form) = atoms.get(end) else { continue };
        let covered = covered_purpose(form, chars);
        let Some(start) = form_start(atoms, end, chars).or_else(|| covered.then_some(end)) else {
            continue;
        };
        let context = purpose(atoms, start, form, chars);
        let mut filing = false;
        if form.deprel == "obj"
            && atoms
                .get(end + 1)
                .is_some_and(|wo| wo.surface == "を" && dasu_case_link(form, wo))
            && let Some(v) = atoms.iter().position(|a| a.doc_tok_idx == form.head)
        {
            bind_locked_adjunct(atoms, v, end, chars);
            filing = mark_shared_form(atoms, end, v, chars, doc).is_some();
            if let Some(reading) = filing_reading(&atoms[v], atoms)
                && let Some(verb) = atoms[v].doc_tok_idx
            {
                mark_filing_time(atoms, verb, chars);
                let office = filing_recipient(atoms, verb, chars);
                if atoms[v].surface == "提出"
                    || ((context.is_some() || office.is_some() || covered)
                        && !physical_argument(atoms, verb, chars, doc, office.is_some()))
                {
                    atoms[v].lemma = Some(reading.to_owned());
                    filing = true;
                    if let Some(i) = office {
                        mark_recipient(atoms, i, OFFICE);
                    }
                } else {
                    let unqualified = context.is_none()
                        && atoms[start..=end].iter().all(|part| !part.is_locked)
                        && !atoms[..start]
                            .iter()
                            .chain(&atoms[end + 1..])
                            .any(|modifier| {
                                modifier.head == atoms[end].doc_tok_idx
                                    && matches!(
                                        modifier.deprel.as_str(),
                                        "compound" | "nmod" | "amod" | "det" | "nummod" | "acl"
                                    )
                            });
                    if atoms[v].lemma.as_deref() == Some("出す")
                        && (unqualified || context.is_some_and(|(_, label)| label == "課程報名表"))
                    {
                        localize_box_source(atoms, verb, unqualified);
                    }
                    if let Some((manner, _)) = together(atoms, verb)
                        && let Some(word) = atoms.iter_mut().find(|a| a.doc_tok_idx == Some(manner))
                    {
                        word.lemma = Some(EXTRACTION_MANNER.to_owned());
                    }
                }
            }
        }
        let writing = writable_surface(atoms, end);
        if writing {
            atoms[end + 1].surface = "で".to_owned();
        }
        let form = &atoms[end];
        if form.is_locked && start == end && context.is_none() {
            if writing {
                atoms[end].surface.push('上');
            }
            continue;
        }
        let (first, target) = match context {
            Some(pair) => pair,
            None if filing => (start, "申請表"),
            None => continue,
        };
        let mut noun = form.clone();
        let mut first = first;
        let mut prefix = String::new();
        if first < start {
            let owner = atoms[first].doc_tok_idx;
            let finish = first;
            while first > 0
                && atoms[first - 1].head == owner
                && atoms[first - 1].deprel == "compound"
                && atoms[first - 1].span.end_char == atoms[first].span.start_char
            {
                first -= 1
            }
            let words = &atoms[first..finish];
            let raw = words.iter().map(|a| a.surface.as_str()).collect::<String>();
            prefix = match raw.as_str() {
                "日本語" => "日語".to_owned(),
                "英会話" => "英語會話".to_owned(),
                "料理" if target == "課程報名表" => "烹飪".to_owned(),
                _ => words
                    .iter()
                    .map(|a| {
                        if a.is_locked {
                            a.surface.clone()
                        } else {
                            super::translate_single_ja_term(&a.surface, a.lemma.as_deref(), a.upos)
                        }
                    })
                    .collect(),
            };
            for before in &mut atoms[..first] {
                if before.head == owner {
                    before.head = noun.doc_tok_idx;
                }
            }
        }
        let qualifier = target.trim_end_matches("報名表").trim_end_matches("申請表");
        let kind = target.strip_prefix(qualifier).unwrap_or(target);
        let domain = context
            .map(|(i, _)| &atoms[i])
            .filter(|a| a.is_locked)
            .map_or(qualifier, |a| a.surface.as_str());
        let form_name = if noun.is_locked && start == end {
            noun.surface.clone()
        } else if noun.is_locked {
            format!("{}{}", kind.trim_end_matches('表'), noun.surface)
        } else if start < end && atoms[start].is_locked {
            format!("{}表", atoms[start].surface)
        } else {
            kind.to_owned()
        };
        noun.surface = prefix + domain + &form_name;
        if writing {
            noun.surface.push('上');
        }
        noun.span.start_char = atoms[first].span.start_char;
        noun.is_locked = true;
        atoms.splice(first..=end, [noun]);
    }
    bind_filing_purpose(atoms, doc, chars);
}

#[cfg(test)]
mod tests {
    use faberline_nlp::Span;
    use faberline_nlp::doc::model::Backend;

    use crate::{
        GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslationGlossary,
        analyze_and_translate,
    };

    fn entry(term: &str, replacement: &str) -> GlossaryEntry {
        GlossaryEntry {
            canonical: term.into(),
            surfaces: vec![term.into()],
            targets: [(TargetVariant::ZhHant, replacement.into())].into(),
            ..GlossaryEntry::default()
        }
    }

    fn form_glossary(kind: GlossaryKind, term: &str) -> TranslationGlossary {
        let mut glossary = TranslationGlossary::new();
        let entries = match kind {
            GlossaryKind::Object => &mut glossary.objects,
            GlossaryKind::DomainTerm => &mut glossary.domain_terms,
            _ => unreachable!("expected a form glossary kind"),
        };
        entries.push(entry(term, "指定表單"));
        glossary
    }

    fn span_text(text: &str, span: Span) -> String {
        text.chars()
            .skip(span.start_char)
            .take(span.end_char - span.start_char)
            .collect()
    }

    fn check_form_glossary_with_object_case(kind: GlossaryKind) {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (term, form) in [("申込書を", "課程指定表單"), ("講座の申込書を", "指定表單")]
        {
            let glossary = form_glossary(kind, term);
            for (source, expected) in [
                (
                    "今月は何日までに講座の申込書を出しますか。",
                    format!("這個月最晚幾號交{form}？"),
                ),
                (
                    "今月は何日に講座の申込書を出しますか。",
                    format!("這個月幾號交{form}？"),
                ),
                (
                    "鞄から講座の申込書を出しました。",
                    format!("從包包拿出了{form}。"),
                ),
                (
                    "私は机の引き出しから講座の申込書を出しました。",
                    format!("我從書桌的抽屜拿出了{form}。"),
                ),
            ] {
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(result.target_text, expected, "{source}: {term}");
                let [hit] = result.glossary_hits.as_slice() else {
                    panic!("expected one glossary hit for {source}: {term}");
                };
                let start_char = source[..source.find(term).unwrap()].chars().count();
                assert_eq!(hit.kind, kind);
                assert_eq!(hit.source_span.start_char, start_char);
                assert_eq!(hit.source_span.end_char, start_char + term.chars().count());
                assert_eq!(span_text(&result.target_text, hit.target_span), "指定表單");
            }
        }
    }

    #[test]
    fn form_glossary_with_object_case_preserves_filing_and_extraction() {
        for kind in [GlossaryKind::Object, GlossaryKind::DomainTerm] {
            check_form_glossary_with_object_case(kind);
        }
    }

    #[test]
    fn course_form_distinguishes_a_counter_box_from_a_filing_destination() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "田中さんは受付の箱から講座の申込書を出しました。",
                "田中從櫃檯的箱子裡拿出了課程報名表。",
            ),
            (
                "田中さんは受付に講座の申込書を出しました。",
                "田中向櫃檯交了課程報名表。",
            ),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected);
        }
    }

    #[test]
    fn unqualified_application_forms_keep_the_box_on_the_extraction_action() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "田中さんは受付の箱から申込書を出しました。",
                "田中從櫃檯的箱子裡拿出了申請表。",
            ),
            (
                "田中さんは箱から申込書を出しました。それから、受付に申込書を出しました。",
                "田中從箱子裡拿出了申請表。然後，向櫃檯交了申請表。",
            ),
            (
                "田中さんは受付に申込書を出しました。",
                "田中向櫃檯交了申請表。",
            ),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
        let mixed = analyze_and_translate(
            "山田さんは受付に講座の申込書を出しました。鈴木さんは机の箱から申込書を出しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            mixed.target_text.split_once('。').unwrap().1,
            "鈴木從書桌上的箱子裡拿出了申請表。"
        );
    }

    #[test]
    fn housing_form_mail_keeps_the_companion_and_the_postal_destination() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let mail = analyze_and_translate(
            "日中に、私は大家と一緒に近くの郵便局へ入居申込書を送りました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            mail.target_text,
            "白天，我和房東一起把入住申請表寄到附近的郵局。"
        );
        let [time, shipment] = mail.clause_alignments.as_slice() else {
            panic!("expected both original clauses");
        };
        assert_eq!(
            time.source_span,
            Span {
                start_char: 0,
                end_char: 3
            }
        );
        assert_eq!(
            shipment.source_span,
            Span {
                start_char: 4,
                end_char: 31
            }
        );
        assert_eq!(span_text(&mail.target_text, time.target_span), "白天，");
        assert_eq!(
            span_text(&mail.target_text, shipment.target_span),
            "我和房東一起把入住申請表寄到附近的郵局。"
        );

        let recipient = analyze_and_translate(
            "私は日中に、大家に入居申込書を送りました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(recipient.target_text, "我白天給房東寄送了入住申請表。");
    }

    #[test]
    fn housing_form_filing_keeps_arrival_inside_the_staff_description() {
        let glossary = TranslationGlossary::new();
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, opening, filing) in [
                (
                    "私は日中に、建物の受付に来た職員に入居申込書を出しました。",
                    "白天，我",
                    "把入住申請表交給來到建築物的櫃檯的職員。",
                ),
                (
                    "日中に、建物の受付に来た職員が入居申込書を出しました。",
                    "白天，",
                    "來到建築物的櫃檯的職員提交了入住申請表。",
                ),
            ] {
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(result.target_text, format!("{opening}{filing}"));
                let [before, after] = result.clause_alignments.as_slice() else {
                    panic!("expected two original clauses for {source}");
                };
                let (first, second) = source.split_once('、').unwrap();
                assert_eq!(span_text(source, before.source_span), first);
                assert_eq!(span_text(source, after.source_span), second);
                assert_eq!(span_text(&result.target_text, before.target_span), opening);
                assert_eq!(span_text(&result.target_text, after.target_span), filing);
            }
        }
    }

    #[test]
    fn housing_form_filing_preserves_caller_glossary_spans() {
        let source = "私は日中に、建物の受付に来た職員に入居申込書を出しました。";
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = form_glossary(GlossaryKind::DomainTerm, "入居申込書");
        let locked =
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        let [hit] = locked.glossary_hits.as_slice() else {
            panic!("expected the caller's form term");
        };
        assert_eq!(span_text(source, hit.source_span), "入居申込書");
        assert_eq!(span_text(&locked.target_text, hit.target_span), "指定表單");
    }

    #[test]
    fn noun_only_domain_form_keeps_the_drawer_as_its_source() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let source = "私は机の引き出しから講座の申込書を出しました。";
        for (term, qualifier) in [("講座の申込書", ""), ("申込書", "課程")] {
            let glossary = form_glossary(GlossaryKind::DomainTerm, term);
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(
                result.target_text,
                format!("我從書桌的抽屜拿出了{qualifier}指定表單。")
            );
            let [hit] = result.glossary_hits.as_slice() else {
                panic!("expected one glossary hit for {term}");
            };
            assert_eq!(hit.kind, GlossaryKind::DomainTerm);
            assert_eq!(span_text(source, hit.source_span), term);
            assert_eq!(span_text(&result.target_text, hit.target_span), "指定表單");
        }
    }

    #[test]
    fn a_drawer_source_for_another_object_keeps_the_form_on_its_filing_action() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = form_glossary(GlossaryKind::DomainTerm, "講座の申込書");
        let result = analyze_and_translate(
            "私は机の引き出しから本を出して、講座の申込書を受付に出しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            result.target_text,
            "我從書桌的抽屜拿出書，向櫃檯交了指定表單。"
        );
    }

    const FILING_DATE_QUESTIONS: [(&str, &[&str], &str); 2] = [
        (
            "今月は何日までに講座の申込書を出しますか。",
            &["何日", "何日まで", "何日までに"],
            "這個月最晚幾日交",
        ),
        (
            "今月は何日に講座の申込書を出しますか。",
            &["何日", "何日に"],
            "這個月幾日交",
        ),
    ];

    #[test]
    fn date_glossary_keeps_the_filing_question_and_full_span() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, dates, prefix) in FILING_DATE_QUESTIONS {
            for &date in dates {
                let glossary = TranslationGlossary {
                    domain_terms: vec![entry(date, "幾日")],
                    ..TranslationGlossary::new()
                };
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(
                    result.target_text,
                    format!("{prefix}課程報名表？"),
                    "{source}: {date}"
                );
                let [hit] = result.glossary_hits.as_slice() else {
                    panic!("expected one glossary hit for {source}: {date}");
                };
                assert_eq!(hit.kind, GlossaryKind::DomainTerm);
                assert_eq!(span_text(source, hit.source_span), date);
                assert_eq!(span_text(&result.target_text, hit.target_span), "幾日");
            }
        }
    }

    #[test]
    fn date_glossary_does_not_reclassify_another_action_frequency_or_extraction() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, date, expected) in [
            (
                "資料を何日までに読み、講座の申込書を出しますか。",
                "何日までに",
                "幾日讀資料，交課程報名表嗎？",
            ),
            (
                "何日に一回講座の申込書を出しますか。",
                "何日に",
                "一回幾日交課程報名表嗎？",
            ),
            (
                "今月は何日に机の引き出しから講座の申込書を出しますか。",
                "何日に",
                "這個月從幾日的書桌的抽屜拿出課程報名表嗎？",
            ),
        ] {
            let glossary = TranslationGlossary {
                domain_terms: vec![entry(date, "幾日")],
                ..TranslationGlossary::new()
            };
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}: {date}");
        }
    }

    fn check_date_and_form_glossaries(form_kind: GlossaryKind) {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, dates, prefix) in FILING_DATE_QUESTIONS {
            for date in dates {
                for (form, qualifier) in [
                    ("申込書", "課程"),
                    ("申込書を", "課程"),
                    ("講座の申込書", ""),
                    ("講座の申込書を", ""),
                ] {
                    let mut glossary = form_glossary(form_kind, form);
                    glossary.domain_terms.push(entry(date, "幾日"));
                    let result =
                        analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                            .unwrap();
                    assert_eq!(
                        result.target_text,
                        format!("{prefix}{qualifier}指定表單？"),
                        "{source}: {date} and {form}"
                    );
                    let [time, object] = result.glossary_hits.as_slice() else {
                        panic!("expected two glossary hits for {source}: {date} and {form}");
                    };
                    assert_eq!(time.kind, GlossaryKind::DomainTerm);
                    assert_eq!(object.kind, form_kind);
                    assert_eq!(span_text(source, time.source_span), *date);
                    assert_eq!(span_text(source, object.source_span), form);
                    assert_eq!(span_text(&result.target_text, time.target_span), "幾日");
                    assert_eq!(
                        span_text(&result.target_text, object.target_span),
                        "指定表單"
                    );
                    assert!(time.target_span.end_char <= object.target_span.start_char);
                }
            }
        }
    }

    #[test]
    fn date_and_form_glossaries_preserve_both_roles_and_spans() {
        for kind in [GlossaryKind::Object, GlossaryKind::DomainTerm] {
            check_date_and_form_glossaries(kind);
        }
    }

    #[test]
    fn domain_terms_require_a_form_and_its_filing_action() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, term, replacement, expected) in [
            (
                "今月は何日に申込書を読みますか。",
                "申込書を",
                "指定表單",
                "這個月幾日指定表單讀嗎？",
            ),
            (
                "今月は何日に鉛筆を出しますか。",
                "鉛筆を",
                "指定鉛筆",
                "這個月幾日指定鉛筆拿出嗎？",
            ),
        ] {
            let glossary = TranslationGlossary {
                domain_terms: vec![entry("何日に", "幾日"), entry(term, replacement)],
                ..TranslationGlossary::new()
            };
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected);
        }
    }

    #[test]
    fn date_glossary_on_another_action_does_not_move_to_filing() {
        let glossary = TranslationGlossary {
            domain_terms: vec![entry("何日までに", "幾日")],
            objects: vec![entry("講座の申込書", "指定表單")],
            ..TranslationGlossary::new()
        };
        let result = analyze_and_translate(
            "資料を何日までに読み、講座の申込書を出しますか。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(result.target_text, "幾日讀資料，交指定表單嗎？");
    }
}
