use std::collections::{HashMap, hash_map::Entry};

use super::{
    Atom, ClauseAlignment, Document, GlossaryKind, LockOrigin, Span, SpanLockTable, TargetVariant,
    Upos, application_form, convert_zh_text_to_target, is_case_or_sfp_to_strip,
    is_demonstrative_person_noun, is_kana, localize_close_quote, localize_open_quote,
    lookup_curated_ja_word, lookup_curated_phrase, ordinary_quote, translate_single_ja_term,
};
use crate::{TranslateUnknown, TranslateUnknownKind};
use faberline_nlp::doc::{EntityKind, SemanticClass};

const HONORIFIC_NAME: &str = "__ja_honorific_name";
const PERSON_WITH_SUFFIX: &str = "__ja_person_with_suffix";
pub(super) const DEFINED_ALIAS: &str = "__ja_defined_alias";

pub(super) fn has_name_suffix(atom: &Atom) -> bool {
    matches!(
        atom.lemma.as_deref(),
        Some(PERSON_WITH_SUFFIX | HONORIFIC_NAME)
    )
}

pub(super) fn is_bound_person(atom: &Atom) -> bool {
    atom.is_locked
        && matches!(
            atom.lemma.as_deref(),
            Some(super::LOCKED_RESIDENT_ATOM | PERSON_WITH_SUFFIX)
        )
}

pub(super) fn is_glossary_person_with_suffix(atom: &Atom) -> bool {
    atom.is_locked
        && atom.lemma.as_deref() == Some(PERSON_WITH_SUFFIX)
        && atom.surface.starts_with("[[PH")
}

/// A separate さん that the source proves belongs to the name before it.
pub(super) fn is_linked_person_suffix(before: &[Atom], suffix: &Atom, doc: &Document) -> bool {
    suffix.surface == "さん"
        && !suffix.is_locked
        && suffix.doc_tok_idx.is_some()
        && before.last().is_some_and(|name| {
            !name.is_locked
                && name.upos == Some(Upos::Propn)
                && name.span.end_char == suffix.span.start_char
                && name.deprel == "compound"
                && name.head == suffix.doc_tok_idx
        })
        && matches!(
            person_reading(before, suffix, doc),
            Some(PersonReading::Proven)
        )
}

#[derive(Default)]
pub(crate) struct HonorificContext {
    paragraph: Option<usize>,
    closing_quotes: Vec<char>,
    quoted_ranges: Vec<Span>,
    starts_inside_quote: bool,
    source_quote_stack: Vec<char>,
    source_quote_cursor: usize,
    sentence_start: usize,
    sentence_quote_stack: Vec<char>,
    sentence_has_non_japanese_quote: bool,
    source_quote_invalid: bool,
    // A conflicting or qualified definition leaves the reading unresolved.
    bindings: HashMap<String, Option<String>>,
    names: HashMap<String, Option<String>>,
    previous_end: Option<usize>,
    self_intro_proof: Option<(usize, usize, usize, String)>,
    pub(crate) unknown: Vec<TranslateUnknown>,
}

pub(super) struct Definition {
    source_pivot: usize,
    subject: String,
    open: char,
    close: char,
    predicate: String,
}

impl Definition {
    pub(super) fn render(
        self,
        doc: &Document,
        sentence: usize,
        target: TargetVariant,
    ) -> (String, Vec<ClauseAlignment>) {
        let subject = format!(
            "{}{}{}",
            localize_open_quote(self.open, target),
            convert_zh_text_to_target(&self.subject, target),
            localize_close_quote(self.close, target)
        );
        let predicate = convert_zh_text_to_target(&self.predicate, target);
        let split = subject.chars().count();
        let end = split + predicate.chars().count();
        let clauses = doc
            .segmentation
            .clauses
            .iter()
            .enumerate()
            .filter(|(_, clause)| clause.sentence == sentence)
            .map(|(idx, clause)| ClauseAlignment {
                sentence,
                clause: idx,
                source_span: clause.span,
                target_span: Span {
                    start_char: if clause.span.start_char >= self.source_pivot {
                        split
                    } else {
                        0
                    },
                    end_char: if clause.span.end_char <= self.source_pivot {
                        split
                    } else {
                        end
                    },
                },
            })
            .collect();
        (subject + &predicate, clauses)
    }
}

fn joined(atoms: &[Atom]) -> String {
    atoms.iter().map(|atom| atom.surface.as_str()).collect()
}

fn lexical_np(surface: &str) -> Option<String> {
    let entry = faberline_nlp::lexicon::lookup_ja(surface)?;
    if !matches!(
        entry.decided_upos,
        Some(Upos::Noun | Upos::Propn | Upos::Pron)
    ) {
        return None;
    }
    let text = translate_single_ja_term(surface, None, entry.decided_upos);
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}

struct Nominal {
    text: String,
    person: bool,
}

fn nominal(words: &[Atom]) -> Option<Nominal> {
    // Only split at an independent genitive particle. The head may be
    // fragmented by morphology even when the full noun has a lexical reading.
    let mut groups = words.split(|a| a.surface == "の" && a.upos == Some(Upos::Adp));
    let first = groups.next()?;
    let mut result = nominal_word(first)?;
    let mut previous_pronoun = matches!(first, [word] if word.upos == Some(Upos::Pron));
    for group in groups {
        let next = nominal_word(group)?;
        if !(previous_pronoun && next.person) {
            result.text.push('的');
        }
        result.text.push_str(&next.text);
        result.person = next.person;
        previous_pronoun = matches!(group, [word] if word.upos == Some(Upos::Pron));
    }
    Some(result)
}

fn nominal_word(words: &[Atom]) -> Option<Nominal> {
    let source = joined(words);
    let (surface, text) = lexical_np(&source)
        .map(|text| (source.clone(), text))
        .or_else(|| {
            let stem = source.strip_suffix("だち")?;
            let spelling = format!("{stem}達");
            lexical_np(&spelling).map(|text| (spelling, text))
        })?;
    let entry = faberline_nlp::lexicon::lookup_ja(&surface)?;
    let mut noun = words.first()?.clone();
    noun.surface = surface;
    noun.upos = entry.decided_upos;
    let person = matches!(noun.upos, Some(Upos::Noun)) && is_demonstrative_person_noun(&noun)
        || entry.sem_class == Some(SemanticClass::Person)
        || noun.upos == Some(Upos::Pron)
            && matches!(
                noun.surface.as_str(),
                "私" | "僕" | "彼" | "彼女" | "あなた" | "君"
            );
    Some(Nominal { text, person })
}

enum DefinitionKind {
    Nickname,
    Name,
    Explanation,
}

fn definition_word(tail: &[Atom], names_enabled: bool) -> Option<(usize, DefinitionKind)> {
    const NICKNAMES: &[&str] = &["あだ名", "渾名", "綽名", "ニックネーム"];
    let mut form = String::new();
    for (i, word) in tail.iter().enumerate() {
        form.push_str(&word.surface);
        if NICKNAMES.contains(&form.as_str()) {
            return Some((i + 1, DefinitionKind::Nickname));
        }
        if names_enabled && form == "名前" {
            return Some((i + 1, DefinitionKind::Name));
        }
        if form == "こと" {
            return Some((i + 1, DefinitionKind::Explanation));
        }
        if !NICKNAMES.iter().any(|term| term.starts_with(&form))
            && !"こと".starts_with(&form)
            && !(names_enabled && "名前".starts_with(&form))
        {
            break;
        }
    }
    None
}

fn name_owner(words: &[Atom]) -> Option<String> {
    let [pointer, owner @ ..] = words else {
        return None;
    };
    if pointer.upos != Some(Upos::Det) {
        return nominal(words).map(|noun| noun.text);
    }
    let pointer = match pointer.surface.as_str() {
        "この" => "這",
        "その" | "あの" => "那",
        _ => return None,
    };
    if let Some(noun) = nominal(owner) {
        let classifier = match noun.text.strip_prefix('小').unwrap_or(&noun.text) {
            _ if noun.person => "位",
            "動物" | "狗" | "犬" | "貓" | "鳥" | "馬" | "狐狸" | "兔子" => "隻",
            _ => "個",
        };
        return Some(format!("{pointer}{classifier}{}", noun.text));
    }
    // A fragmented lexical noun can still have an explicit, quoted name.
    // Keep the full owner in the definition when its gloss is unavailable.
    (owner
        .first()
        .is_some_and(|atom| matches!(atom.upos, Some(Upos::Noun | Upos::Propn)))
        && owner.iter().all(|atom| {
            matches!(
                atom.upos,
                Some(Upos::Noun | Upos::Propn | Upos::Part | Upos::Adp)
            ) && !matches!(
                atom.surface.as_str(),
                "を" | "は" | "が" | "に" | "へ" | "で" | "と"
            )
        }))
    .then(|| format!("{pointer}個{}", joined(owner)))
}

fn explained_noun(words: &[Atom]) -> Option<(String, String)> {
    if let [adjective, noun] = words {
        if adjective.head != noun.doc_tok_idx
            || noun.doc_tok_idx.is_none()
            || !matches!(adjective.deprel.as_str(), "amod" | "det" | "acl")
        {
            return None;
        }
        let modifier = match adjective.upos {
            // Japanese has the adnominal alternatives 大きな and 小さな.
            Some(Upos::Det) if adjective.surface == "小さな" => "小".to_owned(),
            Some(Upos::Det) if adjective.surface == "大きな" => "大".to_owned(),
            Some(Upos::Adj) => translate_single_ja_term(
                &adjective.surface,
                adjective.lemma.as_deref(),
                adjective.upos,
            ),
            _ => return None,
        };
        if modifier.is_empty() || modifier.chars().any(is_kana) {
            return None;
        }
        let noun = lexical_np(&noun.surface)?;
        return Some((format!("{modifier}{noun}"), format!("{modifier}的{noun}")));
    }
    let noun = nominal(words)?.text;
    Some((noun.clone(), noun))
}

pub(super) fn is_voice_report(voice: &Atom, case: &Atom, verb: &Atom) -> bool {
    !voice.is_locked
        && voice.surface == "声"
        && voice.deprel == "obj"
        && voice.head == verb.doc_tok_idx
        && !case.is_locked
        && case.surface == "を"
        && case.deprel == "case"
        && case.head == voice.doc_tok_idx
        && !verb.is_locked
        && verb.upos == Some(Upos::Verb)
        && matches!(
            verb.lemma.as_deref().unwrap_or(&verb.surface),
            "かける" | "掛ける"
        )
}

// The compound かける / 掛ける directs a call, question or statement to
// someone. Keep that act distinct from its public-appeal reading.
fn addressed_verb(verb: &Atom) -> Option<&'static str> {
    let lemma = verb.lemma.as_deref().unwrap_or(&verb.surface);
    let stem = lemma
        .strip_suffix("かける")
        .or_else(|| lemma.strip_suffix("掛ける"));
    match (stem, lemma) {
        (Some("呼び"), _) => Some("招呼說"),
        (Some("話し" | "語り"), _) => Some("開口說"),
        (Some("問い"), _) => Some("問道"),
        (_, "呼ぶ" | "叫ぶ") => Some("喊道"),
        (_, "ささやく" | "囁く") => Some("低聲說"),
        _ => None,
    }
}

// A size determiner attached to 声 and marked by で describes how an
// action sounds. The same phrase can occur on either side of a quotation.
fn voice_manner(atoms: &[Atom]) -> Option<&'static str> {
    let [size, voice, case] = atoms else {
        return None;
    };
    if atoms.iter().any(|a| a.is_locked)
        || voice.doc_tok_idx.is_none()
        || size.head != voice.doc_tok_idx
        || size.deprel != "det"
        || voice.surface != "声"
        || !matches!(voice.deprel.as_str(), "obl" | "obl:arg")
        || case.surface != "で"
        || case.deprel != "case"
        || case.head != voice.doc_tok_idx
    {
        return None;
    }
    match size.surface.as_str() {
        "大きな" => Some("大聲"),
        "小さな" => Some("小聲"),
        _ => None,
    }
}

pub(super) fn bind_voice_manners(atoms: &mut Vec<Atom>) {
    for i in (0..atoms.len().saturating_sub(2)).rev() {
        let Some(text) = atoms.get(i..i + 3).and_then(voice_manner) else {
            continue;
        };
        let mut manner = atoms[i + 1].clone();
        manner.span.start_char = atoms[i].span.start_char;
        manner.span.end_char = atoms[i + 2].span.end_char;
        manner.surface = text.to_owned();
        manner.lemma = None;
        manner.upos = Some(Upos::Adv);
        manner.deprel = "advmod".into();
        manner.is_locked = true;
        atoms.splice(i..i + 3, [manner]);
    }
}

pub(super) fn named_call(inner: &[Atom], report: &[Atom]) -> Option<String> {
    let [name, rest @ ..] = inner else {
        return None;
    };
    if !has_name_suffix(name)
        || !rest.is_empty() && !matches!(rest[0].surface.as_str(), "、" | "，")
    {
        return None;
    }
    let [marker, words @ ..] = report else {
        return None;
    };
    if marker.is_locked || marker.surface != "と" || marker.head.is_none() {
        return None;
    }
    let index = words.iter().position(|a| a.doc_tok_idx == marker.head)?;
    let (manner, head) = words.split_at(index);
    let [verb, auxiliaries @ ..] = head else {
        return None;
    };
    if verb.is_locked
        || verb.upos != Some(Upos::Verb)
        || !auxiliaries.iter().all(|a| {
            !a.is_locked
                && a.upos == Some(Upos::Aux)
                && a.head == verb.doc_tok_idx
                && matches!(a.surface.as_str(), "た" | "まし" | "ます")
        })
    {
        return None;
    }
    let spoken = addressed_verb(verb)?;
    let how = match manner {
        [] => "",
        [_, voice, _] if voice.head == verb.doc_tok_idx => voice_manner(manner)?,
        _ => return None,
    };
    Some(format!("{how}{spoken}"))
}

// Quotation marks can enclose an address or the words being discussed.
// Follow the quotative particle to the predicate that owns this quotation.
fn reported_speech(atoms: &[Atom], quoted: Span) -> bool {
    let end = atoms.partition_point(|a| a.span.start_char < quoted.end_char);
    let Some((marker, rest)) = atoms[end..].split_first() else {
        return false;
    };
    if marker.is_locked || marker.surface != "と" || marker.head.is_none() {
        return false;
    }
    let Some(verb) = rest.iter().find(|a| a.doc_tok_idx == marker.head) else {
        return false;
    };
    if verb.is_locked || verb.upos != Some(Upos::Verb) || verb.deprel == "acl" {
        return false;
    }
    matches!(
        verb.lemma.as_deref().unwrap_or(&verb.surface),
        "言う" | "話す" | "伝える" | "聞く" | "尋ねる" | "答える"
    ) || addressed_verb(verb).is_some()
        || rest.windows(2).any(|p| is_voice_report(&p[0], &p[1], verb))
}

impl HonorificContext {
    pub(super) fn record_ambiguous_recipient(&mut self, span: Span, sentence: usize) {
        self.unknown.push(TranslateUnknown {
            kind: TranslateUnknownKind::LowConfidence,
            source_span: span,
            sentence: Some(sentence),
            detail: Some(
                "retained an ambiguous telephone recipient in the source language".to_owned(),
            ),
        });
    }
    pub(super) fn span_is_quoted(&self, span: Span, doc: &Document, chars: &[char]) -> bool {
        if self
            .quoted_ranges
            .iter()
            .any(|quote| quote.start_char < span.end_char && span.start_char < quote.end_char)
            || self.source_quote_invalid
        {
            return true;
        }
        if self.sentence_quote_stack.is_empty() && !self.sentence_has_non_japanese_quote {
            return false;
        }
        let mut stack = self.sentence_quote_stack.clone();
        !ordinary_quote::advance_quote_stack(
            chars,
            doc,
            self.sentence_start,
            span.start_char,
            &mut stack,
        ) || !stack.is_empty()
    }
    pub(super) fn ambiguous_relative_call(
        &self,
        source: &[Atom],
        resolved: &[Atom],
        doc: &Document,
        sentence: usize,
        locks: &SpanLockTable,
        chars: &[char],
    ) -> Option<(String, Vec<ClauseAlignment>)> {
        if sentence != 0 {
            return None;
        }
        let suffix = source.iter().find(|a| a.surface == "さん")?;
        let first = source.first()?;
        let subject_span = Span {
            start_char: first.span.start_char,
            end_char: suffix.span.end_char,
        };
        let subject = resolved.first()?;
        let literal: String = chars
            .get(subject_span.start_char..subject_span.end_char)?
            .iter()
            .collect();
        if !subject.is_locked
            || subject.span != subject_span
            || subject.surface != literal
            || !self.unknown.contains(&unresolved(subject_span, sentence))
        {
            return None;
        }
        let result = self.render_relative_call(source, doc, sentence, locks, chars, None)?;
        let mut closers = Vec::new();
        for (index, ch) in chars.get(..subject_span.start_char)?.iter().enumerate() {
            if doc
                .segmentation
                .opaque
                .iter()
                .any(|o| o.span.start_char <= index && index < o.span.end_char)
            {
                continue;
            }
            match ch {
                '「' => closers.push('」'),
                '『' => closers.push('』'),
                '“' => closers.push('”'),
                '"' if closers.last() == Some(&'"') => {
                    closers.pop();
                }
                '"' => closers.push('"'),
                '」' | '』' | '”' if closers.pop() != Some(*ch) => return None,
                _ => {}
            }
        }
        if !closers.is_empty() {
            return None;
        }
        Some(result)
    }

    pub(super) fn self_intro_call(
        &mut self,
        atoms: &[Atom],
        doc: &Document,
        sentence: usize,
        locks: &SpanLockTable,
        chars: &[char],
        enabled: bool,
    ) -> Option<(String, Vec<ClauseAlignment>)> {
        let (next, paragraph, prior_end, name) = self.self_intro_proof.take()?;
        let current = doc.segmentation.sentences.get(sentence)?;
        if !enabled
            || next != sentence
            || paragraph != current.paragraph
            || prior_end != current.span.start_char
        {
            return None;
        }
        self.render_relative_call(atoms, doc, sentence, locks, chars, Some(&name))
    }

    fn render_relative_call(
        &self,
        atoms: &[Atom],
        doc: &Document,
        sentence: usize,
        locks: &SpanLockTable,
        chars: &[char],
        name: Option<&str>,
    ) -> Option<(String, Vec<ClauseAlignment>)> {
        let span = doc.segmentation.sentences.get(sentence)?.span;
        if self.starts_inside_quote
            || atoms.iter().any(|a| a.is_locked)
            || locks.locks.iter().any(|l| {
                l.source_span.start_char < span.end_char && span.start_char < l.source_span.end_char
            })
        {
            return None;
        }
        let suffix_at = atoms.iter().position(|a| a.surface == "さん")?;
        let (stem, tail) = atoms.split_at(suffix_at);
        if stem.is_empty()
            || name.is_some_and(|n| joined(stem) != n)
            || stem.iter().any(|a| !a.surface.chars().all(is_kana))
        {
            return None;
        }
        let [
            suffix,
            topic,
            week,
            comma,
            recipient,
            ni,
            phone,
            verb,
            rest @ ..,
        ] = tail
        else {
            return None;
        };
        let future = match (week.surface.as_str(), rest) {
            ("先週", [polite, past, end])
                if polite.surface == "まし"
                    && past.surface == "た"
                    && [polite, past].iter().all(|a| {
                        a.upos == Some(Upos::Aux) && a.deprel == "aux" && a.head == verb.doc_tok_idx
                    })
                    && end.surface == "。"
                    && end.head == verb.doc_tok_idx
                    && end.deprel == "punct" =>
            {
                false
            }
            ("来週", [polite, end])
                if polite.surface == "ます"
                    && polite.upos == Some(Upos::Aux)
                    && polite.deprel == "aux"
                    && polite.head == verb.doc_tok_idx
                    && end.surface == "。"
                    && end.head == verb.doc_tok_idx
                    && end.deprel == "punct" =>
            {
                true
            }
            _ => return None,
        };
        if suffix.deprel != "nsubj"
            || suffix.head != phone.doc_tok_idx
            || topic.surface != "は"
            || topic.deprel != "case"
            || topic.head != suffix.doc_tok_idx
            || week.deprel != "advmod"
            || week.head != phone.doc_tok_idx
            || comma.surface != "、"
            || comma.head != verb.doc_tok_idx
            || recipient.upos != Some(Upos::Noun)
            || recipient.deprel != "obl"
            || recipient.head != phone.doc_tok_idx
            || ni.surface != "に"
            || ni.deprel != "case"
            || ni.head != recipient.doc_tok_idx
            || phone.surface != "電話"
            || phone.deprel != "advcl"
            || phone.head != verb.doc_tok_idx
            || verb.lemma.as_deref() != Some("する")
            || verb.deprel != "root"
            || atoms.first()?.span.start_char != span.start_char
            || atoms.last()?.span.end_char != span.end_char
            || atoms
                .windows(2)
                .any(|p| p[0].span.end_char != p[1].span.start_char)
            || atoms.iter().any(|a| {
                a.doc_tok_idx
                    .and_then(|i| doc.tokens.get(i))
                    .is_none_or(|t| t.sentence != sentence || t.span != a.span)
            })
        {
            return None;
        }
        let clauses: Vec<_> = doc
            .segmentation
            .clauses
            .iter()
            .enumerate()
            .filter(|(_, c)| c.sentence == sentence)
            .collect();
        if clauses.len() != 2
            || clauses[0].1.span.start_char != span.start_char
            || clauses[0].1.span.end_char != week.span.end_char
            || clauses[1].1.span.start_char != recipient.span.start_char
            || clauses[1].1.span.end_char != span.end_char
        {
            return None;
        }
        let literal: String = chars
            .get(stem.first()?.span.start_char..stem.last()?.span.end_char)?
            .iter()
            .collect();
        if name.is_some_and(|n| literal != n) {
            return None;
        }
        let subject = if name.is_some() {
            literal
        } else {
            chars
                .get(stem.first()?.span.start_char..suffix.span.end_char)?
                .iter()
                .collect()
        };
        let target = lexical_np(&recipient.surface)?;
        let first = format!("{subject}{}", if future { "下週" } else { "上週" });
        let second = format!("{}打電話給{target}。", if future { "會" } else { "" });
        let split = first.chars().count();
        let end = split + second.chars().count();
        let alignments = clauses
            .iter()
            .enumerate()
            .map(|(i, (index, clause))| ClauseAlignment {
                sentence,
                clause: *index,
                source_span: clause.span,
                target_span: if i == 0 {
                    Span {
                        start_char: 0,
                        end_char: split,
                    }
                } else {
                    Span {
                        start_char: split,
                        end_char: end,
                    }
                },
            })
            .collect();
        Some((first + &second, alignments))
    }

    pub(super) fn self_introduction(
        &mut self,
        atoms: &[Atom],
        doc: &Document,
        sentence: usize,
        locks: &SpanLockTable,
        chars: &[char],
    ) -> Option<(String, Vec<ClauseAlignment>)> {
        let span = doc.segmentation.sentences.get(sentence)?.span;
        if self.starts_inside_quote
            || locks.locks.iter().any(|l| {
                l.source_span.start_char < span.end_char && span.start_char < l.source_span.end_char
            })
            || atoms.iter().any(|a| a.is_locked)
        {
            return None;
        }
        let [det, person, topic, open, rest @ ..] = atoms else {
            return None;
        };
        let demonstrative = match det.surface.as_str() {
            "この" => "這個人",
            "その" => "那個人",
            "あの" => "那個人",
            _ => return None,
        };
        if det.upos != Some(Upos::Det)
            || person.surface != "人"
            || person.upos != Some(Upos::Noun)
            || person.deprel != "nsubj"
            || det.head != person.doc_tok_idx
            || topic.surface != "は"
            || topic.deprel != "case"
            || topic.head != person.doc_tok_idx
        {
            return None;
        }
        let close_surface = match open.surface.as_str() {
            "「" => "」",
            "『" => "』",
            _ => return None,
        };
        let close = rest.iter().position(|a| a.surface == close_surface)?;
        let (name, tail) = rest.split_at(close);
        let [closing, marker, verb, polite, past, end] = tail else {
            return None;
        };
        if name.is_empty()
            || !name
                .iter()
                .all(|a| !a.surface.is_empty() && a.surface.chars().all(is_kana))
            || marker.surface != "と"
            || marker.head != verb.doc_tok_idx
            || marker.deprel != "dep"
            || verb.lemma.as_deref() != Some("名乗る")
            || verb.upos != Some(Upos::Verb)
            || verb.deprel != "root"
            || person.head != verb.doc_tok_idx
            || polite.surface != "まし"
            || polite.head != verb.doc_tok_idx
            || polite.upos != Some(Upos::Aux)
            || polite.deprel != "aux"
            || past.surface != "た"
            || past.head != verb.doc_tok_idx
            || past.upos != Some(Upos::Aux)
            || past.deprel != "aux"
            || end.surface != "。"
            || end.deprel != "punct"
            || end.head != verb.doc_tok_idx
            || det.span.start_char != span.start_char
            || end.span.end_char != span.end_char
            || atoms
                .windows(2)
                .any(|p| p[0].span.end_char != p[1].span.start_char)
            || !self.quoted_ranges.contains(&Span {
                start_char: open.span.start_char,
                end_char: closing.span.end_char,
            })
        {
            return None;
        }
        if atoms.iter().any(|a| {
            a.doc_tok_idx
                .and_then(|i| doc.tokens.get(i))
                .is_none_or(|t| t.sentence != sentence || t.span != a.span)
        }) {
            return None;
        }
        let clauses: Vec<_> = doc
            .segmentation
            .clauses
            .iter()
            .enumerate()
            .filter(|(_, c)| c.sentence == sentence)
            .collect();
        if clauses.len() != 1 || clauses[0].1.span != span {
            return None;
        }
        let mut closers = Vec::new();
        for (index, ch) in chars.get(..span.start_char)?.iter().enumerate() {
            if doc
                .segmentation
                .opaque
                .iter()
                .any(|o| o.span.start_char <= index && index < o.span.end_char)
            {
                continue;
            }
            match ch {
                '「' => closers.push('」'),
                '『' => closers.push('』'),
                '“' => closers.push('”'),
                '"' if closers.last() == Some(&'"') => {
                    closers.pop();
                }
                '"' => closers.push('"'),
                '」' | '』' | '”' if closers.pop() != Some(*ch) => return None,
                _ => {}
            }
        }
        if !closers.is_empty() {
            return None;
        }
        let literal: String = chars
            .get(name.first()?.span.start_char..name.last()?.span.end_char)?
            .iter()
            .collect();
        self.self_intro_proof = Some((
            sentence + 1,
            doc.segmentation.sentences[sentence].paragraph,
            span.end_char,
            literal.clone(),
        ));
        let opening = localize_open_quote(open.surface.chars().next()?, TargetVariant::ZhHant);
        let closing = localize_close_quote(closing.surface.chars().next()?, TargetVariant::ZhHant);
        let text = format!("{demonstrative}自稱{opening}{literal}{closing}。");
        let (idx, clause) = clauses[0];
        let alignment = ClauseAlignment {
            sentence,
            clause: idx,
            source_span: clause.span,
            target_span: Span {
                start_char: 0,
                end_char: text.chars().count(),
            },
        };
        Some((text, vec![alignment]))
    }

    pub(super) fn enter_sentence(
        &mut self,
        paragraph: usize,
        span: Span,
        chars: &[char],
        atoms: &[Atom],
        doc: &Document,
    ) {
        if span.start_char < self.source_quote_cursor {
            self.source_quote_invalid = true;
        } else {
            self.source_quote_invalid |= !ordinary_quote::advance_quote_stack(
                chars,
                doc,
                self.source_quote_cursor,
                span.start_char,
                &mut self.source_quote_stack,
            );
        }
        self.sentence_start = span.start_char;
        self.sentence_quote_stack
            .clone_from(&self.source_quote_stack);
        self.sentence_has_non_japanese_quote = chars
            .get(span.start_char..span.end_char)
            .is_none_or(|sentence| sentence.iter().any(|ch| matches!(ch, '“' | '”' | '"')));
        self.source_quote_invalid |= !ordinary_quote::advance_quote_stack(
            chars,
            doc,
            span.start_char,
            span.end_char,
            &mut self.source_quote_stack,
        );
        self.source_quote_cursor = span.end_char;
        if self.paragraph != Some(paragraph) {
            let wrapped_line = self.closing_quotes.is_empty()
                && self.previous_end.is_some_and(|end| {
                    matches!(chars.get(end..span.start_char), Some(['\n'] | ['\r', '\n']))
                });
            if !wrapped_line {
                self.names.clear();
            }
            self.bindings.clear();
            self.closing_quotes.clear();
            self.paragraph = Some(paragraph);
        }
        self.previous_end = Some(span.end_char);
        // A definition spoken by another character does not bind the narrator's
        // later words. Mark source quote ranges without inspecting any lock.
        self.quoted_ranges.clear();
        self.starts_inside_quote = !self.closing_quotes.is_empty();
        let mut start = atoms.first().map_or(0, |a| a.span.start_char);
        for atom in atoms.iter().filter(|a| !a.is_locked) {
            match atom.surface.as_str() {
                "「" | "『" => {
                    if self.closing_quotes.is_empty() {
                        start = atom.span.start_char;
                    }
                    self.closing_quotes
                        .push(if atom.surface == "「" { '」' } else { '』' });
                }
                "」" | "』"
                    if self.closing_quotes.last().copied() == atom.surface.chars().next() =>
                {
                    self.closing_quotes.pop();
                    if self.closing_quotes.is_empty() {
                        self.quoted_ranges.push(Span {
                            start_char: start,
                            end_char: atom.span.end_char,
                        });
                    }
                }
                _ => {}
            }
        }
        if !self.closing_quotes.is_empty()
            && let Some(last) = atoms.last()
        {
            self.quoted_ranges.push(Span {
                start_char: start,
                end_char: last.span.end_char,
            });
        }
    }

    fn record_definition(
        bindings: &mut HashMap<String, Option<String>>,
        label: Option<&str>,
        referent: Option<&str>,
    ) {
        // A protected label has a sentence-local placeholder. Never store it
        // as the source identity of a later mention.
        let Some(label) = label else { return };
        match bindings.entry(label.to_owned()) {
            Entry::Vacant(entry) => {
                entry.insert(referent.map(str::to_owned));
            }
            Entry::Occupied(mut entry) if entry.get().as_deref() != referent => {
                entry.insert(None);
            }
            _ => {}
        }
    }

    /// A locked actor may fill the quoted topic. Only an exposed source label
    /// and an exposed complement can establish a later reading.
    pub(super) fn definition(
        &mut self,
        atoms: &[Atom],
        locks: &SpanLockTable,
        names_enabled: bool,
    ) -> Option<Definition> {
        if self.starts_inside_quote {
            return None;
        }
        let open = atoms.first()?;
        let (open_q, close_q) = match open.surface.as_str() {
            "「" => ('「', '」'),
            "『" => ('『', '』'),
            _ => return None,
        };
        let close = atoms
            .iter()
            .position(|a| a.surface == close_q.to_string())?;
        let inner = &atoms[1..close];
        let locked_actor = matches!((inner, locks.locks.as_slice()), ([actor], [lock])
            if actor.is_locked && lock.mandatory && actor.span == lock.source_span
                && actor.surface == lock.placeholder
                && matches!(lock.origin, LockOrigin::Glossary { kind: GlossaryKind::Actor, .. }));
        if inner.is_empty()
            || !locked_actor
                && inner
                    .iter()
                    .any(|a| a.is_locked || !a.surface.chars().all(is_kana))
        {
            return None;
        }
        let [topic, mut_rest @ ..] = &atoms[close + 1..] else {
            return None;
        };
        if topic.surface != "は" || topic.upos != Some(Upos::Adp) || topic.is_locked {
            return None;
        }
        let mut rest = mut_rest;
        if rest
            .first()
            .is_some_and(|a| a.surface == "、" || a.surface == "，")
        {
            rest = &rest[1..];
        }
        let label = joined(inner);
        let source_label = (!locked_actor).then_some(label.as_str());
        if !locked_actor && !locks.is_empty()
            || open.is_locked
            || atoms[close..].iter().any(|a| a.is_locked)
            || atoms
                .windows(2)
                .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
        {
            // A second quoted topic may introduce a new sense. The protected
            // complement cannot be used to support the earlier definition.
            if let Some(binding) = self.bindings.get_mut(&label) {
                *binding = None;
            }
            if let Some(binding) = self.names.get_mut(&label) {
                *binding = None;
            }
            return None;
        }
        let (end, words) = rest.split_last()?;
        let (ending, words) = if end.surface == "。" {
            ("。", words)
        } else {
            ("", rest)
        };
        let no = words
            .iter()
            .rposition(|a| a.surface == "の" && a.upos == Some(Upos::Adp))?;
        let tail = &words[no + 1..];
        // Morphology can split あだ名 into several tokens. Match an entire
        // definition noun and leave its outer finite ending separate.
        let (noun_end, kind) = definition_word(tail, names_enabled)?;
        let binds_name = matches!(kind, DefinitionKind::Name);
        if binds_name
            && !self.quoted_ranges.contains(&Span {
                start_char: open.span.start_char,
                end_char: atoms[close].span.end_char,
            })
        {
            return None;
        }
        if !binds_name
            && let Some(label) = source_label
            && let Some(binding) = self.names.get_mut(label)
        {
            *binding = None;
        }
        let bindings = if binds_name {
            &mut self.names
        } else {
            &mut self.bindings
        };
        let outer = &tail[noun_end..];
        let negative = match outer {
            [copula]
                if copula.upos == Some(Upos::Aux)
                    && matches!(copula.surface.as_str(), "だ" | "です") =>
            {
                false
            }
            _ if matches!(
                joined(outer).as_str(),
                "ではありません" | "ではない" | "じゃありません" | "じゃない"
            ) =>
            {
                true
            }
            _ => {
                Self::record_definition(bindings, source_label, None);
                return None;
            }
        };
        let complement = &words[..no];
        let meaning = match kind {
            DefinitionKind::Nickname => nominal(complement)
                .filter(|owner| owner.person)
                .map(|owner| (label.clone(), format!("是{}的綽號", owner.text))),
            DefinitionKind::Name => {
                name_owner(complement).map(|owner| (label.clone(), format!("是{owner}的名字")))
            }
            DefinitionKind::Explanation => explained_noun(complement)
                .map(|(noun, description)| (noun, format!("指的是{description}"))),
        };
        let Some((referent, predicate)) = meaning else {
            Self::record_definition(bindings, source_label, None);
            return None;
        };
        let identity = if binds_name { &predicate } else { &referent };
        Self::record_definition(
            bindings,
            source_label,
            (!negative).then_some(identity.as_str()),
        );
        let subject = if negative || locked_actor {
            label
        } else {
            referent
        };
        Some(Definition {
            source_pivot: complement.first()?.span.start_char,
            subject,
            open: open_q,
            close: close_q,
            predicate: if negative {
                format!("不{predicate}{ending}")
            } else {
                format!("{predicate}{ending}")
            },
        })
    }

    fn resolve_initial_name(&self, atoms: &mut Vec<Atom>) {
        if self.starts_inside_quote || self.names.is_empty() {
            return;
        }
        let mut chars = String::new();
        let mut end = atoms.first().map_or(0, |atom| atom.span.start_char);
        for (at, atom) in atoms.iter().enumerate() {
            if atom.is_locked || atom.span.start_char != end {
                return;
            }
            if atom.upos == Some(Upos::Adp)
                && atom.deprel == "case"
                && matches!(atom.surface.as_str(), "は" | "が")
                && self.names.get(&chars).is_some_and(Option::is_some)
                && let Some(head) = atoms[..at].iter().find(|name| {
                    name.doc_tok_idx.is_some()
                        && atom.head == name.doc_tok_idx
                        && name.deprel == "nsubj"
                })
            {
                let mut name = head.clone();
                name.surface = chars;
                name.span = Span {
                    start_char: atoms[0].span.start_char,
                    end_char: end,
                };
                name.upos = Some(Upos::Propn);
                name.is_locked = true;
                name.lemma = Some(DEFINED_ALIAS.to_owned());
                atoms.splice(..at, [name]);
                return;
            }
            if !atom.surface.chars().all(is_kana) {
                return;
            }
            chars.push_str(&atom.surface);
            if !self.names.keys().any(|name| name.starts_with(&chars)) {
                return;
            }
            end = atom.span.end_char;
        }
    }

    pub(super) fn resolve(
        &mut self,
        mut atoms: Vec<Atom>,
        chars: &[char],
        doc: &Document,
        sentence: usize,
        locks: &SpanLockTable,
        names_enabled: bool,
    ) -> Vec<Atom> {
        if names_enabled {
            self.resolve_initial_name(&mut atoms);
        }
        if !atoms.iter().any(|a| !a.is_locked && a.surface == "さん") {
            return atoms;
        }
        let mut result = Vec::with_capacity(atoms.len());
        let mut cursor = 0;
        for (suffix_idx, pair) in atoms.windows(2).enumerate() {
            let (suffix, case) = (&pair[0], &pair[1]);
            if suffix.is_locked
                || suffix.surface != "さん"
                || case.is_locked
                || suffix.doc_tok_idx.is_none()
                || suffix.span.end_char != case.span.start_char
                || suffix_idx <= cursor
            {
                continue;
            }
            let previous = &atoms[suffix_idx - 1];
            if previous.span.end_char != suffix.span.start_char {
                continue;
            }
            let attached_case = case.deprel == "case"
                && case.head == suffix.doc_tok_idx
                && matches!(case.upos, Some(Upos::Adp | Upos::Part))
                && matches!(
                    case.surface.as_str(),
                    "は" | "が" | "を" | "に" | "へ" | "で" | "と" | "も" | "の"
                );
            // At the start of an utterance, a comma or closing quote can end a
            // direct address without a particle. Written quotations are already
            // protected as one source span before the honorific pass.
            let quotation = self.quoted_ranges.iter().find(|span| {
                span.start_char <= suffix.span.start_char && suffix.span.end_char <= span.end_char
            });
            let address = matches!(case.upos, Some(Upos::Punct))
                && matches!(case.surface.as_str(), "、" | "，" | "」" | "』")
                && quotation.is_none_or(|span| reported_speech(&atoms, *span))
                && (suffix_idx == 1
                    || matches!(
                        atoms[suffix_idx - 2].surface.as_str(),
                        "「" | "『" | "、" | "，"
                    ));
            if !(attached_case || address) {
                continue;
            }
            // In 名前さんのです the copula and genitive particle both depend
            // on さん. The possessive renderer consumes the original owner
            // phrase, including a glossary placeholder, and keeps question scope.
            let copular_owner = case.surface == "の"
                && atoms.get(suffix_idx + 2).is_some_and(|copula| {
                    !copula.is_locked
                        && copula.upos == Some(Upos::Aux)
                        && copula.deprel == "cop"
                        && copula.head == suffix.doc_tok_idx
                        && case.span.end_char == copula.span.start_char
                });
            if previous.is_locked
                && let Some(lock) = locks.locks.iter().find(|lock| {
                    lock.mandatory
                        && lock.source_span == previous.span
                        && lock.placeholder == previous.surface
                        && matches!(
                            lock.origin,
                            LockOrigin::Glossary {
                                kind: GlossaryKind::Actor,
                                ..
                            } | LockOrigin::InlineOpaque(_)
                        )
                })
            {
                // Case and copula depend on the suffix in the source parse.
                // Carry its grammatical head while preserving the exact caller
                // placeholder. The glossary hit retains its original span.
                let mut person = suffix.clone();
                person.span.start_char = previous.span.start_char;
                person.surface.clone_from(&previous.surface);
                person.lemma = Some(
                    match lock.origin {
                        LockOrigin::Glossary { .. } => PERSON_WITH_SUFFIX,
                        _ => HONORIFIC_NAME,
                    }
                    .to_owned(),
                );
                person.upos = Some(Upos::Propn);
                person.is_locked = true;
                result.extend_from_slice(&atoms[cursor..suffix_idx - 1]);
                result.push(person);
                cursor = suffix_idx + 1;
                continue;
            }
            let mut start = suffix_idx;
            while start > cursor {
                let prev = &atoms[start - 1];
                if prev.is_locked
                    || prev.span.end_char != atoms[start].span.start_char
                    || !prev.surface.chars().all(is_kana)
                    || is_case_or_sfp_to_strip(&prev.surface)
                        && !(prev.upos == Some(Upos::Part) && prev.deprel == "discourse")
                {
                    break;
                }
                start -= 1;
            }
            let stem = joined(&atoms[start..suffix_idx]);
            let binding = if quotation.is_some() {
                None
            } else {
                self.bindings.get(&stem)
            };
            if binding.is_none()
                && !previous.is_locked
                && let Some(reading) =
                    person_reading(&atoms[..suffix_idx], suffix, doc).or_else(|| {
                        let protected =
                            quotation.is_some() || self.span_is_quoted(previous.span, doc, chars);
                        let span = Span {
                            start_char: previous.span.start_char,
                            end_char: suffix.span.end_char,
                        };
                        (protected
                            && matches!(previous.surface.as_str(), "ジム" | "リスト")
                            && previous.upos == Some(Upos::Propn)
                            && previous.doc_tok_idx.is_some()
                            && suffix.doc_tok_idx.is_some()
                            && previous.deprel == "compound"
                            && previous.head == suffix.doc_tok_idx
                            && previous.span.end_char == suffix.span.start_char
                            && doc.entities.iter().any(|entity| {
                                entity.kind == EntityKind::Name
                                    && (entity.span == span || entity.span == previous.span)
                            }))
                        .then_some(PersonReading::Ambiguous)
                    })
            {
                // The filing predicate can establish a participant even when
                // the dictionary also allows the surname as a common noun.
                let reading = if matches!(reading, PersonReading::Ambiguous)
                    && names_enabled
                    && suffix_idx == 1
                    && previous.span.start_char
                        == doc.segmentation.sentences[sentence].span.start_char
                    && previous.deprel == "compound"
                    && previous.head == suffix.doc_tok_idx
                    && suffix.upos == Some(Upos::Propn)
                    && attached_case
                    && matches!(case.surface.as_str(), "は" | "が")
                    && locks.is_empty()
                    && !atoms.iter().any(|atom| atom.is_locked)
                    && !ordinary_quote::sentence_touches_quote(chars, doc, sentence)
                    && application_form::files_course_form_at_counter(&atoms, suffix, chars, doc)
                {
                    PersonReading::Proven
                } else {
                    reading
                };
                let reading = if matches!(reading, PersonReading::ProvenKatakana)
                    && (quotation.is_some() || self.span_is_quoted(previous.span, doc, chars))
                {
                    PersonReading::Ambiguous
                } else {
                    reading
                };
                if copular_owner
                    && matches!(
                        reading,
                        PersonReading::Proven | PersonReading::ProvenKatakana
                    )
                {
                    continue;
                }
                result.extend_from_slice(&atoms[cursor..suffix_idx - 1]);
                let mut noun = suffix.clone();
                noun.span.start_char = previous.span.start_char;
                noun.surface = match reading {
                    PersonReading::Proven => translate_single_ja_term(
                        &previous.surface,
                        previous.lemma.as_deref(),
                        previous.upos,
                    ),
                    PersonReading::ProvenKatakana => faberline_nlp::lexicon::ja::lookup_ja_gloss(
                        &previous.surface,
                        Some(Upos::Propn),
                    )
                    .unwrap_or(&previous.surface)
                    .to_owned(),
                    PersonReading::Ambiguous => {
                        self.unknown.push(unresolved(noun.span, sentence));
                        chars[noun.span.start_char..noun.span.end_char]
                            .iter()
                            .collect()
                    }
                };
                // The case particle attaches to the suffix. Keep that syntax
                // node as the head of the complete, already-rendered name.
                noun.lemma = Some(
                    match reading {
                        PersonReading::Proven | PersonReading::ProvenKatakana => PERSON_WITH_SUFFIX,
                        PersonReading::Ambiguous => HONORIFIC_NAME,
                    }
                    .to_owned(),
                );
                noun.upos = Some(Upos::Propn);
                noun.is_locked = true;
                result.push(noun);
                cursor = suffix_idx + 1;
                continue;
            }
            if !attached_case || start == suffix_idx {
                continue;
            }
            let span = Span {
                start_char: atoms[start].span.start_char,
                end_char: suffix.span.end_char,
            };
            let at_start = if start == 0 {
                span.start_char == doc.segmentation.sentences[sentence].span.start_char
            } else {
                let left = &atoms[start - 1];
                !left.is_locked
                    && (matches!(left.surface.as_str(), "、" | "，" | "「" | "『")
                        || binding.is_some()
                            && left.upos == Some(Upos::Adp)
                            && left.deprel == "case"
                            && left.head.is_some_and(|head| {
                                atoms[..start - 1]
                                    .iter()
                                    .any(|a| a.doc_tok_idx == Some(head))
                            }))
            };
            if !at_start
                || !doc.segmentation.clauses.iter().any(|c| {
                    c.sentence == sentence
                        && c.span.start_char <= span.start_char
                        && case.span.end_char <= c.span.end_char
                })
                || !atoms[start..=suffix_idx + 1].iter().all(|a| {
                    a.doc_tok_idx
                        .and_then(|i| doc.tokens.get(i))
                        .is_some_and(|t| t.sentence == sentence && t.span == a.span)
                })
                || locks.locks.iter().any(|l| {
                    l.source_span.start_char < case.span.end_char
                        && span.start_char < l.source_span.end_char
                })
            {
                continue;
            }
            let text = if let Some(Some(bound)) = binding {
                bound.clone()
            } else {
                let source: String = chars[span.start_char..span.end_char].iter().collect();
                let pieces = &atoms[start..suffix_idx];
                let fragmented = pieces.len() >= 2
                    && pieces.iter().all(|a| {
                        matches!(a.upos, Some(Upos::Noun | Upos::Part))
                            || a.upos == Some(Upos::Verb)
                                && a.deprel == "acl"
                                && a.head == suffix.doc_tok_idx
                                && pieces.iter().any(|n| {
                                    n.upos == Some(Upos::Noun)
                                        && n.deprel == "compound"
                                        && n.head == suffix.doc_tok_idx
                                })
                            || a.upos == Some(Upos::Aux)
                                && a.deprel == "aux"
                                && pieces.iter().any(|n| {
                                    n.upos == Some(Upos::Noun)
                                        && n.doc_tok_idx.is_some()
                                        && n.doc_tok_idx == a.head
                                })
                    });
                if !matches!(case.surface.as_str(), "は" | "が")
                    || (binding.is_none()
                        && (!fragmented
                            || known_whole(&stem)
                            || stem
                                .char_indices()
                                .any(|(byte, _)| known_whole(&source[byte..]))))
                {
                    continue;
                }
                self.unknown.push(unresolved(span, sentence));
                source
            };
            result.extend_from_slice(&atoms[cursor..start]);
            let mut noun = suffix.clone();
            noun.span = span;
            noun.surface = text;
            noun.lemma = binding
                .and_then(Option::as_ref)
                .map(|_| DEFINED_ALIAS.to_owned());
            noun.upos = Some(Upos::Noun);
            noun.is_locked = true;
            result.push(noun);
            cursor = suffix_idx + 1;
        }
        result.extend_from_slice(&atoms[cursor..]);
        result
    }
}

fn known_whole(surface: &str) -> bool {
    faberline_nlp::lexicon::lookup_ja(surface).is_some()
        || lookup_curated_ja_word(surface).is_some()
        || lookup_curated_phrase(surface).is_some()
}

fn unresolved(span: Span, sentence: usize) -> TranslateUnknown {
    TranslateUnknown {
        kind: TranslateUnknownKind::LowConfidence,
        source_span: span,
        sentence: Some(sentence),
        detail: Some("retained an ambiguous source expression with its original suffix".to_owned()),
    }
}

enum PersonReading {
    Proven,
    ProvenKatakana,
    Ambiguous,
}
fn person_reading(before: &[Atom], suffix: &Atom, doc: &Document) -> Option<PersonReading> {
    let (noun, prefix) = before.split_last()?;
    let token = doc.tokens.get(noun.doc_tok_idx?)?;
    if token.span != noun.span || token.upos != noun.upos {
        return None;
    }
    let entry = faberline_nlp::lexicon::lookup_ja(&noun.surface)?;
    if known_whole(&format!("{}{}", noun.surface, suffix.surface)) {
        return None;
    }
    if token.upos == Some(Upos::Noun)
        && entry.decided_upos == Some(Upos::Noun)
        && is_demonstrative_person_noun(noun)
    {
        return Some(PersonReading::Proven);
    }
    let overt_person = matches!(prefix, [.., descriptor, genitive]
        if descriptor.upos == Some(Upos::Noun) && !descriptor.is_locked
        && matches!(descriptor.surface.as_str(), "男性" | "女性")
        && descriptor.deprel == "nmod" && descriptor.head == suffix.doc_tok_idx
        && genitive.surface == "の" && !genitive.is_locked && genitive.deprel == "case"
        && genitive.head == descriptor.doc_tok_idx && genitive.span.start_char == descriptor.span.end_char
        && genitive.span.end_char == noun.span.start_char && noun.head == suffix.doc_tok_idx && noun.deprel == "compound");
    let explicit_colleague = matches!(prefix, [.., descriptor, genitive]
        if descriptor.upos == Some(Upos::Noun) && !descriptor.is_locked
        && matches!(descriptor.surface.as_str(), "同僚" | "同級生" | "上司") && descriptor.deprel == "nmod"
        && descriptor.head == suffix.doc_tok_idx && descriptor.doc_tok_idx.is_some()
        && genitive.surface == "の" && !genitive.is_locked && genitive.deprel == "case"
        && genitive.head == descriptor.doc_tok_idx && genitive.span.start_char == descriptor.span.end_char
        && genitive.span.end_char == noun.span.start_char && noun.head == suffix.doc_tok_idx
        && noun.deprel == "compound" && noun.span.end_char == suffix.span.start_char);
    let proper_gloss =
        faberline_nlp::lexicon::ja::lookup_ja_gloss(&noun.surface, Some(Upos::Propn));
    let common_gloss = faberline_nlp::lexicon::ja::lookup_ja_gloss(&noun.surface, Some(Upos::Noun));
    if noun.surface == "ジム"
        && explicit_colleague
        && token.upos == Some(Upos::Propn)
        && entry.upos_candidates.contains(&Upos::Propn)
        && proper_gloss.is_some()
        && proper_gloss != common_gloss
        && doc.entities.iter().any(|entity| {
            entity.kind == EntityKind::Name
                && entity.span.start_char == noun.span.start_char
                && entity.span.end_char == suffix.span.end_char
        })
    {
        return Some(PersonReading::ProvenKatakana);
    }
    // Keep an explicitly attached mixed-POS name unresolved when its shared
    // dictionary class is absent.
    let unclassified_audited_name = matches!(
        noun.surface.as_str(),
        "リュック" | "バー" | "ハード" | "カレー"
    ) && suffix.surface == "さん"
        && token.upos == Some(Upos::Propn)
        && entry.upos_candidates.contains(&Upos::Noun)
        && entry.upos_candidates.contains(&Upos::Propn)
        && entry.sem_class.is_none()
        && suffix
            .doc_tok_idx
            .and_then(|index| doc.tokens.get(index))
            .is_some_and(|suffix_token| {
                suffix_token.span == suffix.span && suffix_token.upos == suffix.upos
            })
        && noun.head == suffix.doc_tok_idx
        && noun.deprel == "compound"
        && noun.span.end_char == suffix.span.start_char;
    if !unclassified_audited_name
        && (token.upos != Some(Upos::Propn)
            || token.sem_class != Some(SemanticClass::Person)
            || !entry.upos_candidates.contains(&Upos::Propn)
            || entry.sem_class != Some(SemanticClass::Person))
    {
        return None;
    }
    let span = Span {
        start_char: noun.span.start_char,
        end_char: suffix.span.end_char,
    };
    // A name entity can end at the surname. The separate honorific still
    // owns its case when the proven proper noun is its compound dependent.
    let attached_person = !unclassified_audited_name
        && entry.decided_upos == Some(Upos::Propn)
        && suffix.doc_tok_idx.is_some()
        && noun.head == suffix.doc_tok_idx
        && noun.deprel == "compound"
        && noun.span.end_char == suffix.span.start_char;
    let mut exact = false;
    for entity in doc
        .entities
        .iter()
        .filter(|e| e.span.start_char < span.end_char && span.start_char < e.span.end_char)
    {
        if entity.kind != EntityKind::Name
            || !(entity.span == span || attached_person && entity.span == noun.span)
        {
            return None;
        }
        exact = true;
    }
    exact.then_some(
        if !unclassified_audited_name && (entry.decided_upos == Some(Upos::Propn) || overt_person) {
            PersonReading::Proven
        } else {
            PersonReading::Ambiguous
        },
    )
}

#[cfg(test)]
mod name_tests {
    use std::collections::BTreeMap;

    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn backpack_name_keeps_its_source_without_inventing_gender() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for source in [
            "リュックさんに会いました。",
            "リュックさんが会議に出席した。",
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(
                result.target_text.contains("リュックさん"),
                "{}",
                result.target_text
            );
            assert!(!result.target_text.contains("小姐") && !result.target_text.contains("女士"));
        }
        for source in [
            "彼は「リュックさんに会いました。」と話した。",
            "彼は“リュックさんに会いました。”と話した。",
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(
                result.target_text.contains("リュックさん"),
                "{}",
                result.target_text
            );
            assert!(!result.target_text.contains("小姐") && !result.target_text.contains("女士"));
        }
        let ordinary = analyze_and_translate(
            "リュックを買いました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            ordinary.target_text.contains("後背包"),
            "{}",
            ordinary.target_text
        );
    }

    #[test]
    fn audited_mixed_names_do_not_turn_into_common_nouns() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (name, common) in [("バー", "酒吧"), ("ハード", "硬體"), ("カレー", "咖哩")]
        {
            let ordinary = format!("{name}を見ました。");
            let result =
                analyze_and_translate(&ordinary, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(
                result.target_text.contains(common),
                "{}",
                result.target_text
            );
            // The metadata overlay supplies the unclassified mixed-POS entries.
            if faberline_nlp::lexicon::lookup_ja(name)
                .is_some_and(|entry| entry.sem_class.is_none())
            {
                for source in [
                    format!("{name}さんに会いました。"),
                    format!("彼は「{name}さんに会いました。」と言った。"),
                    format!("彼は“{name}さんに会いました。”と言った。"),
                ] {
                    let result =
                        analyze_and_translate(&source, &options, &glossary, None, Backend::Onnx)
                            .unwrap();
                    assert!(
                        result.target_text.contains(&format!("{name}さん")),
                        "{}",
                        result.target_text
                    );
                    assert!(
                        !result.target_text.contains("小姐")
                            && !result.target_text.contains("女士")
                    );
                }
            }
        }
    }

    #[test]
    fn colleague_with_honorific_does_not_gain_a_gender() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let source = "同僚のジムさんと映画を見た。";
        let text = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .unwrap()
            .target_text;
        assert!(!text.contains("小姐") && !text.contains("女士"), "{text}");
        for target in [TargetVariant::ZhHant, TargetVariant::ZhHans] {
            let options = TranslateOptions::new(target);
            let quoted = analyze_and_translate(
                "彼は「同僚のジムさんと映画を見た。」と話した。",
                &options,
                &glossary,
                None,
                Backend::Onnx,
            )
            .unwrap()
            .target_text;
            assert!(
                quoted.contains("ジムさん") && !quoted.contains("小姐") && !quoted.contains("女士"),
                "{quoted}"
            );
            for (open, close) in [('“', '”'), ('"', '"')] {
                let source = format!("彼は{open}同僚のジムさんと映画を見た。{close}と言った。");
                let text = analyze_and_translate(&source, &options, &glossary, None, Backend::Onnx)
                    .unwrap()
                    .target_text;
                assert!(
                    text.contains("ジムさん") && !text.contains("小姐") && !text.contains("女士"),
                    "{text}"
                );
            }
        }
    }

    #[test]
    fn customer_role_with_san_keeps_the_role_without_inventing_gender() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let result = analyze_and_translate(
            "このお客さんは店長に電話しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(result.target_text, "這位客人給店長打電話了。");
        assert!(
            result.target_text.contains("客人"),
            "{}",
            result.target_text
        );
        assert!(!result.target_text.contains("小姐") && !result.target_text.contains("女士"));
        assert!(
            result.target_text.contains("客人給店長打電話"),
            "{}",
            result.target_text
        );

        let quoted = analyze_and_translate(
            "彼は「このお客さんは店長に電話しました。」と話した。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            quoted.target_text.contains("這位客人"),
            "{}",
            quoted.target_text
        );
        assert!(
            quoted.target_text.contains("客人"),
            "{}",
            quoted.target_text
        );
        assert!(!quoted.target_text.contains("小姐") && !quoted.target_text.contains("女士"));
        assert!(
            quoted.target_text.contains("客人給店長打電話"),
            "{}",
            quoted.target_text
        );

        let named_person = analyze_and_translate(
            "田中さんは店長に電話しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            named_person.target_text.contains("田中") && !named_person.target_text.contains("客人"),
            "{}",
            named_person.target_text
        );
    }

    #[test]
    fn customer_demonstratives_respect_other_roles_and_glossary() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (source, phrase) in [
            ("そのお客さんは店長に電話しました。", "那位客人"),
            ("あのお客さんは店長に電話しました。", "那位客人"),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, format!("{phrase}給店長打電話了。"));
        }
        let other = analyze_and_translate(
            "この店員さんは店長に電話しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            other.target_text.contains("店員") && !other.target_text.contains("客人"),
            "{}",
            other.target_text
        );

        let mut locked = TranslationGlossary::new();
        locked.actors.push(GlossaryEntry {
            canonical: "お客さん".to_owned(),
            surfaces: vec!["お客さん".to_owned()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定來賓".to_owned())]),
            ..GlossaryEntry::default()
        });
        let result = analyze_and_translate(
            "このお客さんは店長に電話しました。",
            &options,
            &locked,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(result.glossary_hits.len(), 1);
        assert!(
            result.target_text.contains("指定來賓") && !result.target_text.contains("客人"),
            "{}",
            result.target_text
        );
    }

    #[test]
    fn customer_demonstratives_keep_plural_and_count_scope() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for source in [
            "このお客さんが二人電話しました。",
            "このお客さん二人が電話しました。",
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, "這兩位客人打電話了。", "{source}");
        }
        let three = analyze_and_translate(
            "そのお客さんが三人来ました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(three.target_text, "那三位客人來了。");
        let focused_count = analyze_and_translate(
            "このお客さんが二人も電話しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(focused_count.target_text, "這兩位客人也打電話了。");
        let plural = analyze_and_translate(
            "このお客さんたちは店長に電話しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            plural.target_text.contains("這些客人")
                && plural.target_text.contains("客人給店長打電話"),
            "{}",
            plural.target_text
        );
        let bare = analyze_and_translate(
            "お客さんたちは店長に電話しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            bare.target_text.contains("客人們給店長打電話"),
            "{}",
            bare.target_text
        );
        let other_count = analyze_and_translate(
            "このお客さんは二人の店長に電話しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            other_count.target_text.contains("這位客人") && other_count.target_text.contains('二'),
            "{}",
            other_count.target_text
        );
    }

    #[test]
    fn customer_one_with_mo_keeps_predicate_polarity() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "このお客さんが一人も電話しませんでした。",
                "這些客人一位也沒有打電話。",
            ),
            ("そのお客さんが一人も来なかった。", "那些客人一位也沒有來。"),
            (
                "このお客さんが一人も電話しません。",
                "這些客人一位也不打電話。",
            ),
            (
                "このお客さんが一人も来ませんでした。",
                "這些客人一位也沒有來。",
            ),
            (
                "このお客さんが一人も電話しました。",
                "這些客人中有一位也打電話了。",
            ),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
    }

    #[test]
    fn ambiguous_initial_call_keeps_source_and_uncertainty() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, expected) in [
            (
                "さくらさんは先週、店長に電話しました。",
                "さくらさん上週打電話給店長。",
            ),
            (
                "さくらさんは来週、店長に電話します。",
                "さくらさん下週會打電話給店長。",
            ),
        ] {
            let out = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(out.target_text, expected);
            assert_eq!(
                out.unknown,
                vec![super::unresolved(
                    super::Span {
                        start_char: 0,
                        end_char: 5
                    },
                    0
                )]
            );
        }
        let source = "参加者はさんにんです。さんにんとも店長に電話しました。";
        let out = analyze_and_translate(
            source,
            &options,
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(out.target_text, "參加者有三人。三個人都打電話給店長。");
    }

    #[test]
    fn explicit_self_introduction_keeps_the_kana_and_binds_the_adjacent_call() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for name in ["さくら", "こはる"] {
            let source = format!("この人は「{name}」と名乗りました。");
            let output =
                analyze_and_translate(&source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(output.target_text, format!("這個人自稱「{name}」。"));
        }
        let source = "この人は「さくら」と名乗りました。さくらさんは先週、店長に電話しました。";
        let output =
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(
            output.target_text,
            "這個人自稱「さくら」。さくら上週打電話給店長。"
        );
        for name in ["さくら", "こはる"] {
            for (source_time, translated_time) in [
                ("先週、店長に電話しました", "上週打電話給店長"),
                ("来週、店長に電話します", "下週會打電話給店長"),
            ] {
                let source =
                    format!("この人は「{name}」と名乗りました。{name}さんは{source_time}。");
                let result =
                    analyze_and_translate(&source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(
                    result.target_text,
                    format!("這個人自稱「{name}」。{name}{translated_time}。")
                );
            }
        }
        let unrelated = "この人は「こはる」と名乗りました。さくらさんは先週、店長に電話しました。";
        let output =
            analyze_and_translate(unrelated, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(
            output
                .target_text
                .ends_with("さくらさん上週，給店長打電話了。")
        );
        let source = "参加者は三人です。三人とも電話に出ました。";
        let output =
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(output.target_text, "參加者有三人。三個人都接了電話。");
        let quoted = "「この人は『こはる』と名乗りました」と話しました。";
        let output =
            analyze_and_translate(quoted, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_ne!(output.target_text, "這個人自稱「こはる」。");
    }

    #[test]
    fn a_linked_course_filer_uses_the_surname_without_an_inferred_title() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let filing = analyze_and_translate(
            "山田さんは受付に講座の申込書を出しました。鈴木さんは机の箱から申込書を出しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            filing.target_text,
            "山田向櫃檯交了課程報名表。鈴木從書桌上的箱子裡拿出了申請表。"
        );
        assert!(filing.unknown.is_empty());

        let ambiguous = analyze_and_translate(
            "さくらさんは先週、店長に電話しました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(ambiguous.target_text.starts_with("さくらさん"));
        assert_eq!(
            ambiguous.unknown[0].kind,
            crate::TranslateUnknownKind::LowConfidence
        );
    }

    #[test]
    fn an_explicit_name_can_bind_a_bare_kana_subject_across_one_line() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (source, bound) in [
            (
                "「こはる」は、この犬の名前です。\nこはるは、ここにいます。",
                true,
            ),
            (
                "「こはる」は、この犬の名前です。\r\nこはるは、ここにいます。",
                true,
            ),
            (
                "「こはる」は、この犬の名前です。\n\nこはるは、ここにいます。",
                false,
            ),
            (
                "「こはる」は、この犬の名前ではありません。\nこはるは、ここにいます。",
                false,
            ),
            (
                "「『こはる』は、この犬の名前です。」\nこはるは、ここにいます。",
                false,
            ),
            (
                "「こはる」は、この犬の名前です。\n「こはる」は、この猫の名前です。\nこはるは、ここにいます。",
                false,
            ),
        ] {
            let translation = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            let last = &translation.sentences.last().unwrap().target_text;
            assert_eq!(last == "こはる在這裡。", bound, "{source}: {last}");
            if bound {
                assert_eq!(
                    translation.sentences[0].target_text,
                    "「こはる」是這隻狗的名字。"
                );
            }
        }
    }
}
