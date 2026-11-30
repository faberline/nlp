//! Keep the original case of a time covered by a domain glossary.

use super::{
    Atom, CLOCK_ATOM, Document, GlossaryKind, LockedSpan, SpanLockTable, Token, Upos, calendar,
    clock_case_governor, dasu_case_link, daytime, deadline_weekday, group_into_bunsetsus,
    has_temporal_deadline, is_event_boundary, is_event_daypart, letter_deadline,
    normalized_sentence_atoms, past_progressive_at_endpoint, predicate_glossary,
    render_clock_surface, selects_time_value,
};

const VERIFIED_CLOCK: &str = "__ja_verified_glossary_clock";
const VERIFIED_WEEKDAY: &str = "__ja_verified_glossary_weekday";
const VERIFIED_NOON: &str = "__ja_verified_glossary_noon";

#[derive(Clone, Copy, PartialEq, Eq)]
enum TimeKind {
    Clock,
    Weekday,
    Noon,
}

pub(super) fn is_verified_clock(atom: &Atom) -> bool {
    atom.lemma.as_deref() == Some(VERIFIED_CLOCK)
}

pub(super) fn is_verified_weekday(atom: &Atom) -> bool {
    atom.lemma.as_deref() == Some(VERIFIED_WEEKDAY)
}

pub(super) fn is_verified(atom: &Atom) -> bool {
    is_verified_clock(atom) || is_verified_weekday(atom) || is_verified_noon(atom)
}

pub(super) fn is_verified_noon(atom: &Atom) -> bool {
    atom.lemma.as_deref() == Some(VERIFIED_NOON)
}

pub(super) fn verified_lock<'a>(
    atoms: &[Atom],
    locks: Option<&'a SpanLockTable>,
) -> Option<&'a LockedSpan> {
    let locks = locks?;
    if locks.locks.is_empty() {
        return None;
    }
    let time = atoms
        .iter()
        .find(|atom| is_verified(atom) || calendar::is_protected_month_day(atom))?;
    locks
        .locks
        .iter()
        .find(|lock| lock.placeholder == time.surface)
}

struct TimeTerms<'a> {
    time: &'a LockedSpan,
    kind: TimeKind,
    letter: Option<&'a LockedSpan>,
}

fn time_terms<'a>(chars: &[char], locks: &'a SpanLockTable) -> Option<TimeTerms<'a>> {
    let is_letter = |lock| {
        matches!(
            letter_deadline::object_spelling(chars, lock),
            Some(['手', '紙'] | ['手', '紙', 'を'])
        )
    };
    let (lock, letter) = match locks.locks.as_slice() {
        [time] => (time, None),
        [object, time] if is_letter(object) => (time, Some(object)),
        [time, object] if is_letter(object) => (time, Some(object)),
        _ => return None,
    };
    if predicate_glossary::kind(lock) != Some(GlossaryKind::DomainTerm) {
        return None;
    }
    let raw: String = chars
        .get(lock.source_span.start_char..lock.source_span.end_char)?
        .iter()
        .collect();
    let time = raw
        .strip_suffix("までに")
        .or_else(|| raw.strip_suffix("まで"))
        .or_else(|| raw.strip_suffix('に'))
        .unwrap_or(&raw);
    let kind = if render_clock_surface(time).is_some_and(|(_, has_case)| !has_case) {
        TimeKind::Clock
    } else if deadline_weekday(time).is_some()
        && chars[lock.source_span.start_char + time.chars().count()..].starts_with(&['ま', 'で'])
    {
        TimeKind::Weekday
    } else if time == "昼" && letter.is_none() {
        TimeKind::Noon
    } else {
        return None;
    };
    Some(TimeTerms {
        time: lock,
        kind,
        letter,
    })
}

pub(super) fn may_restore(chars: &[char], sentence: &[char], locks: &SpanLockTable) -> bool {
    !sentence
        .iter()
        .any(|c| matches!(c, '「' | '」' | '『' | '』' | '"' | '“' | '”'))
        && (time_terms(chars, locks).is_some()
            || calendar::glossary_date(chars, locks).is_some()
            || daytime::full_glossary_lock(chars, locks).is_some())
}

pub(super) fn render_atoms(
    sentence: usize,
    chars: &[char],
    doc: &Document,
    tokens: &[&Token],
    locks: &SpanLockTable,
) -> Option<Vec<Atom>> {
    // The unlocked view retains the time and its original particles, including fused 時に.
    let mut atoms =
        normalized_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    if let Some(date) = calendar::glossary_date(chars, locks) {
        calendar::lock_glossary_date(&mut atoms, date)?;
        return Some(atoms);
    }
    if let Some(lock) = daytime::full_glossary_lock(chars, locks) {
        daytime::lock_full_daytime(&mut atoms, doc, lock)?;
        return Some(atoms);
    }
    let TimeTerms {
        time: lock,
        kind,
        letter,
    } = time_terms(chars, locks)?;
    let (index, point, governor, finite_noon) = atoms.windows(2).enumerate().find_map(|(index, pair)| {
        let [time, case] = pair else { return None };
        let recognized = match kind {
            TimeKind::Clock => time.lemma.as_deref() == Some(CLOCK_ATOM),
            TimeKind::Noon => !time.is_locked && time.surface == "昼"
                && matches!(time.upos, Some(Upos::Noun | Upos::Adv))
                && matches!(time.deprel.as_str(), "obl" | "advmod" | "iobj"),
            TimeKind::Weekday => {
                // A standalone weekday takes only its own case particles.
                // Leave modified and focused expressions on the native path.
                !time.is_locked
                    && time.deprel == "obl"
                    && deadline_weekday(&time.surface).is_some()
                    && time.doc_tok_idx.is_some_and(|weekday| {
                        case.head == Some(weekday)
                            && atoms.iter().filter(|a| a.head == Some(weekday)).all(|a| {
                                a.span == case.span
                                    || a.surface == "に" && a.span.start_char == case.span.end_char
                            })
                    })
            }
        };
        if !recognized
            || time.span.start_char != lock.source_span.start_char
            || time.span.end_char != case.span.start_char
            || case.is_locked
            || case.upos != Some(Upos::Adp)
        {
            return None;
        }
        let original_end = lock.source_span.end_char;
        let governor = clock_case_governor(time, case, doc)?;
        let action_index = atoms.iter().position(|atom| {
            atom.doc_tok_idx == Some(governor) && !atom.is_locked && atom.upos == Some(Upos::Verb)
        })?;
        let action = &atoms[action_index];
        let finite_tidying = kind == TimeKind::Noon
            && original_end == case.span.end_char
            && is_finite_tidying(&atoms, action_index, governor);
        let mut finite_noon = None;
        let covered = match (case.surface.as_str(), atoms.get(index + 2)) {
            ("まで", Some(ni))
                if ni.surface == "に" && ni.span.start_char == case.span.end_char =>
            {
                // A bare clock needs no repair unless the letter is also protected.
                has_temporal_deadline(&atoms[index..=index + 2], doc)
                    && (original_end == case.span.end_char
                        || original_end == ni.span.end_char
                        || (kind != TimeKind::Clock || letter.is_some())
                            && original_end == time.span.end_char)
            }
            ("まで", _) if finite_tidying => {
                finite_noon = Some(FiniteNoon::Endpoint);
                true
            }
            ("まで", _) if kind == TimeKind::Noon => {
                (original_end == time.span.end_char || original_end == case.span.end_char)
                    && past_progressive_at_endpoint(case, &atoms, doc)
            }
            ("まで", _) if letter.is_none() => {
                original_end == time.span.end_char || original_end == case.span.end_char
            }
            ("に", _) if kind != TimeKind::Weekday => {
                original_end == time.span.end_char || original_end == case.span.end_char
            }
            _ => false,
        };
        if !covered {
            return None;
        }
        let point = case.surface == "に";
        if point && kind == TimeKind::Noon {
            let groups = group_into_bunsetsus(&atoms, doc, sentence);
            let daypart = groups.iter().find(|group| {
                matches!(group.atoms.as_slice(), [day, ni] if day.span == time.span && ni.span == case.span)
            })?;
            if !is_event_daypart(daypart, &groups, &atoms) {
                if !finite_tidying {
                    return None;
                }
                let reading = reading_before_noon(&atoms[..index], governor, doc)?;
                let local = doc.segmentation.clauses.iter().find(|clause| {
                    clause.sentence == sentence
                        && clause.span.start_char <= time.span.start_char
                        && case.span.end_char <= action.span.start_char
                        && action.span.end_char <= clause.span.end_char
                })?;
                let clock = atoms[reading.clock].span;
                if !doc.segmentation.clauses.iter().any(|clause| {
                    clause.sentence == sentence
                        && clause.span.start_char <= clock.start_char
                        && atoms[index - 2].span.end_char <= clause.span.end_char
                        && clause.span.end_char <= local.span.start_char
                }) {
                    return None;
                }
                // Exclude only the start that belongs to the proved reading.
                // Other starts still take part in the point-versus-range check.
                let without_reading_start = groups
                    .iter()
                    .filter(|group| {
                        !(group.case_particle.as_deref() == Some("から")
                            && group.atoms.iter().any(|atom| atom.span == clock))
                    })
                    .cloned()
                    .collect::<Vec<_>>();
                if !is_event_daypart(daypart, &without_reading_start, &atoms) {
                    return None;
                }
                finite_noon = Some(FiniteNoon::AfterReading(reading));
            }
        }
        let lemma = action.lemma.as_deref().unwrap_or(&action.surface);
        // Scheduled starts and ends already render clock points without an added 在.
        if point && is_event_boundary(lemma) {
            return None;
        }
        // Plain transitive する can set a value without a separate lexical verb.
        if point
            && (selects_time_value(lemma)
                || lemma == "する"
                    && atoms
                        .iter()
                        .any(|atom| atom.head == Some(governor) && atom.deprel == "obj"))
        {
            return None;
        }
        Some((index, point, governor, finite_noon))
    })?;
    if let Some(letter) = letter {
        letter_deadline::lock_timed_letter(&mut atoms, chars, doc, sentence, letter, governor)?;
    }
    let time = &mut atoms[index];
    time.lemma = Some(
        match kind {
            TimeKind::Clock => VERIFIED_CLOCK,
            TimeKind::Weekday => VERIFIED_WEEKDAY,
            TimeKind::Noon => VERIFIED_NOON,
        }
        .to_owned(),
    );
    time.is_locked = true;
    time.surface.clone_from(&lock.placeholder);
    if point && kind == TimeKind::Clock && !lock.replacement.starts_with('在') {
        time.surface.insert(0, '在');
    }
    match finite_noon {
        Some(FiniteNoon::Endpoint) => localize_work_staff(&mut atoms, governor),
        Some(FiniteNoon::AfterReading(reading)) => {
            atoms[reading.clock].surface.push_str("開始");
            let paper = &mut atoms[reading.paper];
            paper.surface = "文件".to_owned();
            paper.is_locked = true;
            localize_work_staff(&mut atoms, reading.owner);
        }
        None => {}
    }
    Some(atoms)
}

enum FiniteNoon {
    Endpoint,
    AfterReading(ClockedReading),
}

struct ClockedReading {
    owner: usize,
    clock: usize,
    paper: usize,
}

// A clock in the reading clause must not turn the following clause's
// noon point into a range. Prove the reading, its object and its own start.
fn reading_before_noon(prefix: &[Atom], later: usize, doc: &Document) -> Option<ClockedReading> {
    let [.., clock, kara, paper, wo, reading, pause] = prefix else {
        return None;
    };
    let owner = reading.doc_tok_idx?;
    (clock.lemma.as_deref() == Some(CLOCK_ATOM)
        && kara.surface == "から"
        && !kara.is_locked
        && clock_case_governor(clock, kara, doc) == Some(owner)
        && wo.surface == "を"
        && !paper.is_locked
        && paper.surface == "書類"
        && paper.deprel == "obj"
        && paper.head == Some(owner)
        && dasu_case_link(paper, wo)
        && !reading.is_locked
        && reading.upos == Some(Upos::Verb)
        && reading.lemma.as_deref() == Some("読む")
        && reading.deprel == "advcl"
        && reading.head == Some(later)
        && pause.surface == "、"
        && pause.deprel == "punct"
        && pause.head == Some(owner))
    .then_some(ClockedReading {
        owner,
        clock: prefix.len() - 6,
        paper: prefix.len() - 4,
    })
}

fn localize_work_staff(atoms: &mut Vec<Atom>, owner: usize) {
    let Some((first, head)) = atoms.windows(2).enumerate().find_map(|(index, pair)| {
        let [noun, topic] = pair else { return None };
        if noun.is_locked
            || noun.deprel != "nsubj"
            || noun.head != Some(owner)
            || topic.surface != "は"
            || !dasu_case_link(noun, topic)
        {
            return None;
        }
        let first = match noun.surface.as_str() {
            "作業員" => index,
            "員" => index.checked_sub(1).filter(|&previous| {
                let stem = &atoms[previous];
                !stem.is_locked
                    && stem.surface == "作業"
                    && stem.deprel == "compound"
                    && stem.head == noun.doc_tok_idx
                    && stem.span.end_char == noun.span.start_char
            })?,
            _ => return None,
        };
        Some((first, index))
    }) else {
        return;
    };
    let mut worker = atoms[head].clone();
    worker.span.start_char = atoms[first].span.start_char;
    worker.surface = "工作人員".to_owned();
    worker.lemma = None;
    worker.is_locked = true;
    atoms.splice(first..=head, [worker]);
}

// A bare まで can bound an ordinary past activity even without ている.
// Require a finite tidying predicate and its own explicit object.
fn is_finite_tidying(atoms: &[Atom], action: usize, governor: usize) -> bool {
    let [verb, polite, past, period] = &atoms[action..] else {
        return false;
    };
    verb.lemma.as_deref() == Some("片付ける")
        && verb.deprel == "root"
        && polite.lemma.as_deref() == Some("ます")
        && past.surface == "た"
        && [polite, past].iter().all(|atom| {
            !atom.is_locked
                && atom.upos == Some(Upos::Aux)
                && atom.deprel == "aux"
                && atom.head == Some(governor)
        })
        && period.surface == "。"
        && atoms[..action].windows(2).any(|pair| {
            let [object, wo] = pair else { return false };
            !object.is_locked
                && object.deprel == "obj"
                && object.head == Some(governor)
                && wo.surface == "を"
                && dasu_case_link(object, wo)
        })
}

#[cfg(test)]
mod tests {
    use faberline_nlp::Span;
    use faberline_nlp::doc::model::Backend;

    use crate::{
        GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslationGlossary,
        analyze_and_translate,
    };

    fn span_text(text: &str, span: Span) -> String {
        text.chars()
            .skip(span.start_char)
            .take(span.end_char - span.start_char)
            .collect()
    }

    fn check_time_term(source: &str, term: &str, replacement: &str, expected: &str) {
        let glossary = TranslationGlossary {
            domain_terms: vec![GlossaryEntry {
                canonical: term.into(),
                surfaces: vec![term.into()],
                targets: [(TargetVariant::ZhHant, replacement.into())].into(),
                ..GlossaryEntry::default()
            }],
            ..TranslationGlossary::new()
        };
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(result.target_text, expected, "{source}: {term}");
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one glossary hit for {term}");
        };
        assert_eq!(hit.kind, GlossaryKind::DomainTerm);
        assert_eq!(span_text(source, hit.source_span), term);
        assert_eq!(span_text(&result.target_text, hit.target_span), replacement);
    }

    #[test]
    fn clock_term_keeps_deadline_point_and_continuation_distinct() {
        for (source, terms, expected) in [
            (
                "私は六時まで日本語を勉強します。",
                &["六時", "六時まで"][..],
                "我學習日本語到六點整。",
            ),
            (
                "私は六時までに手紙を書きます。",
                &["六時", "六時まで", "六時までに"][..],
                "我最晚在六點整寫完信。",
            ),
            (
                "私は六時に手紙を書きます。",
                &["六時", "六時に"][..],
                "我在六點整寫信。",
            ),
        ] {
            for term in terms {
                check_time_term(source, term, "六點整", expected);
            }
        }
    }

    #[test]
    fn noon_and_daytime_terms_keep_each_native_time_role() {
        for (source, terms, label, expected) in [
            (
                "午前の作業は十二時までです。係員は昼までに机の上を片付けました。",
                &["昼", "昼まで", "昼までに"][..],
                "中午",
                "上午的作業到十二點。工作人員最晚在中午收拾了桌面。",
            ),
            (
                "午前の作業は十二時までです。係員は昼に机の上を片付けました。",
                &["昼", "昼に"][..],
                "中午",
                "上午的作業到十二點。工作人員在中午收拾了桌面。",
            ),
            (
                "午前の作業は十二時までです。係員は昼まで机の上を片付けていました。",
                &["昼", "昼まで"][..],
                "中午",
                "上午的作業到十二點。工作人員一直收拾桌面到中午。",
            ),
            (
                "係員は日中に机の上を片付けました。",
                &["日中", "日中に"][..],
                "白天",
                "工作人員白天收拾了桌面。",
            ),
        ] {
            for term in terms {
                check_time_term(source, term, label, expected);
            }
        }
    }

    #[test]
    fn finite_noon_terms_distinguish_a_later_point_from_a_tidying_endpoint() {
        check_time_term(
            "作業員は八時から書類を読み、昼に机の上を片付けました。",
            "昼に",
            "中午",
            "工作人員從八點開始讀文件，在中午收拾了桌面。",
        );
        let endpoint = "作業員は昼まで机の上を片付けました。";
        for replacement in ["中午", "到中午"] {
            check_time_term(endpoint, "昼まで", replacement, "工作人員收拾桌面到中午。");
        }
    }

    #[test]
    fn noon_terms_keep_any_existing_time_marker_once() {
        check_time_term(
            "係員は昼までに机の上を片付けました。",
            "昼までに",
            "最晚在中午",
            "工作人員最晚在中午收拾了桌面。",
        );
        check_time_term(
            "係員は昼に机の上を片付けました。",
            "昼に",
            "在中午",
            "工作人員在中午收拾了桌面。",
        );
        for term in ["昼", "昼まで"] {
            check_time_term(
                "係員は昼まで机の上を片付けていました。",
                term,
                "到中午",
                "工作人員一直收拾桌面到中午。",
            );
        }
    }

    #[test]
    fn noon_and_daytime_terms_require_their_native_action_and_time_reading() {
        for (source, term, label, expected) in [
            (
                "係員は昼までに書類を読み、午後に机の上を片付けました。",
                "昼までに",
                "中午",
                "工作人員最晚在中午讀書類，下午收拾了桌面。",
            ),
            (
                "係員は昼を食べて机を片付けました。",
                "昼",
                "午餐",
                "工作人員吃午餐，收拾了書桌。",
            ),
            ("昼にしましょう。", "昼に", "午餐", "午餐做吧。"),
            (
                "政府は日中に協力を求めました。",
                "日中に",
                "日中兩國",
                "政府要求了日中兩國的合作。",
            ),
        ] {
            check_time_term(source, term, label, expected);
        }
    }

    #[test]
    fn month_day_terms_keep_the_deadline_and_the_event_date_distinct() {
        for (source, terms, prefix) in [
            (
                "田中さんは四月五日までに予約の記録を確認しました。",
                &["四月五日", "四月五日まで", "四月五日までに"][..],
                "田中最晚在",
            ),
            (
                "田中さんは四月五日に予約の記録を確認しました。",
                &["四月五日", "四月五日に"][..],
                "田中在",
            ),
        ] {
            for term in terms {
                for date in ["四月五日", "4月5日"] {
                    check_time_term(
                        source,
                        term,
                        date,
                        &format!("{prefix}{date}確認了預約的記錄。"),
                    );
                }
            }
            let before = prefix.strip_suffix('在').unwrap();
            let term = terms.last().unwrap();
            check_time_term(
                source,
                term,
                "在四月五日",
                &format!("{before}在四月五日確認了預約的記錄。"),
            );
        }
    }

    #[test]
    fn month_day_terms_do_not_turn_durations_or_until_limits_into_event_dates() {
        for (source, term, label, expected) in [
            (
                "田中さんは四月五日まで予約の記録を確認しました。",
                "四月五日まで",
                "指定日",
                "田中確認了指定日的預約的記錄。",
            ),
            (
                "田中さんは五日間、予約の記録を確認しました。",
                "五日間",
                "指定日數",
                "田中指定日數，確認了預約的記錄。",
            ),
            (
                "田中さんは五日に一回予約の記録を確認しました。",
                "五日に",
                "五天",
                "田中一回五天確認了預約的記錄。",
            ),
        ] {
            check_time_term(source, term, label, expected);
        }
    }

    #[test]
    fn weekday_question_terms_keep_the_due_day_and_event_day_distinct() {
        for (source, terms, expected) in [
            (
                "来週は何曜日までに会議の資料を送りますか。",
                &["何曜日", "何曜日まで", "何曜日までに"][..],
                "下週最晚星期幾寄送會議的資料？",
            ),
            (
                "来週は何曜日に会議の資料を送りますか。",
                &["何曜日", "何曜日に"][..],
                "下週星期幾寄送會議的資料？",
            ),
        ] {
            for term in terms {
                check_time_term(source, term, "星期幾", expected);
            }
        }
    }

    #[test]
    fn weekday_question_requires_a_date_on_the_action_being_asked_about() {
        for (source, term, expected) in [
            ("何曜日が好きですか。", "何曜日", "星期幾喜歡嗎？"),
            (
                "何曜日に一回会議の資料を送りますか。",
                "何曜日に",
                "一回星期幾寄送會議的資料嗎？",
            ),
            (
                "何曜日に資料を読み、会議の資料を送りますか。",
                "何曜日に",
                "讀星期幾的資料，寄送會議的資料嗎？",
            ),
        ] {
            check_time_term(source, term, "星期幾", expected);
        }
    }

    #[test]
    fn weekday_term_keeps_continuation_and_deadline_distinct() {
        for term in ["日曜日", "日曜日まで"] {
            check_time_term(
                "私は日曜日まで日本語を勉強します。",
                term,
                "星期日",
                "我學習日本語到星期日。",
            );
        }
        for term in ["日曜日", "日曜日まで", "日曜日までに"] {
            check_time_term(
                "私は日曜日までに手紙を書きます。",
                term,
                "星期日",
                "我最晚在星期日寫完信。",
            );
        }
    }

    #[test]
    fn weekday_terms_leave_other_weekday_roles_on_the_native_path() {
        for (source, term, expected) in [
            (
                "私は日曜日に手紙を書きます。",
                "日曜日に",
                "我寫星期日的信。",
            ),
            (
                "私は次の日曜日まで日本語を勉強します。",
                "日曜日まで",
                "我學習次的星期日的日本語。",
            ),
            (
                "私は日曜日までしか日本語を勉強しません。",
                "日曜日まで",
                "我星期日只有不學習日本語。",
            ),
        ] {
            check_time_term(source, term, "星期日", expected);
        }
    }

    #[test]
    fn event_boundary_clock_points_keep_the_native_format() {
        for term in ["午後二時半", "午後二時半に"] {
            check_time_term(
                "会議は午後二時半に始まります。",
                term,
                "下午兩點半",
                "會議下午兩點半開始。",
            );
        }
        for term in ["六時", "六時に"] {
            check_time_term(
                "会議は六時に終わります。",
                term,
                "六點整",
                "會議六點整結束。",
            );
        }
    }

    #[test]
    fn clock_point_retains_the_callers_preposition() {
        check_time_term(
            "私は六時に手紙を書きます。",
            "六時に",
            "在六點整",
            "我在六點整寫信。",
        );
    }

    #[test]
    fn clock_boundaries_retain_the_callers_existing_markers() {
        for (source, term, replacement, expected) in [
            (
                "私は六時までに手紙を書きます。",
                "六時までに",
                "最晚在六點整",
                "我最晚在六點整寫完信。",
            ),
            (
                "私は六時までに手紙を書きます。",
                "六時までに",
                "在六點整",
                "我最晚在六點整寫完信。",
            ),
            (
                "私は六時まで日本語を勉強します。",
                "六時まで",
                "到六點整",
                "我學習日本語到六點整。",
            ),
        ] {
            check_time_term(source, term, replacement, expected);
        }
    }

    #[test]
    fn a_selected_clock_value_keeps_its_existing_rendering() {
        check_time_term(
            "私は会議の時間を六時にします。",
            "六時に",
            "六點整",
            "我六點整會議的時間。",
        );
    }
}
