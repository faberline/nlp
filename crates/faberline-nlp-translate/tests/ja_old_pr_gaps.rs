//! Japanese behaviour redone from older branches, one test group per gap.
use faberline_nlp::doc::model::Backend;
use faberline_nlp_translate::{
    GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslatedDocument,
    TranslationGlossary, analyze_and_translate,
};

type Term = (GlossaryKind, &'static str, &'static str);

fn run(source: &str, terms: &[Term]) -> TranslatedDocument {
    let mut glossary = TranslationGlossary::new();
    for &(kind, term, target) in terms {
        let entries = match kind {
            GlossaryKind::Actor => &mut glossary.actors,
            GlossaryKind::Object => &mut glossary.objects,
            GlossaryKind::DomainTerm => &mut glossary.domain_terms,
            GlossaryKind::Place => &mut glossary.places,
        };
        entries.push(GlossaryEntry {
            canonical: term.to_owned(),
            surfaces: vec![term.to_owned()],
            targets: [(TargetVariant::ZhHant, target.to_owned())].into(),
            ..Default::default()
        });
    }
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap()
}

fn check(cases: &[(&str, &str)]) {
    for &(source, expected) in cases {
        assert_eq!(run(source, &[]).target_text, expected, "{source}");
    }
}

/// The text is as expected and every term is hit at its own two spans.
fn check_terms(source: &str, terms: &[Term], expected: &str) {
    let translated = run(source, terms);
    assert_eq!(translated.target_text, expected, "{source}");
    assert_eq!(translated.glossary_hits.len(), terms.len(), "{source}");
    let slice = |text: &str, start: usize, end: usize| {
        text.chars()
            .skip(start)
            .take(end - start)
            .collect::<String>()
    };
    for &(_, term, target) in terms {
        let hit = translated
            .glossary_hits
            .iter()
            .find(|hit| hit.canonical == term)
            .unwrap();
        let from = slice(source, hit.source_span.start_char, hit.source_span.end_char);
        let to = slice(
            expected,
            hit.target_span.start_char,
            hit.target_span.end_char,
        );
        assert_eq!((from.as_str(), to.as_str()), (term, target), "{source}");
    }
}

#[test]
fn a_calendar_date_stays_before_its_clock() {
    check(&[
        (
            "会議は五月二日零時に終わります。",
            "會議在五月二日零點結束。",
        ),
        (
            "会議は五月一日二十四時に終わります。",
            "會議在五月一日二十四點結束。",
        ),
        (
            "会議は五月二日三時に終わります。",
            "會議在五月二日三點結束。",
        ),
        (
            "会議は五月二日零時半に終わります。",
            "會議在五月二日零點半結束。",
        ),
        (
            "会議は五月二日零時から始まります。",
            "會議從五月二日零點開始。",
        ),
        (
            "会議は五月二日零時までに終わります。",
            "會議最晚在五月二日零點結束。",
        ),
        (
            "会議は十月二十日零時に始まります。",
            "會議在十月二十日零點開始。",
        ),
        ("五月二日零時に駅で会います。", "在五月二日零點在車站見面。"),
    ]);
    check_terms(
        "会議は五月二日零時に終わります。",
        &[(GlossaryKind::DomainTerm, "零時", "指定鐘點")],
        "會議在五月二日指定鐘點結束。",
    );
    // A duration after the date is not a clock.
    check(&[("五月二日三時間勉強しました。", "五月天二學習了三個小時。")]);
}

#[test]
fn a_schedule_names_when_it_starts() {
    check(&[
        ("会議は三時からです。", "會議從三點開始。"),
        (
            "会議は三月五日の午後二時からです。",
            "會議從三月五日下午兩點開始。",
        ),
        ("授業は九時からだ。", "課從九點開始。"),
        ("受付は午前十時からでした。", "受理當時從上午十點開始。"),
        ("試験は何時からですか。", "考試從幾點開始？"),
        ("会議は三時からではありません。", "會議不是從三點開始。"),
        ("会議は三時からですよ。", "會議從三點開始喔。"),
        ("会議は三時から五時までです。", "會議從三點到五點。"),
        // A place is not a schedule.
        ("この電車は東京からです。", "這輛電車從東京，是。"),
        ("私は家から駅まで歩きます。", "我從家走到車站。"),
    ]);
    check_terms(
        "会議は三時からです。",
        &[(GlossaryKind::DomainTerm, "三時", "指定鐘點")],
        "會議從指定鐘點開始。",
    );
    check_terms(
        "会議は何時からですか。",
        &[(GlossaryKind::DomainTerm, "何時", "哪一刻")],
        "會議從哪一刻開始？",
    );
}

#[test]
fn a_two_digit_class_period_is_one_ordinal() {
    check(&[
        ("十一時限目が始まります。", "第十一節課開始。"),
        ("十二時限目が始まります。", "第十二節課開始。"),
        ("二十一時限目は音楽です。", "第二十一節課是音樂。"),
        ("十一時限目を選びました。", "選擇了第十一節課。"),
        ("三時限目が始まります。", "第三節課開始。"),
        // Not a class period: 目 is the eye.
        ("三時に目が覚めました。", "眼睛在三點甦醒了。"),
    ]);
    check_terms(
        "十二時限目は音楽です。",
        &[(GlossaryKind::DomainTerm, "時限", "節次")],
        "第十二節次是音樂。",
    );
}

#[test]
fn shikumi_is_a_noun_where_a_particle_says_so() {
    for (source, word) in [
        ("電車のしくみを説明しました。", "電車的構造"),
        ("時計の仕組みを説明しました。", "構造"),
        ("社会のしくみを学びます。", "社會的機制"),
        ("このしくみは簡単です。", "機制"),
        ("新しいしくみが必要です。", "機制"),
    ] {
        let target = run(source, &[]).target_text;
        assert!(
            target.contains(word) && !target.contains("しくみ") && !target.contains("仕組み"),
            "{source}: {target}"
        );
    }
    // Here しくむ is the verb.
    for source in [
        "彼らは計画をしくみました。",
        "悪事をしくみ、町を去りました。",
    ] {
        let target = run(source, &[]).target_text;
        assert!(
            !target.contains("機制") && !target.contains("構造"),
            "{source}: {target}"
        );
    }
    let locked = run(
        "電車のしくみを説明しました。",
        &[(GlossaryKind::DomainTerm, "しくみ", "運作原理")],
    );
    assert!(locked.target_text.contains("運作原理"));
    assert_eq!(locked.glossary_hits.len(), 1);
}

const HANDOVER: &str = "授業を担当する先生は、授業後に佐藤さんへ資料を渡しました。";

#[test]
fn a_surname_term_keeps_the_handover_recipient() {
    let with_ni = HANDOVER.replace("さんへ", "さんに");
    for source in [HANDOVER, with_ni.as_str()] {
        for kind in [GlossaryKind::Actor, GlossaryKind::DomainTerm] {
            check_terms(
                source,
                &[(kind, "佐藤", "張先生")],
                "負責授課的老師下課後把資料交給張先生。",
            );
        }
    }
    check_terms(
        HANDOVER,
        &[(GlossaryKind::DomainTerm, "佐藤", "張")],
        "負責授課的老師下課後把資料交給張。",
    );
    check_terms(
        "鈴木さんは高橋さんに写真を渡しました。",
        &[
            (GlossaryKind::DomainTerm, "鈴木", "陳老師"),
            (GlossaryKind::DomainTerm, "高橋", "王同學"),
        ],
        "陳老師把照片交給王同學。",
    );
}

#[test]
fn a_domain_term_takes_its_handover_role_from_the_particle() {
    for (term, label, expected) in [
        (
            "先生は",
            "任課老師",
            "負責授課的任課老師下課後把資料交給佐藤。",
        ),
        (
            "佐藤さんへ",
            "佐藤同學",
            "負責授課的老師下課後把資料交給佐藤同學。",
        ),
        (
            "資料を",
            "指定資料",
            "負責授課的老師下課後把指定資料交給佐藤。",
        ),
    ] {
        check_terms(
            HANDOVER,
            &[(GlossaryKind::DomainTerm, term, label)],
            expected,
        );
    }
}

#[test]
fn a_name_lock_does_not_take_a_locked_suffix_or_a_place() {
    check_terms(
        HANDOVER,
        &[
            (GlossaryKind::DomainTerm, "佐藤", "張先生"),
            (GlossaryKind::DomainTerm, "さん", "君"),
        ],
        "負責授課的老師下課後往君張先生遞給了資料。",
    );
    check_terms(
        "先生は大阪さんへ資料を渡しました。",
        &[(GlossaryKind::DomainTerm, "大阪", "大阪市")],
        "老師往三大阪市遞給了資料。",
    );
    check_terms(
        "「佐藤さんへ」と書きました。",
        &[(GlossaryKind::DomainTerm, "佐藤", "張先生")],
        "「往三張先生」寫了。",
    );
}

#[test]
fn a_term_on_a_verb_stem_keeps_the_polite_verb() {
    for (source, stem, label, expected) in [
        ("私は手紙を書きます。", "書き", "撰寫", "我撰寫信。"),
        ("先生は本を読みます。", "読み", "閱讀", "老師閱讀書。"),
        ("毎朝新聞を読みます。", "読み", "閱讀", "每天早上閱讀報紙。"),
        (
            "私は六時までに報告書を書きます。",
            "書き",
            "撰寫",
            "我最晚在六點撰寫報告書。",
        ),
    ] {
        check_terms(source, &[(GlossaryKind::DomainTerm, stem, label)], expected);
    }
}

#[test]
fn a_time_term_and_a_verb_term_apply_together() {
    let verb = (GlossaryKind::DomainTerm, "書き", "撰寫");
    check_terms(
        "私は六時までに手紙を書きます。",
        &[(GlossaryKind::DomainTerm, "六時までに", "六點整"), verb],
        "我最晚在六點整撰寫信。",
    );
    check_terms(
        "私は六時に手紙を書きます。",
        &[(GlossaryKind::DomainTerm, "六時に", "六點整"), verb],
        "我在六點整撰寫信。",
    );
}
