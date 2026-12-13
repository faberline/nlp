//! Japanese behaviour redone from older branches, one test group per gap.
use faberline_nlp::doc::{Upos, model::Backend};
use faberline_nlp::lexicon::ja::lookup_ja_gloss;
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

#[test]
fn a_locked_venue_keeps_its_at_in_a_request() {
    for (source, term, label, expected) in [
        (
            "ここで写真を撮らないでください。",
            "ここで",
            "此處",
            "請不要在此處拍攝照片。",
        ),
        (
            "公園でたばこを吸わないでください。",
            "公園で",
            "指定公園",
            "請不要在指定公園抽菸。",
        ),
        (
            "図書館で本を読まないでください。",
            "図書館で",
            "閱覽室",
            "請不要在閱覽室讀書。",
        ),
        (
            "ここで写真を撮ってください。",
            "ここで",
            "此處",
            "請在此處拍攝照片。",
        ),
        // A label that already says "at" is not given a second one.
        (
            "ここで写真を撮らないでください。",
            "ここで",
            "在此處",
            "請不要在此處拍攝照片。",
        ),
    ] {
        check_terms(source, &[(GlossaryKind::Place, term, label)], expected);
    }
}

#[test]
fn a_locked_object_with_wo_stays_after_its_verb() {
    for (source, term, label, expected) in [
        ("本を読まないでください。", "本を", "書本", "請不要讀書本。"),
        (
            "ここで写真を撮らないでください。",
            "写真を",
            "相片",
            "請不要在這裡拍攝相片。",
        ),
        (
            "ここでこの写真を撮らないでください。",
            "この写真を",
            "這張相片",
            "請不要在這裡拍攝這張相片。",
        ),
    ] {
        check_terms(source, &[(GlossaryKind::Object, term, label)], expected);
    }
}

#[test]
fn a_negative_verb_term_without_de_keeps_the_request_order() {
    check_terms(
        "ここで写真を撮らないでください。",
        &[
            (GlossaryKind::DomainTerm, "撮らない", "不要拍攝"),
            (GlossaryKind::Place, "ここで", "此處"),
            (GlossaryKind::Object, "写真を", "相片"),
        ],
        "請在此處不要拍攝相片。",
    );
}

#[test]
fn a_meal_term_that_says_after_follows_the_meal() {
    let verb = (GlossaryKind::DomainTerm, "食べて", "吃完後");
    check_terms(
        "朝ご飯を食べて、学校へ行きました。",
        &[verb],
        "早餐吃完後，去了學校。",
    );
    check_terms(
        "昼ご飯を食べて、図書館へ行きました。",
        &[verb],
        "中午飯吃完後，去了圖書館。",
    );
    check_terms(
        "朝ご飯を食べて、学校へ行きました。",
        &[
            (GlossaryKind::Object, "朝ご飯を", "早餐"),
            (GlossaryKind::Place, "学校へ", "新校舍"),
            verb,
        ],
        "早餐吃完後，去了新校舍。",
    );
    // A term without "after" keeps the usual order.
    check_terms(
        "朝ご飯を食べて、学校へ行きました。",
        &[(GlossaryKind::DomainTerm, "食べて", "享用")],
        "享用了早餐後，去了學校。",
    );
}

#[test]
fn a_negative_term_without_de_keeps_the_link_to_the_departure() {
    let object = (GlossaryKind::Object, "傘を", "雨具");
    let negative = (GlossaryKind::DomainTerm, "持たない", "未攜帶");
    let departure = (GlossaryKind::DomainTerm, "出かけました", "已經出門");
    for source in [
        "傘を持たないで、出かけました。",
        "傘を持たないで出かけました。",
    ] {
        check_terms(
            source,
            &[object, negative, departure],
            "未攜帶雨具就已經出門。",
        );
        check_terms(source, &[object, negative], "未攜帶雨具就出門了。");
    }
    // A question does not assert that the departure followed.
    check_terms(
        "傘を持たないで、出かけましたか。",
        &[object, negative],
        "雨具未攜帶，出門了嗎？",
    );
}

#[test]
fn a_schedule_the_rule_cannot_render_keeps_its_from() {
    for source in [
        "会議は明日三時からです。",
        "会議は毎朝九時からです。",
        "会議は十日三時からです。",
        "会議は三時からですが、遅れます。",
        "会議は本当に三時からですか。",
        "会議は九時と二時からです。",
    ] {
        let output = run(source, &[]).target_text;
        assert!(output.contains('從'), "{source}: {output}");
    }
}

#[test]
fn a_label_that_already_forbids_is_not_negated_again() {
    check_terms(
        "写真を撮らないでください。",
        &[(GlossaryKind::DomainTerm, "撮らない", "避免")],
        "請避免照片。",
    );
}

#[test]
fn a_title_inside_a_name_does_not_move_the_recipient() {
    let output = run(
        "佐藤先生に鍵を渡した。",
        &[(GlossaryKind::DomainTerm, "先生", "老師")],
    );
    assert_eq!(output.target_text, "給老師佐藤遞給了鑰匙。");
}

#[test]
fn a_manner_phrase_with_de_is_not_a_venue() {
    check_terms(
        "一人で待ってください。",
        &[(GlossaryKind::Place, "一人で", "獨自")],
        "請獨自等待。",
    );
}

#[test]
fn a_schedule_takes_any_date_daypart_and_clock() {
    let dates = [
        ("", ""),
        ("十月五日の", "十月五日"),
        ("十二月三日の", "十二月三日"),
    ];
    let times = [
        ("八時", "八點"),
        ("夜八時", "夜晚八點"),
        ("三時十五分", "三點十五分"),
        ("午後二時四十分", "下午兩點四十分"),
        ("零時五分", "零點五分"),
        ("三時半", "三點半"),
    ];
    for (date, date_zh) in dates {
        for (time, time_zh) in times {
            let source = format!("会議は{date}{time}からです。");
            let expected = format!("會議從{date_zh}{time_zh}開始。");
            assert_eq!(run(&source, &[]).target_text, expected, "{source}");
        }
    }
}

#[test]
fn a_schedule_can_start_on_a_date_or_at_an_asked_time() {
    check(&[
        ("展覧会は十月一日からです。", "展覽會從十月一日開始。"),
        ("会議は三月五日からです。", "會議從三月五日開始。"),
        (
            "会議は十二月三日の何時からですか。",
            "會議從十二月三日幾點開始？",
        ),
        (
            "会議は五月二日零時五分に終わります。",
            "會議在五月二日零點五分結束。",
        ),
    ]);
}

#[test]
fn other_sources_are_not_schedules() {
    for source in [
        "駅からです。",
        "暑いからです。",
        "母からです。",
        "大阪からです。",
    ] {
        let output = run(source, &[]).target_text;
        assert!(
            output.contains('從') || output.contains("因為"),
            "{source}: {output}"
        );
        assert!(!output.contains("開始"), "{source}: {output}");
    }
    let duration = run("作業は三時間十五分です。", &[]).target_text;
    assert!(!duration.contains('點'), "{duration}");
}

#[test]
fn a_softened_request_keeps_the_venue_marker() {
    check_terms(
        "ここで写真を撮らないでくださいね。",
        &[(GlossaryKind::Place, "ここで", "此處")],
        "請不要在此處拍攝照片呢。",
    );
}

#[test]
fn other_named_meals_also_come_before_the_trip() {
    for meal in ["夕飯", "朝飯", "昼飯", "晩飯"] {
        let source = format!("{meal}を食べて、学校へ行きました。");
        let output = run(&source, &[(GlossaryKind::DomainTerm, "食べて", "吃完後")]).target_text;
        let (before, _) = output.split_once("吃完後").expect(&output);
        assert!(!before.is_empty(), "{source}: {output}");
    }
}

#[test]
fn a_schedule_question_that_cannot_render_keeps_its_start() {
    for source in [
        "会議は三時からですかね？",
        "会議は十二月三日の三時からですかね？",
        "先生と学生は三時からです。",
    ] {
        let output = run(source, &[]).target_text;
        assert!(output.contains('從'), "{source}: {output}");
    }
    check(&[
        ("会議は三時からですか。", "會議從三點開始嗎？"),
        ("会議は三時からですよね。", "會議從三點開始呢。"),
        ("会議は三時ですかね？", "會議是三點呢？"),
    ]);
}

#[test]
fn place_entries_cannot_turn_manner_into_a_venue() {
    let mut wrong = Vec::new();
    for (term, label) in [
        ("自分で", "自行"),
        ("手作業で", "手動"),
        ("みんなで", "大家一起"),
        ("全員で", "全體一起"),
    ] {
        let source = format!("{term}鍵を開けてください。");
        let output = run(&source, &[(GlossaryKind::Place, term, label)]);
        assert_eq!(output.glossary_hits.len(), 1, "{source}");
        if !output.target_text.starts_with(&format!("請{label}")) {
            wrong.push((source, output.target_text));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");

    check_terms(
        "入口で待ってください。",
        &[(GlossaryKind::Place, "入口で", "指定入口")],
        "請在指定入口等待。",
    );
}

#[test]
fn caller_named_venues_keep_their_location_marker() {
    for (place, label) in [
        ("ロビーで", "大廳"),
        ("会場で", "指定會場"),
        ("駅前で", "車站前"),
        ("出口で", "指定出口"),
        ("室内で", "室內"),
        ("こちらで", "這邊"),
    ] {
        check_terms(
            &format!("{place}待ってください。"),
            &[(GlossaryKind::Place, place, label)],
            &format!("請在{label}等待。"),
        );
    }
}

#[test]
fn a_venue_in_a_relative_clause_stays_with_its_own_action() {
    check_terms(
        "授業で使う資料を読んでください。",
        &[
            (GlossaryKind::Place, "授業で", "課堂上"),
            (GlossaryKind::Object, "資料を", "教材"),
        ],
        "請讀在課堂上使用的教材。",
    );
}

#[test]
fn proven_manner_or_means_keep_their_exact_gloss() {
    // The B1 lexicon adds a gloss for the noun 試し that the request can use.
    let trial = match lookup_ja_gloss("試し", Some(Upos::Noun)) {
        None => "請免費測試。",
        Some("嘗試") => "請免費嘗試。",
        gloss => panic!("unexpected gloss for 試し: {gloss:?}"),
    };
    for (term, label, action, expected) in [
        ("自分で", "自行", "鍵を開けて", "請自行打開鑰匙。"),
        ("自力で", "靠自己", "鍵を開けて", "請靠自己打開鑰匙。"),
        ("手作業で", "手動", "鍵を開けて", "請手動打開鑰匙。"),
        ("みんなで", "大家一起", "歌って", "請大家一起唱。"),
        ("全員で", "全體一起", "集まって", "請全體一起集合。"),
        ("二人で", "兩人一起", "待って", "請兩人一起等待。"),
        ("急ぎで", "趕快", "返事をして", "請趕快做返事。"),
        ("無料で", "免費", "試して", trial),
        ("電話で", "用電話", "連絡して", "請用電話聯絡。"),
        ("日本語で", "用日文", "話して", "請用日文說。"),
        ("バスで", "搭公車", "来て", "請搭公車來。"),
    ] {
        check_terms(
            &format!("{term}{action}ください。"),
            &[(GlossaryKind::Place, term, label)],
            expected,
        );
    }
}

#[test]
fn a_tentative_schedule_question_localizes_the_full_stop() {
    check(&[
        ("会議は三時からですかね。", "會議從三點開始嗎？"),
        ("会議は何時からですかね。", "會議從幾點開始？"),
        ("会議は五時までですかね。", "會議到五點嗎？"),
        ("会議は三時ですかね。", "會議是三點呢。"),
        ("会議は三時からですよね。", "會議從三點開始呢。"),
        ("彼は校門からですかね。", "他從校門，是呢。"),
    ]);
}

#[test]
fn a_place_label_with_its_own_preposition_keeps_it() {
    check_terms(
        "ネットで調べてください。",
        &[(GlossaryKind::Place, "ネットで", "透過網路")],
        "請透過網路調べ。",
    );
    // B1 identifies the complete noun 手続き, including its final kana.
    let procedures = match lookup_ja_gloss("手続き", Some(Upos::Noun)) {
        None => "請透過學校做手続き。",
        Some("手續") => "請透過學校做手續。",
        gloss => panic!("unexpected gloss for 手続き: {gloss:?}"),
    };
    check_terms(
        "学校で手続きをしてください。",
        &[(GlossaryKind::Place, "学校で", "透過學校")],
        procedures,
    );
    for label in [
        "透過櫃檯",
        "經由櫃檯",
        "藉由櫃檯",
        "通過櫃檯",
        "在櫃檯",
        "於櫃檯",
    ] {
        check_terms(
            "窓口で支払ってください。",
            &[(GlossaryKind::Place, "窓口で", label)],
            &format!("請{label}結帳。"),
        );
    }
}

#[test]
fn request_labels_keep_their_exact_meaning_with_fixed_vocabulary() {
    check_terms(
        "無料で使ってください。",
        &[(GlossaryKind::Place, "無料で", "免費")],
        "請免費使用。",
    );
    check_terms(
        "学校で確認してください。",
        &[(GlossaryKind::Place, "学校で", "透過學校")],
        "請透過學校確認。",
    );
}

#[test]
fn a_venue_label_without_a_preposition_still_needs_at() {
    for label in ["指定櫃檯", "用餐區", "以色列會館"] {
        check_terms(
            "ロビーで待ってください。",
            &[(GlossaryKind::Place, "ロビーで", label)],
            &format!("請在{label}等待。"),
        );
    }
}

#[test]
fn a_request_adds_negation_only_when_the_gloss_lacks_it() {
    for (label, expected) in [
        ("毋抽菸", "請在這裡毋抽菸。"),
        ("毋須抽菸", "請在這裡毋須抽菸。"),
        ("請毋抽菸", "在這裡請毋抽菸。"),
        ("抽菸", "請不要在這裡抽菸。"),
    ] {
        check_terms(
            "ここでたばこを吸わないでください。",
            &[(GlossaryKind::DomainTerm, "吸わない", label)],
            expected,
        );
    }
    for (label, expected) in [
        ("麻煩避免拍照", "在這裡麻煩避免拍照。"),
        ("拜託別拍照", "在這裡拜託別拍照。"),
        ("拍照", "請不要在這裡拍照。"),
    ] {
        check_terms(
            "ここで写真を撮らないでください。",
            &[(GlossaryKind::DomainTerm, "撮らない", label)],
            expected,
        );
    }
}

#[test]
fn a_bare_prohibition_gloss_keeps_its_object_and_site_once() {
    check_terms(
        "ここでたばこを吸わないでください。",
        &[(GlossaryKind::DomainTerm, "吸わない", "禁止抽菸")],
        "請在這裡禁止抽菸。",
    );
    check_terms(
        "ここで写真を撮らないでください。",
        &[(GlossaryKind::DomainTerm, "撮らない", "避免拍照")],
        "請在這裡避免拍照。",
    );
    check_terms(
        "ここでたばこを吸わないでください。",
        &[
            (GlossaryKind::Place, "ここで", "此處"),
            (GlossaryKind::DomainTerm, "吸わない", "禁止抽菸"),
        ],
        "請在此處禁止抽菸。",
    );
    check_terms(
        "ここでたばこを吸わないでください。",
        &[
            (GlossaryKind::Place, "ここで", "此處"),
            (GlossaryKind::Object, "たばこを", "菸"),
            (GlossaryKind::DomainTerm, "吸わない", "禁止抽菸"),
        ],
        "請在此處禁止抽菸。",
    );
    check_terms(
        "ここで写真を撮らないでください。",
        &[
            (GlossaryKind::Place, "ここで", "此處"),
            (GlossaryKind::DomainTerm, "撮らない", "避免拍照"),
        ],
        "請在此處避免拍照。",
    );

    check_terms(
        "ここで傘を持たないでください。",
        &[
            (GlossaryKind::Place, "ここで", "此處"),
            (GlossaryKind::Object, "傘を", "雨傘"),
            (GlossaryKind::DomainTerm, "持たない", "未攜帶"),
        ],
        "請在此處未攜帶雨傘。",
    );
}

#[test]
fn spacing_after_the_request_still_exposes_the_negative_gloss() {
    let source = "ここで写真を撮らないでください。";
    let translation = run(
        source,
        &[(GlossaryKind::DomainTerm, "撮らない", "請 避免拍照")],
    );
    assert_eq!(translation.target_text, "在這裡請避免拍照。");
    let [hit] = translation.glossary_hits.as_slice() else {
        panic!("expected one glossary hit");
    };
    assert_eq!(hit.canonical, "撮らない");
    assert_eq!(
        (hit.source_span.start_char, hit.source_span.end_char),
        (6, 10)
    );
    assert_eq!(
        (hit.target_span.start_char, hit.target_span.end_char),
        (3, 8)
    );
}

#[test]
fn a_place_label_can_express_location_inside_its_phrase() {
    for label in ["就在大廳", "只在大廳", "先在大廳"] {
        check_terms(
            "ロビーで待ってください。",
            &[(GlossaryKind::Place, "ロビーで", label)],
            &format!("請{label}等待。"),
        );
    }
    check_terms(
        "影で静かに待ってください。",
        &[(GlossaryKind::Place, "影で", "靜候於幕後")],
        "請靜候於幕後安靜在等待。",
    );
    check_terms(
        "ロビーで待ってください。",
        &[(GlossaryKind::Place, "ロビーで", "自在會館")],
        "請在自在會館等待。",
    );
}
