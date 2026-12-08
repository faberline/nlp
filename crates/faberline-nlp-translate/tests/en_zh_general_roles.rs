use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{RoleMode, RoleVoice, analyze_english_roles};
use faberline_nlp_translate::{
    GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslatedDocument,
    TranslationGlossary, TranslationTrack, analyze_and_translate,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    role: String,
    source_text: String,
    construction: String,
    subject: AnnotatedSpan,
    predicate: AnnotatedSpan,
    object_or_agent: Option<AnnotatedSpan>,
}

#[derive(Deserialize)]
struct AnnotatedSpan {
    start: usize,
    end: usize,
}

impl From<AnnotatedSpan> for Span {
    fn from(value: AnnotatedSpan) -> Self {
        Self {
            start_char: value.start,
            end_char: value.end,
        }
    }
}

fn translate(
    source: &str,
    hint: Option<TargetVariant>,
    glossary: &TranslationGlossary,
) -> TranslatedDocument {
    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    options.source_hint = hint;
    analyze_and_translate(source, &options, glossary, None, Backend::Onnx).unwrap()
}

#[test]
fn public_clauses_bind_whole_roles_before_translation() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/general_roles_v1.json")).unwrap();
    let glossary = TranslationGlossary::new();
    for case in fixture.cases {
        let label = case.id;
        let source = &case.source_text;
        let automatic = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&automatic).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{label}"
        );
        let proof = analyze_english_roles(source);

        if case.role == "control" {
            assert_eq!(proof, None, "{label}");
            assert_eq!(automatic.target_text, *source, "{label}");
            continue;
        }

        let roles = proof.unwrap_or_else(|| panic!("{label}: missing complete source roles"));
        assert_eq!(roles.subject, case.subject.into(), "{label}");
        assert_eq!(roles.predicate, case.predicate.into(), "{label}");

        let argument = case.object_or_agent.map(Into::into);
        if case.construction.starts_with("passive") {
            assert_eq!(roles.voice, RoleVoice::Passive, "{label}");
            assert_eq!(roles.affected, roles.subject, "{label}");
            assert_eq!(roles.actor, argument, "{label}");
        } else {
            assert_eq!(roles.voice, RoleVoice::Active, "{label}");
            let actor = (!case.construction.contains("negative")).then_some(roles.subject);
            assert_eq!(roles.actor, actor, "{label}");
            assert_eq!(Some(roles.affected), argument, "{label}");
        }
        assert_eq!(
            roles.negative,
            case.construction.contains("negative"),
            "{label}"
        );
        if label == "ROLE-DRAFT-04" {
            assert_eq!(roles.mode, RoleMode::May);
            assert!(automatic.target_text.contains("可能獲選"));
        }
        assert_eq!(automatic.track, TranslationTrack::VariantRule, "{label}");
        assert!(automatic.unknown.is_empty(), "{label}");
    }
}

fn slice(text: &str, span: Span) -> String {
    text.chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
}

#[test]
fn generic_role_glossaries_use_absolute_document_spans() {
    let source = "We will provide blank paper and pencils. German Ambassador Wolfgang Ischinger gives remarks.";
    let mut glossary = TranslationGlossary::new();
    let term = |surface: &str, target: &str| GlossaryEntry {
        canonical: surface.into(),
        surfaces: vec![surface.into()],
        targets: [(TargetVariant::ZhHant, target.into())].into(),
        ..GlossaryEntry::default()
    };
    glossary
        .actors
        .push(term("German Ambassador Wolfgang Ischinger", "指定大使"));
    glossary.objects.push(term("remarks", "指定談話"));
    let output = translate(source, None, &glossary);
    assert!(output.target_text.ends_with("指定大使發表指定談話。"));
    assert_eq!(output.glossary_hits.len(), 2);
    for hit in &output.glossary_hits {
        let (original, target) = match hit.kind {
            GlossaryKind::Actor => ("German Ambassador Wolfgang Ischinger", "指定大使"),
            GlossaryKind::Object => ("remarks", "指定談話"),
            kind => panic!("unexpected role: {kind:?}"),
        };
        assert_eq!(hit.sentence, Some(1));
        assert_eq!(slice(source, hit.source_span), original);
        assert_eq!(slice(&output.target_text, hit.target_span), target);
    }
}

#[test]
fn a_need_clause_keeps_its_noun_in_public_coordination() {
    let glossary = TranslationGlossary::new();
    let cases = [
        // National Archives, Knowing Your Records, Follow-Up on Your Findings.
        (
            "If the goal was to identify unscheduled records or schedules that need to be updated, then prepare new schedules.",
            "如果目標是找出尚未排定保存時程的紀錄，或需要更新的時程表，就要準備新的時程表。",
        ),
        // CDC, STEPS to Care: Care Team Meeting/Case Conference Form, p. 3.
        // Public-domain text. CDC does not endorse this project.
        (
            "Include adherence barriers, risk behaviors, disclosure issues, housing issues, social issues, and any other behavioral, clinical, or psychosocial concerns that need to be addressed",
            "請納入依從治療的障礙、風險行為、揭露問題、居住問題、社會問題，以及其他需要處理的行為、臨床或心理社會層面疑慮。",
        ),
    ];
    for (source, target) in cases {
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(auto.target_text, target);
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        assert!(auto.unknown.is_empty());
        assert_eq!(
            serde_json::to_value(auto).unwrap(),
            serde_json::to_value(explicit).unwrap(),
        );
    }
}

#[test]
fn comparisons_keep_both_cohorts_and_the_compared_property() {
    let glossary = TranslationGlossary::new();
    let cases = [
        // National Archives, Guide to Inventorying, Scheduling and
        // Disposition of Federal Records, physical p. 19.
        (
            "Records that were previously scheduled will have slightly different information needs from those that have never been scheduled.",
            "先前已排定時程的紀錄與從未排定時程的紀錄，兩者所需的資訊會略有不同。",
        ),
        // U.S. General Accounting Office, Developing and Using
        // Questionnaires (1993), public-domain report.
        (
            "In both surveys, the mailgram contractor had neglected to send out follow-up notices. This could have resulted in misrepresentation of the respondents' views, insofar as the groups that were excluded differed from those that were included.",
            "在這兩項調查中，電報承包商疏未寄出後續通知。 這可能使受訪者的意見失真，影響程度取決於被排除的群體與納入的群體有多大差異。",
        ),
        // U.S. Census Bureau and Bureau of Labor Statistics, Current
        // Population Survey, Technical Paper 66 (2006), p. 16-1.
        (
            "These lower coverage rates for minorities affect labor force estimates because people who are missed by the CPS are on the average likely to be different from those who are included.",
            "少數族裔的涵蓋率較低，這會影響勞動力估計，因為未被納入 CPS 調查的人，平均而言很可能與已納入調查的人不同。",
        ),
    ];
    for (source, target) in cases {
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(auto.target_text, target);
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        assert!(auto.unknown.is_empty());
        assert_eq!(
            serde_json::to_value(auto).unwrap(),
            serde_json::to_value(explicit).unwrap(),
        );
    }
}

#[test]
fn an_until_prohibition_and_a_negated_requirement_keep_their_own_scope() {
    let glossary = TranslationGlossary::new();
    let sources = [
        // National Archives, Guide to Inventorying, Scheduling and
        // Disposition of Federal Records, physical p. 28.
        (
            "Agencies must not destroy records until they are approved for destruction on an approved records schedule.",
            "紀錄在已核准的紀錄時程表上列為可銷毀之前，機關不得銷毀。",
        ),
        // National Park Service, Trip Planning Guide, physical p. 8.
        (
            "A Trip Plan is NOT required to visit a national park.",
            "造訪國家公園不必準備行程計畫。",
        ),
        // Internal Revenue Manual, section 1.15.6.17, item 14.
        (
            "Original source (e.g., paper) records must not be destroyed until digitization validation is approved and a system backup is completed.",
            "在數位化驗證獲准且系統備份完成之前，不得銷毀紙本等原始來源紀錄。",
        ),
        // U.S. Fish & Wildlife Service, Swan River National Wildlife
        // Refuge services, Passes.
        (
            "A pass is not required to visit Swan River National Wildlife Refuge.",
            "前往天鵝河國家野生動物保護區不需要通行證。",
        ),
    ];
    for (source, target) in sources {
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(auto.target_text, target);
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        assert!(auto.unknown.is_empty());
        assert_eq!(
            serde_json::to_value(auto).unwrap(),
            serde_json::to_value(explicit).unwrap(),
        );
    }
}

#[test]
fn conditional_directives_and_follow_guidance_preserve_roles() {
    let glossary = TranslationGlossary::new();
    let sources = [
        // National Park Service, Trip Planning Guide, pp. 1 and 6.
        (
            "Follow the principles outlined in this guide to help you avoid the most common mistakes people make.",
            "請遵循本指南列出的原則，這樣可以幫你避開大家最常犯的錯誤。",
        ),
        (
            "If you must leave the group, use the buddy system.",
            "如果你必須離開團隊，請採用結伴制度。",
        ),
        // National Weather Service, 2021 NC Winter Preparedness, p. 1.
        (
            "If you must go out when snow and ice are on the ground, let someone know your destination and when you plan to arrive.",
            "如果地上有冰雪，而你必須外出，請告訴他人你的目的地和預計抵達時間。",
        ),
        // Internal Revenue Service, Publication 550 (2025), p. 5.
        (
            "Follow the instructions provided by the payer to prevent or stop backup withholding.",
            "請遵循付款人提供的指示，以避免或停止備用預扣稅款。",
        ),
    ];
    for (source, target) in sources {
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(auto.target_text, target);
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        assert!(auto.unknown.is_empty());
        assert_eq!(
            serde_json::to_value(auto).unwrap(),
            serde_json::to_value(explicit).unwrap(),
        );
    }
}

#[test]
fn timing_and_aspect_keep_the_reference_event_and_ongoing_actions() {
    let glossary = TranslationGlossary::new();
    let sources = [
        // National Archives, guide to inventorying and scheduling records.
        (
            "In this case, the gaining organization must submit a new records schedule to NARA within one year of the reorganization.",
            "在這種情況下，承接職能的機關必須在重組後一年內向 NARA 提交新的紀錄時程表。",
        ),
        (
            "We are marking superseded schedules as an ongoing process.",
            "我們持續標記已被取代的紀錄時程表。",
        ),
        // NASA, Report of the President FY 2024.
        (
            "From February to April 2024, a number of GCD technologies took the microgravity test in a series of parabolic flights that aim to advance innovations supporting the agency’s space exploration goals.",
            "2024 年 2 月至 4 月期間，多項 GCD 技術在一系列拋物線飛行中接受微重力測試。這些飛行旨在推進支持該機構太空探索目標的創新。",
        ),
        // NASA, Orion heat shield findings, December 2024.
        (
            "Engineers already are assembling and integrating the Orion spacecraft for Artemis III based on lessons learned from Artemis I and implementing enhancements to how heat shields for crewed returns from lunar landing missions are manufactured to achieve uniformity and consistent permeability.",
            "工程師根據 Artemis I 的經驗，已在組裝並整合供 Artemis III 使用的 Orion 太空船。他們也正在改進載人登月任務返航時所用隔熱罩的製造方式，目標是讓隔熱罩均勻且透氣性一致。",
        ),
        // NSF Grant General Conditions, 2024 edition, section 15.
        (
            "The recipient must submit final payment requests through ACM$ no later than 120 calendar days after the end date of the award.",
            "受補助者必須在補助案結束日期後 120 個日曆日內透過 ACM$ 提出最終付款請求。",
        ),
        // USGS congressional statement, June 15, 2010.
        (
            "We are continuing to analyze data and refine the estimates including an evaluation of the flow rate after the riser was cut.",
            "我們持續分析資料並改善估算，包括評估立管被切斷後的流量。",
        ),
    ];

    for (source, target) in sources {
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(auto.target_text, target);
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        assert!(auto.unknown.is_empty());
        assert_eq!(
            serde_json::to_value(auto).unwrap(),
            serde_json::to_value(explicit).unwrap(),
        );
    }
}

#[test]
fn dates_and_quantities_keep_their_events_and_entities() {
    let glossary = TranslationGlossary::new();
    let sources = [
        // NARA FOIA Advisory Committee minutes. Keep the source's year.
        (
            "FACA, which Congress passed in 1974, mandates how advisory committees operate: transparently and openly, two qualities central to the work of the National Archives.",
            "國會於 1974 年通過的 FACA 規定，諮詢委員會必須透明、公開地運作。這兩項特質是國家檔案館工作的核心。",
        ),
        (
            "She noted there were three other advisory committees at NARA, and that advisory committees have a long history in the U.S.",
            "她指出，NARA 另有三個諮詢委員會，而且這類委員會在美國已有悠久歷史。",
        ),
        // NASA aeronautics and space report, FY 2024.
        (
            "On February 15, 2024, Intuitive Machines’ Nova-C lander launched on a SpaceX Falcon 9 rocket from NASA’s Kennedy Space Center in Florida.",
            "2024 年 2 月 15 日，Intuitive Machines 的 Nova-C 著陸器搭乘 SpaceX 的 Falcon 9 火箭，從佛羅里達州 NASA 甘迺迪太空中心發射。",
        ),
        // Public federal land area and managing agency.
        (
            "The national monument includes 2.3 acres of federal land managed by the National Park Service.",
            "這座國家紀念區包含 2.3 英畝由國家公園管理局管理的聯邦土地。",
        ),
        // USGS Scientific Investigations Map 3486, Methods.
        (
            "Bethany New City Lake near Bethany, Mo. (lake 4; fig. 1; table 1), originally was surveyed on July 30, 2019; however, substantial positional errors were observed during postprocessing, so that lake was resurveyed on March 18, 2020.",
            "密蘇里州貝瑟尼附近的貝瑟尼新城湖（4 號湖；圖 1；表 1）的首次測量於 2019 年 7 月 30 日進行。後續處理時發現重大定位誤差，因此於 2020 年 3 月 18 日重新測量該湖。",
        ),
        // BLM Lower Bridge Way and 43rd Intersection decision.
        (
            "A temporary construction easement on approximately 0.5 acres of BLM-managed land for equipment staging and construction storage is also approved.",
            "另已核准一項臨時施工地役權，涵蓋約 0.5 英畝由美國土地管理局管理的土地，供設備集結和存放施工物資。",
        ),
    ];

    for (source, target) in sources {
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(auto.target_text, target);
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        assert_eq!(auto.sentences.len(), 1);
        assert!(auto.unknown.is_empty());
        assert_eq!(
            serde_json::to_value(auto).unwrap(),
            serde_json::to_value(explicit).unwrap(),
        );
    }
}

#[test]
fn conditions_and_reasons_keep_their_own_effects() {
    let glossary = TranslationGlossary::new();
    let sources = [
        // NARA, guide to inventorying and scheduling records.
        (
            "Many records have short-term administrative value because they duplicate or summarize information.",
            "許多紀錄只有短期的行政價值，因為這些紀錄會重複記載資訊，或提供資訊摘要。",
            1,
        ),
        // Public NWS advice and weather-office contact guidance.
        (
            "If a safety concern impacts your activity, it may be better to turn around.",
            "如果安全疑慮影響你的活動，折返可能比較好。",
            1,
        ),
        (
            "Because our e-mail is not checked daily, we cannot answer specific short-term forecast requests through e-mail.",
            "由於我們的電子郵件並非每天都有人查閱，我們無法透過電子郵件回覆特定的短期預報請求。",
            1,
        ),
        // USGS Circular 1299, printed page 5.
        (
            "Because few survey participants answered every question, the number of respondents to a question is typically less than 144; and because of the nested and contingent survey structure, not every respondent saw every question.",
            "因為只有少數受訪者回答了每一道題目，各題的作答人數通常不到 144 人。問卷又採用巢狀與條件式設計，因此並非每位受訪者都會看到每一道題目。",
            1,
        ),
        // NWS Technical Implementation Notice 01-17, Problem.
        (
            "THE SECOND AND SUBSEQUENT VERSIONS OF A PRODUCT TYPE /E.G. TORNADO WARNING/ TRANSMITTED WITHIN THAT SAME MINUTE DO NOT HAVE UNIQUE WMO HEADINGS WHICH CAN BE USED BY AN AUTOMATED DISSEMINATION SYSTEM TO DISTINGUISH ONE MESSAGE FROM THE OTHER. BECAUSE IT IS NOT UNIQUELY IDENTIFIED BY WMO HEADING... SOME NWS AND CUSTOMER DISSEMINATION SYSTEMS DO NOT TRANSMIT THE SECOND AND SUBSEQUENT MESSAGES BECAUSE THEY ARE FILTERED OUT AS DUPLICATE MESSAGES WITH IDENTICAL WMO HEADINGS.",
            "同一分鐘內傳送的同類產品（例如龍捲風警報），從第二個版本起就沒有可供自動傳播系統區分各則訊息的專屬 WMO 標頭。 這些訊息無法靠 WMO 標頭逐一識別。 因此，有些 NWS 和客戶端的傳播系統不會傳送第二則及後續訊息，因為這些訊息會被當成 WMO 標頭相同的重複訊息濾除。",
            3,
        ),
    ];

    for (source, target, count) in sources {
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(auto.target_text, target);
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        assert_eq!(auto.sentences.len(), count);
        assert!(auto.unknown.is_empty());
        assert_eq!(
            serde_json::to_value(auto).unwrap(),
            serde_json::to_value(explicit).unwrap(),
        );
    }
}

#[test]
fn linked_clauses_keep_authority_sequence_and_their_own_objects() {
    let glossary = TranslationGlossary::new();
    let sources = [
        // National Archives inventorying and scheduling guide.
        (
            "Although agencies recommend retention periods, only NARA determines and approves final disposition.",
            "雖然各機關會建議保存期限，但最終處置由 NARA 單獨決定並核准。",
        ),
        // NPS trip planning guide.
        (
            "If there is only you and the injured person, follow the steps above to help stabilize them and then go look for help.",
            "如果只有你和傷者，請依照上述步驟協助穩定傷者的狀況，接著再去找人幫忙。",
        ),
        // USGS Open-File Report 94-458.
        (
            "Although the methods and techniques described in this report are intended to meet the goals of the NAWQA program, they can be adapted for use in other programs of the USGS Water Resources Division, as well as by other Federal and State agencies.",
            "雖然本報告所述的方法和技術是為了達成 NAWQA 計畫的目標而設計，但可加以調整，供美國地質調查局水資源部門的其他計畫，以及其他聯邦和州級機關使用。",
        ),
        // U.S. Census Bureau EEO Tabulation FAQ.
        (
            "Use this advanced download format to display data that can be loaded into a database for further analysis.",
            "請使用這種進階下載格式，顯示可匯入資料庫供進一步分析的資料。",
        ),
        // National Weather Service Norman FAQ.
        (
            "If you cannot contact the NWS directly, you may contact your local law-enforcement agency and ask them to relay the report to the National Weather Service.",
            "如果你無法直接聯絡國家氣象局，可以聯絡當地的執法機關，請對方把通報轉交給國家氣象局。",
        ),
    ];

    for (source, target) in sources {
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(auto.target_text, target);
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        let [sentence] = auto.sentences.as_slice() else {
            panic!("expected one aligned sentence");
        };
        assert_eq!(
            sentence.source_span,
            Span {
                start_char: 0,
                end_char: source.chars().count(),
            }
        );
        assert_eq!(
            sentence.target_span,
            Span {
                start_char: 0,
                end_char: target.chars().count(),
            }
        );
        assert!(auto.unknown.is_empty());
        assert_eq!(
            serde_json::to_value(auto).unwrap(),
            serde_json::to_value(explicit).unwrap(),
        );
    }
}
