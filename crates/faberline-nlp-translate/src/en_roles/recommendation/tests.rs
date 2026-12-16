use super::*;

#[test]
fn source_proof_keeps_reasons_place_scope_and_equipment_choices() {
    let corpus: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/data/en_zh/locative_coverage_v1.json"
    ))
    .unwrap();
    let rows = corpus["cases"].as_array().unwrap();
    let index = rows
        .iter()
        .position(|case| case["id"] == "LOC-USFA-SLEEPING-PLACE-01")
        .unwrap();
    let example = &rows[index];
    let source = example["source_text"].as_str().unwrap();
    let spans = &example["source_spans"];
    let span = |role: &str| Span {
        start_char: spans[role]["start"].as_u64().unwrap() as usize,
        end_char: spans[role]["end"].as_u64().unwrap() as usize,
    };

    for label in ["reason_one", "reason_two"] {
        let source = part(source, span(label)).unwrap();
        let tokens = tokenize_bounded(source, 48).unwrap();
        assert!(
            reasons::prove(&tokens).is_some(),
            "{label} {:?}",
            tokens
                .iter()
                .map(|token| (
                    &token.lower,
                    token.lex.decided_upos,
                    &token.lex.upos_candidates,
                    &token.lex.lemma
                ))
                .collect::<Vec<_>>()
        );
    }
    let content = span("recommended_clause");
    let selection = part(source, content)
        .unwrap()
        .strip_prefix("that ")
        .unwrap();
    assert!(
        choices::prove(selection, content.start_char + 5).is_some(),
        "equipment"
    );
    let proof = analyze_english_recommendation(source).expect("complete recommendation proof");
    let [
        Reason::ComparativeAbility { span: left, .. },
        Reason::UncertainQuestion {
            span: right,
            question,
            ..
        },
    ] = proof.reasons
    else {
        panic!("two distinct reason types");
    };
    assert_eq!(left, span("reason_one"));
    assert_eq!(right, span("reason_two"));
    assert_eq!(
        part(source, question),
        Some("what type of fire might start in a home")
    );
    assert_eq!(proof.subject, span("matrix_subject"));
    assert_eq!(proof.predicate, span("matrix_predicate"));
    assert_eq!(proof.content, span("recommended_clause"));
    let equipment = proof.equipment;
    assert_eq!(equipment.location_head, span("location_head"));
    assert_eq!(equipment.relative, span("where_relative"));
    assert_eq!(equipment.relative_subject, span("relative_subject"));
    assert_eq!(equipment.relative_predicate, span("relative_predicate"));
    assert_eq!(equipment.options[0], span("option_a"));
    assert_eq!(equipment.options[1].start_char, span("option_b").start_char);
    assert_eq!(
        equipment.second_explanation.unwrap().end_char,
        span("option_b").end_char
    );
}
