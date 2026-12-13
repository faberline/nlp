//! Focus an elapsed duration when Japanese だけ follows its amount.

use super::{Atom, Document};
use crate::lock::SpanLockTable;

pub(super) fn normalize(
    _atoms: &mut Vec<Atom>,
    _doc: &Document,
    _chars: &[char],
    _locks: &SpanLockTable,
) {
}

#[cfg(test)]
mod tests {
    use crate::{Backend, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};

    fn translate(source: &str) -> String {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap()
        .target_text
    }

    #[test]
    fn only_after_elapsed_duration_limits_the_duration() {
        assert_eq!(
            translate("先生と三十分間だけ話しました。"),
            "跟老師只說了三十分鐘。"
        );
    }

    #[test]
    fn other_count_and_action_are_still_limited_by_duration_focus() {
        let one_hour = translate("鈴木さんと一時間だけ電話で話しました。");
        assert!(one_hour.contains("一個小時"), "{one_hour}");
        assert!(one_hour.contains("只"), "{one_hour}");
    }

    #[test]
    fn ordinary_duration_stays_unfocused() {
        let plain = translate("先生と三十分間話しました。");
        assert_eq!(plain, "跟老師說了三十分鐘。");
    }

    #[test]
    fn partner_only_focus_does_not_become_duration_focus() {
        for source in ["先生だけと話しました。", "先生とだけ話しました。"] {
            let partner_focus = translate(source);
            assert!(partner_focus.contains("老師"), "{source}: {partner_focus}");
            assert!(partner_focus.contains("只"), "{source}: {partner_focus}");
            assert!(!partner_focus.contains("分鐘"), "{source}: {partner_focus}");
        }
    }

    #[test]
    fn degree_and_emphatic_particles_keep_their_scope() {
        let degree = translate("十分に話しました。");
        assert!(!degree.contains("分鐘"), "{degree}");

        let emphatic = translate("先生と十分間も話しました。");
        assert!(emphatic.contains("也"), "{emphatic}");
        assert!(!emphatic.contains("只"), "{emphatic}");
    }
}
