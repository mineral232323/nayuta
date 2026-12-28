//! End-to-end checks of the `Session` state machine against a scripted converter.

use std::collections::HashMap;
use std::sync::Mutex;

use nayuta_engine::{
    Converter, DecodeHints, EnglishWordList, PinnedSpan, Segment as EngineSegment, SoftReadingAlt,
};
use nayuta_proto::{
    EngineStatus, InputAction, InputMode, KeyCode, KeyEvent, Modifiers, PreeditStyle, SoftKeyAlt,
    UiUpdate,
};
use nayuta_session::{AutoEnglishMode, RomajiState, Session, SessionState};

/// (context, reading, candidates, chosen) recorded by every `learn` call.
type Learned = (String, String, Vec<String>, usize);
/// (left context, right context, reading, candidates, chosen, touched) recorded by every
/// `learn_with_right_context` call.
type LearnedWithRight = (String, String, String, Vec<String>, usize, bool);
/// (character length, candidate surfaces, ambiguous, ambiguity_score) for a scripted segment.
type ScoredSegmentSpec = (usize, Vec<String>, bool, f32);
/// (character length, candidate surfaces, matched_reading) for a scripted segment.
type MatchedSegmentSpec = (usize, Vec<String>, Option<String>);

/// Converter whose segmentations and candidates are scripted per reading.
#[derive(Debug, Default)]
struct MockConverter {
    /// reading → (segment character lengths, candidates, ambiguous)
    segmentations: HashMap<String, Vec<(usize, Vec<String>, bool)>>,
    /// reading → (segment character lengths, candidates, ambiguous, ambiguity_score)
    scored_segmentations: HashMap<String, Vec<ScoredSegmentSpec>>,
    /// reading → candidate surfaces
    candidates: HashMap<String, Vec<String>>,
    /// reading → whole-sentence candidates
    sentences: HashMap<String, Vec<String>>,
    english_words: Mutex<Option<EnglishWordList>>,
    learned: Mutex<Vec<Learned>>,
    remembered: Mutex<Vec<(String, String)>>,
    /// Right contexts the session passed to the converter, in call order.
    right_contexts: Mutex<Vec<String>>,
    /// Left contexts (cursor-before text plus the fixed prefix surfaces) in call order.
    left_contexts: Mutex<Vec<String>>,
    /// 前後文脈つきの学習呼び出し（`learn_with_right_context`）。
    learned_with_right: Mutex<Vec<LearnedWithRight>>,
    /// `segments_with_hints` が受け取ったヒント（ピン留めスパン, ソフト代替読み）の記録。
    received_hints: Mutex<Vec<(Vec<PinnedSpan>, Vec<SoftReadingAlt>)>>,
    /// ピン留めありの `segments_with_hints` だけに返すセグメント列（reading → spec）。
    pinned_segmentations: HashMap<String, Vec<ScoredSegmentSpec>>,
    /// ソフト代替読みありの `segments_with_hints` だけに返すセグメント列（reading → spec）。
    soft_alt_segmentations: HashMap<String, Vec<MatchedSegmentSpec>>,
}

impl MockConverter {
    fn with_segments(reading: &str, spec: Vec<(usize, Vec<String>, bool)>) -> Self {
        let mut mock = MockConverter::default();
        mock.segmentations.insert(reading.to_string(), spec);
        mock
    }

    fn with_scored_segments(reading: &str, spec: Vec<ScoredSegmentSpec>) -> Self {
        let mut mock = MockConverter::default();
        mock.scored_segmentations.insert(reading.to_string(), spec);
        mock
    }

    fn with_english(words: &[&str]) -> Self {
        MockConverter {
            english_words: Mutex::new(Some(EnglishWordList::from_words(words))),
            ..MockConverter::default()
        }
    }

    fn learned(&self) -> Vec<Learned> {
        self.learned.lock().unwrap().clone()
    }

    fn remembered(&self) -> Vec<(String, String)> {
        self.remembered.lock().unwrap().clone()
    }

    fn left_contexts(&self) -> Vec<String> {
        self.left_contexts.lock().unwrap().clone()
    }

    fn learned_with_right(&self) -> Vec<LearnedWithRight> {
        self.learned_with_right.lock().unwrap().clone()
    }

    fn received_hints(&self) -> Vec<(Vec<PinnedSpan>, Vec<SoftReadingAlt>)> {
        self.received_hints.lock().unwrap().clone()
    }

    fn build_scored(spec: &[ScoredSegmentSpec], chars_len: usize) -> Vec<EngineSegment> {
        let mut start = 0;
        let mut out = Vec::new();
        for (len, candidates, ambiguous, score) in spec {
            let end = (start + len).min(chars_len);
            out.push(EngineSegment {
                start,
                end,
                candidates: candidates.clone(),
                ambiguous: *ambiguous,
                ambiguity_score: *score,
                matched_reading: None,
            });
            start = end;
        }
        out
    }

    fn build_matched(spec: &[MatchedSegmentSpec], chars_len: usize) -> Vec<EngineSegment> {
        let mut start = 0;
        let mut out = Vec::new();
        for (len, candidates, matched_reading) in spec {
            let end = (start + len).min(chars_len);
            out.push(EngineSegment {
                start,
                end,
                candidates: candidates.clone(),
                ambiguous: false,
                ambiguity_score: f32::NEG_INFINITY,
                matched_reading: matched_reading.clone(),
            });
            start = end;
        }
        out
    }
}

impl Converter for MockConverter {
    fn convert_with_right_context(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
    ) -> Vec<String> {
        self.right_contexts
            .lock()
            .unwrap()
            .push(right_context.to_string());
        self.convert(reading, context)
    }

    fn segments_with_right_context(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
    ) -> Vec<EngineSegment> {
        self.right_contexts
            .lock()
            .unwrap()
            .push(right_context.to_string());
        self.left_contexts.lock().unwrap().push(context.to_string());
        self.segments(reading, context)
    }

    fn convert(&self, reading: &str, _context: &str) -> Vec<String> {
        self.sentences
            .get(reading)
            .cloned()
            .unwrap_or_else(|| vec![reading.to_string()])
    }

    fn segments_with_hints(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
        hints: &DecodeHints<'_>,
    ) -> Vec<EngineSegment> {
        self.received_hints
            .lock()
            .unwrap()
            .push((hints.pinned_spans.to_vec(), hints.soft_alts.to_vec()));
        let chars_len = reading.chars().count();
        if !hints.pinned_spans.is_empty() {
            if let Some(spec) = self.pinned_segmentations.get(reading) {
                return Self::build_scored(spec, chars_len);
            }
        }
        if !hints.soft_alts.is_empty() {
            if let Some(spec) = self.soft_alt_segmentations.get(reading) {
                return Self::build_matched(spec, chars_len);
            }
        }
        self.segments_with_right_context(reading, context, right_context)
    }

    fn segments(&self, reading: &str, _context: &str) -> Vec<EngineSegment> {
        let chars_len = reading.chars().count();
        if let Some(spec) = self.scored_segmentations.get(reading) {
            return Self::build_scored(spec, chars_len);
        }
        let Some(spec) = self.segmentations.get(reading) else {
            return vec![EngineSegment {
                start: 0,
                end: chars_len,
                candidates: self.candidates_for(reading),
                ambiguous: false,
                ambiguity_score: f32::NEG_INFINITY,
                matched_reading: None,
            }];
        };
        let mut start = 0;
        let mut out = Vec::new();
        for (len, candidates, ambiguous) in spec {
            let end = (start + len).min(chars_len);
            out.push(EngineSegment {
                start,
                end,
                candidates: candidates.clone(),
                ambiguous: *ambiguous,
                ambiguity_score: if *ambiguous { 1.0 } else { f32::NEG_INFINITY },
                matched_reading: None,
            });
            start = end;
        }
        out
    }

    fn candidates_for(&self, reading: &str) -> Vec<String> {
        self.candidates
            .get(reading)
            .cloned()
            .unwrap_or_else(|| vec![reading.to_string()])
    }

    fn learn_with_right_context(
        &self,
        context: &str,
        right_context: &str,
        reading: &str,
        candidates: &[String],
        chosen: usize,
        touched: bool,
    ) {
        self.learned_with_right.lock().unwrap().push((
            context.to_string(),
            right_context.to_string(),
            reading.to_string(),
            candidates.to_vec(),
            chosen,
            touched,
        ));
        self.learn(context, reading, candidates, chosen);
    }

    fn learn(&self, context: &str, reading: &str, candidates: &[String], chosen: usize) {
        self.learned.lock().unwrap().push((
            context.to_string(),
            reading.to_string(),
            candidates.to_vec(),
            chosen,
        ));
    }

    fn english_word(&self, word: &str) -> Option<String> {
        self.english_words
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|list| list.lookup(word))
            .map(str::to_string)
    }

    fn has_english_prefix(&self, prefix: &str) -> bool {
        self.english_words
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|list| list.has_prefix(prefix))
    }

    fn remember_user_entry(&self, reading: &str, surface: &str) {
        self.remembered
            .lock()
            .unwrap()
            .push((reading.to_string(), surface.to_string()));
    }

    fn suggest_english_words(&self, prefix: &str, limit: usize) -> Vec<String> {
        self.english_words
            .lock()
            .unwrap()
            .as_ref()
            .map(|list| list.suggest(prefix, limit))
            .unwrap_or_default()
    }

    fn record_accepted_english(&self, word: &str) {
        if let Some(list) = self.english_words.lock().unwrap().as_mut() {
            list.record_accepted(word);
        }
    }
}

const READY: EngineStatus = EngineStatus::Ready;

fn session() -> Session {
    // 既定の `online_learning` は設定側でオフなので、状態機械のテストでは明示的に有効化する。
    let mut session = Session::with_live_delay_ms(500);
    session.set_online_learning(true);
    session
}

fn send(
    session: &mut Session,
    key: KeyEvent,
    converter: &MockConverter,
    status: EngineStatus,
) -> UiUpdate {
    session.process_key(&key, Some(""), None, converter, status)
}

fn send_action(
    session: &mut Session,
    action: InputAction,
    converter: &MockConverter,
) -> UiUpdate {
    session.process_action(&action, Some(""), None, converter, READY)
}

fn send_with_shift(
    session: &mut Session,
    key: KeyCode,
    shift: bool,
    converter: &MockConverter,
) -> UiUpdate {
    let event = KeyEvent {
        code: key,
        modifiers: Modifiers {
            shift,
            ..Modifiers::none()
        },
    };
    send(session, event, converter, READY)
}

fn type_text(
    session: &mut Session,
    text: &str,
    converter: &MockConverter,
    status: EngineStatus,
) -> UiUpdate {
    let mut last = UiUpdate::passthrough();
    for c in text.chars() {
        last = send(session, KeyEvent::ch(c), converter, status);
    }
    last
}

fn span_texts(update: &UiUpdate) -> Vec<String> {
    update.preedit.iter().map(|span| span.text.clone()).collect()
}

#[test]
fn typing_composes_the_reading_and_arms_the_live_timer() {
    let converter = MockConverter::default();
    let mut session = session();

    let update = type_text(&mut session, "kyou", &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "きょう");
    assert_eq!(span_texts(&update), vec!["きょう"]);
    assert_eq!(update.preedit[0].style, PreeditStyle::Underline);
    assert_eq!(update.live_convert_after_ms, Some(500));
    assert!(update.handled);

    // An incomplete romaji syllable must not arm the timer.
    let update = send(&mut session, KeyEvent::ch('k'), &converter, READY);
    assert_eq!(span_texts(&update), vec!["きょうk"]);
    assert_eq!(update.live_convert_after_ms, None);
}

#[test]
fn a_zero_live_delay_disables_the_timer() {
    let converter = MockConverter::default();
    let mut session = Session::with_live_delay_ms(0);
    let update = type_text(&mut session, "kyou", &converter, READY);
    assert_eq!(update.live_convert_after_ms, None);
}

#[test]
fn live_conversion_then_typing_through_returns_to_composing() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string(), "京".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);

    let update = session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);
    assert_eq!(span_texts(&update), vec!["今日"]);
    assert!(update.candidates.is_none());
    assert_eq!(update.live_convert_after_ms, None);
    assert!(update.commit_text.is_none());

    // Typing through must not commit: it returns to Composing and appends the new character.
    let update = send(&mut session, KeyEvent::ch('h'), &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "きょう");
    assert!(update.commit_text.is_none());
    assert_eq!(span_texts(&update), vec!["きょうh"]);
    assert_eq!(update.live_convert_after_ms, None);
    assert!(update.handled);
}

#[test]
fn the_right_context_reaches_the_converter() {
    let converter =
        MockConverter::with_segments("きょう", vec![(3, vec!["今日".to_string()], false)]);
    let mut session = session();
    for c in "kyou".chars() {
        session.process_key(&KeyEvent::ch(c), Some(""), Some("です。"), &converter, READY);
    }
    assert_eq!(session.right_context(), "です。");

    session.trigger_live_convert(Some(""), Some("です。"), &converter, READY);
    assert_eq!(converter.right_contexts.lock().unwrap().last().unwrap(), "です。");

    // A request without a right context clears it again (the session is already live-converted,
    // so this only refreshes the stored context).
    let calls = converter.right_contexts.lock().unwrap().len();
    session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.right_context(), "");
    assert_eq!(converter.right_contexts.lock().unwrap().len(), calls);
}

#[test]
fn live_conversion_stays_composing_when_nothing_changed() {
    let converter = MockConverter::with_segments("あ", vec![(1, vec!["あ".to_string()], false)]);
    let mut session = session();
    type_text(&mut session, "a", &converter, READY);
    let update = session.trigger_live_convert(None, None, &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(span_texts(&update), vec!["あ"]);
    assert_eq!(update.live_convert_after_ms, None);
}

#[test]
fn live_conversion_waits_while_the_engine_loads() {
    let converter = MockConverter::default();
    let mut session = session();
    type_text(&mut session, "kyou", &converter, EngineStatus::Loading);
    let update = session.trigger_live_convert(Some(""), None, &converter, EngineStatus::Loading);
    assert_eq!(session.state(), SessionState::Composing);
    assert!(update.aux_text.is_some());
    assert_eq!(update.live_convert_after_ms, None);
}

#[test]
fn space_enters_segment_conversion_and_enter_commits_and_learns() {
    let converter = MockConverter::with_segments(
        "きょうは",
        vec![
            (3, vec!["今日".to_string(), "京".to_string()], false),
            (1, vec!["は".to_string(), "葉".to_string()], false),
        ],
    );
    let mut session = session();
    type_text(&mut session, "kyouha", &converter, READY);

    let update = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 0);
    assert_eq!(span_texts(&update), vec!["今日", "は"]);
    assert_eq!(update.preedit[0].style, PreeditStyle::Selected);
    assert_eq!(update.preedit[1].style, PreeditStyle::Underline);
    let candidates = update.candidates.expect("candidate window");
    assert_eq!(candidates.cursor, 0);
    assert_eq!(candidates.page_size, 9);
    assert_eq!(candidates.items.len(), 2);

    // Space cycles the candidate of the focused segment.
    let update = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(update.candidates.as_ref().unwrap().cursor, 1);
    assert_eq!(span_texts(&update), vec!["京", "は"]);

    // Focus moves to the second segment.
    send(&mut session, KeyEvent::plain(KeyCode::Right), &converter, READY);
    assert_eq!(session.focused_segment(), 1);

    let update = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("京は"));
    assert_eq!(session.state(), SessionState::Idle);
    assert!(update.preedit.is_empty());
    assert!(update.candidates.is_none());

    let learned = converter.learned();
    assert_eq!(learned.len(), 2);
    assert_eq!(learned[0].1, "きょう");
    assert_eq!(learned[0].3, 1);
    assert_eq!(learned[1].1, "は");
    assert_eq!(learned[1].3, 0);
}

#[test]
fn shift_space_steps_back_through_candidates() {
    let converter = MockConverter::with_segments(
        "きょうは",
        vec![
            (3, vec!["今日".to_string(), "京".to_string()], false),
            (1, vec!["は".to_string(), "葉".to_string()], false),
        ],
    );
    let mut session = session();
    type_text(&mut session, "kyouha", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);

    // Space moves forward ...
    let update = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(update.candidates.as_ref().unwrap().cursor, 1);
    assert_eq!(span_texts(&update), vec!["京", "は"]);

    // ... and Shift + Space moves back without leaving segment conversion.
    let update = send_with_shift(&mut session, KeyCode::Space, true, &converter);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 0);
    assert_eq!(update.candidates.as_ref().unwrap().cursor, 0);
    assert_eq!(span_texts(&update), vec!["今日", "は"]);

    // Wrapping backwards from the first candidate lands on the last one, like Up.
    let update = send_with_shift(&mut session, KeyCode::Space, true, &converter);
    assert_eq!(update.candidates.as_ref().unwrap().cursor, 1);
    assert_eq!(span_texts(&update), vec!["京", "は"]);
}

#[test]
fn shift_arrows_resize_the_focused_segment() {
    let mut converter = MockConverter::with_segments(
        "きょうは",
        vec![
            (2, vec!["今日".to_string()], false),
            (2, vec!["歯".to_string()], false),
        ],
    );
    // Re-queried spans after the resize.
    converter
        .candidates
        .insert("きょう".to_string(), vec!["今日".to_string(), "京".to_string()]);
    converter
        .candidates
        .insert("よう".to_string(), vec!["用".to_string()]);
    converter
        .candidates
        .insert("う".to_string(), vec!["う".to_string()]);

    let mut session = session();
    type_text(&mut session, "kyouha", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.segments().len(), 2);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 2));

    // Extend: 今日 gets one more character from the next segment.
    send_with_shift(&mut session, KeyCode::Right, true, &converter);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 3));
    assert_eq!((session.segments()[1].start, session.segments()[1].end), (3, 4));
    assert_eq!(
        session.segments()[0].candidates,
        vec!["今日".to_string(), "京".to_string()]
    );

    // Extend past the end of the reading: the next segment disappears.
    send_with_shift(&mut session, KeyCode::Right, true, &converter);
    assert_eq!(session.segments().len(), 1);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 4));

    // Shrink: the dropped character becomes a new segment of its own.
    send_with_shift(&mut session, KeyCode::Left, true, &converter);
    assert_eq!(session.segments().len(), 2);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 3));
    assert_eq!((session.segments()[1].start, session.segments()[1].end), (3, 4));

    // Shrinking back gives the character to the following segment.
    send_with_shift(&mut session, KeyCode::Left, true, &converter);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 2));
    assert_eq!((session.segments()[1].start, session.segments()[1].end), (2, 4));
    assert_eq!(session.segments().len(), 2);
}

#[test]
fn tab_jumps_between_ambiguous_segments() {
    let converter = MockConverter::with_segments(
        "きょうはい",
        vec![
            (2, vec!["今日".to_string()], false),
            (2, vec!["歯".to_string(), "葉".to_string()], true),
            (1, vec!["い".to_string()], false),
        ],
    );
    let mut session = session();
    session.set_ambiguous_focus(false);
    type_text(&mut session, "kyouhai", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.focused_segment(), 0);

    send_with_shift(&mut session, KeyCode::Tab, false, &converter);
    assert_eq!(session.focused_segment(), 1, "Tab jumps to the ambiguous word");

    // No further ambiguous segment: falls back to the next segment.
    send_with_shift(&mut session, KeyCode::Tab, false, &converter);
    assert_eq!(session.focused_segment(), 2);

    // Shift+Tab finds the ambiguous segment again.
    send_with_shift(&mut session, KeyCode::Tab, true, &converter);
    assert_eq!(session.focused_segment(), 1);
}

#[test]
fn tab_from_live_conversion_focuses_the_first_ambiguous_segment() {
    let converter = MockConverter::with_segments(
        "きょうは",
        vec![
            (3, vec!["今日".to_string()], false),
            (1, vec!["は".to_string()], true),
        ],
    );
    let mut session = session();
    type_text(&mut session, "kyouha", &converter, READY);
    session.trigger_live_convert(None, None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);

    let update = send_with_shift(&mut session, KeyCode::Tab, false, &converter);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 1);
    assert_eq!(update.preedit[1].style, PreeditStyle::Selected);
    assert_eq!(update.preedit[0].style, PreeditStyle::Underline);
}

#[test]
fn digit_selects_a_candidate_and_commits_a_single_segment() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string(), "京".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);

    let update = send(&mut session, KeyEvent::ch('2'), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("京"));
    assert_eq!(session.state(), SessionState::Idle);
    let learned = converter.learned();
    assert_eq!(learned.len(), 1);
    assert_eq!(learned[0].2, vec!["今日".to_string(), "京".to_string()]);
    assert_eq!(learned[0].3, 1);
}

#[test]
fn direct_candidate_selection_commits_the_whole_sentence() {
    let mut converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string(), "京".to_string()], false)],
    );
    converter.sentences.insert(
        "きょう".to_string(),
        vec!["今日".to_string(), "京".to_string()],
    );

    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    let update = session.select_candidate(1, Some(""), None, &converter);
    assert_eq!(update.commit_text.as_deref(), Some("京"));
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(converter.learned().len(), 1);
}

#[test]
fn typing_in_segment_mode_commits_and_starts_a_new_composition() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);

    let update = send(&mut session, KeyEvent::ch('a'), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("今日"));
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "あ");
    assert_eq!(span_texts(&update), vec!["あ"]);
    assert_eq!(update.live_convert_after_ms, Some(500));
    assert_eq!(converter.learned().len(), 1);
}

#[test]
fn escape_and_backspace_leave_segment_mode_without_committing() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);

    let update = send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "きょう");
    assert_eq!(span_texts(&update), vec!["きょう"]);
    assert!(update.commit_text.is_none());
    assert!(update.candidates.is_none());
    assert!(converter.learned().is_empty());
}

#[test]
fn enter_commits_the_raw_reading_without_learning() {
    let converter = MockConverter::default();
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("きょう"));
    assert_eq!(session.state(), SessionState::Idle);
    assert!(converter.learned().is_empty());
}

#[test]
fn f6_and_f7_commit_hiragana_and_katakana() {
    let converter = MockConverter::default();
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::F7), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("キョウ"));
    assert_eq!(session.state(), SessionState::Idle);

    type_text(&mut session, "kyou", &converter, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::F6), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("きょう"));
}

#[test]
fn backspace_deletes_romaji_first_then_reading() {
    let converter = MockConverter::default();
    let mut session = session();
    type_text(&mut session, "kyo", &converter, READY);
    // "ky" + "o" already produced きょ.
    assert_eq!(session.reading(), "きょ");

    let update = send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    assert_eq!(session.reading(), "き");
    assert_eq!(span_texts(&update), vec!["き"]);

    send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(session.reading(), "");

    // Backspace with nothing to delete is passed to the application.
    let update = send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    assert!(!update.handled);
}

#[test]
fn focus_out_and_reset_clear_the_input() {
    let converter = MockConverter::default();

    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    let update = session.focus_out();
    assert!(update.handled);
    assert!(update.preedit.is_empty());
    assert!(update.candidates.is_none());
    assert_eq!(update.live_convert_after_ms, None);
    assert_eq!(session.state(), SessionState::Idle);

    let mut session = self::session();
    type_text(&mut session, "kyou", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    let update = session.reset();
    assert!(update.preedit.is_empty());
    assert!(update.candidates.is_none());
    assert_eq!(session.state(), SessionState::Idle);
}

#[test]
fn command_modifiers_pass_through() {
    let converter = MockConverter::default();
    let mut session = session();

    let ctrl_k = KeyEvent {
        code: KeyCode::Char('k'),
        modifiers: Modifiers {
            ctrl: true,
            ..Modifiers::none()
        },
    };
    let update = send(&mut session, ctrl_k.clone(), &converter, READY);
    assert!(!update.handled);
    assert_eq!(session.state(), SessionState::Idle);

    type_text(&mut session, "kyou", &converter, READY);
    let update = send(&mut session, ctrl_k, &converter, READY);
    assert!(!update.handled);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(span_texts(&update), vec!["きょう"]);
}

#[test]
fn idle_state_passes_digits_and_navigation_through() {
    let converter = MockConverter::default();
    let mut session = session();
    for key in [
        KeyCode::Char('1'),
        KeyCode::Space,
        KeyCode::Enter,
        KeyCode::Backspace,
        KeyCode::Left,
        KeyCode::F7,
    ] {
        let update = send(&mut session, KeyEvent::plain(key.clone()), &converter, READY);
        assert!(!update.handled, "{key:?} should pass through");
        assert!(update.preedit.is_empty());
    }
    assert_eq!(session.state(), SessionState::Idle);
}

#[test]
fn shift_letter_enters_temporary_latin_mode_and_returns_to_japanese() {
    let converter = MockConverter::default();
    let mut session = session();

    // Shift+R enters LatinComposing without arming the live-conversion timer.
    let update = send_with_shift(&mut session, KeyCode::Char('R'), true, &converter);
    assert_eq!(session.state(), SessionState::LatinComposing);
    assert_eq!(span_texts(&update), vec!["R"]);
    assert_eq!(update.live_convert_after_ms, None);
    assert!(update.handled);

    // Subsequent lowercase, uppercase, digits, and symbols stay verbatim ASCII.
    for (ch, shift) in [
        ('u', false),
        ('s', false),
        ('t', false),
        ('-', false),
        ('1', false),
        ('.', false),
        ('0', false),
    ] {
        let u = send_with_shift(&mut session, KeyCode::Char(ch), shift, &converter);
        assert!(u.handled);
        assert_eq!(u.live_convert_after_ms, None);
    }
    assert_eq!(session.reading(), "Rust-1.0");

    // Enter commits verbatim and returns to Japanese mode.
    let commit = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(commit.commit_text.as_deref(), Some("Rust-1.0"));
    assert_eq!(session.state(), SessionState::Idle);

    // Next lowercase key is Japanese romaji again.
    let next = send(&mut session, KeyEvent::ch('a'), &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(span_texts(&next), vec!["あ"]);
}

#[test]
fn latin_mode_space_commits_with_trailing_space_and_f9_commits_fullwidth() {
    let converter = MockConverter::default();
    let mut session = session();

    send_with_shift(&mut session, KeyCode::Char('G'), true, &converter);
    for (ch, shift) in [
        ('i', false),
        ('t', false),
        ('H', true),
        ('u', false),
        ('b', false),
    ] {
        send_with_shift(&mut session, KeyCode::Char(ch), shift, &converter);
    }
    let update = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("GitHub "));
    assert_eq!(session.state(), SessionState::Idle);

    // Backspace & F9 fullwidth conversion.
    send_with_shift(&mut session, KeyCode::Char('A'), true, &converter);
    send(&mut session, KeyEvent::ch('b'), &converter, READY);
    send(&mut session, KeyEvent::ch('c'), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    let fw = send(&mut session, KeyEvent::plain(KeyCode::F9), &converter, READY);
    assert_eq!(fw.commit_text.as_deref(), Some("Ａｂ"));
    assert_eq!(session.state(), SessionState::Idle);
}

#[test]
fn shift_letter_mid_japanese_commits_japanese_and_starts_latin() {
    let converter = MockConverter::with_segments(
        "きょうは",
        vec![
            (3, vec!["今日".to_string(), "京".to_string()], false),
            (4, vec!["は".to_string()], false),
        ],
    );
    let mut session = session();

    // Case 1: during Composing
    type_text(&mut session, "kyouha", &converter, READY);
    let u = send_with_shift(&mut session, KeyCode::Char('R'), true, &converter);
    assert_eq!(u.commit_text.as_deref(), Some("きょうは"));
    assert_eq!(span_texts(&u), vec!["R"]);
    assert_eq!(session.state(), SessionState::LatinComposing);
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // Case 2: during LiveConverted (commits converted Japanese + learns)
    type_text(&mut session, "kyouha", &converter, READY);
    session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);
    let u = send_with_shift(&mut session, KeyCode::Char('R'), true, &converter);
    assert_eq!(u.commit_text.as_deref(), Some("今日は"));
    assert_eq!(span_texts(&u), vec!["R"]);
    assert_eq!(session.state(), SessionState::LatinComposing);
    assert!(!converter.learned.lock().unwrap().is_empty());
}

#[test]
fn romaji_state_is_reachable_through_the_session() {
    let converter = MockConverter::default();
    let mut session = session();
    type_text(&mut session, "n", &converter, READY);
    assert_eq!(session.pending_romaji(), "n");
    let state = RomajiState::new();
    assert!(state.is_empty());
}

#[test]
fn enter_commits_pending_romaji_instead_of_dropping_it() {
    let converter = MockConverter::default();
    let mut session = session();
    type_text(&mut session, "kyouk", &converter, READY);
    assert_eq!(session.reading(), "きょう");
    assert_eq!(session.pending_romaji(), "k");

    let update = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("きょうk"));
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(session.pending_romaji(), "");

    // A trailing "n" still becomes ん.
    let mut session = self::session();
    type_text(&mut session, "kyoun", &converter, READY);
    assert_eq!(session.pending_romaji(), "n");
    let update = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("きょうん"));
}

#[test]
fn space_with_pending_romaji_stays_composing() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyouk", &converter, READY);
    assert_eq!(session.pending_romaji(), "k");

    let update = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.state(), SessionState::Composing, "cannot convert a partial syllable");
    assert_eq!(session.pending_romaji(), "k", "the pending syllable must not be stranded");
    assert_eq!(span_texts(&update), vec!["きょうk"]);
    assert!(update.candidates.is_none());
    assert_eq!(update.live_convert_after_ms, None);
    assert!(update.handled);
    assert!(converter.learned().is_empty());

    // Finishing the syllable makes Space convert as usual.
    let update = type_text(&mut session, "a", &converter, READY);
    assert_eq!(session.reading(), "きょうか");
    assert_eq!(update.live_convert_after_ms, Some(500));
    let update = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert!(update.candidates.is_some());
}

#[test]
fn f6_and_f7_commit_pending_romaji_too() {
    let converter = MockConverter::default();
    let mut session = session();
    type_text(&mut session, "kyouk", &converter, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::F6), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("きょうk"));

    type_text(&mut session, "kyouk", &converter, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::F7), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("キョウk"));
}

/// Ten candidates: selections at index 8+ are outside the model's 8-candidate window.
fn wide_candidates() -> Vec<String> {
    (0..10).map(|index| format!("候補{index}")).collect()
}

#[test]
fn selections_beyond_the_old_model_window_are_learned() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, wide_candidates(), false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);

    // "9" selects index 8. 旧 v1 の 8 件窓は廃止したので、そのまま 8 番として学習する。
    let update = send(&mut session, KeyEvent::ch('9'), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("候補8"));
    let learned = converter.learned();
    assert_eq!(learned.len(), 1);
    assert_eq!(learned[0].3, 8, "the chosen index is not clamped");
    assert_eq!(
        learned[0].2.len(),
        wide_candidates().len(),
        "the whole candidate list is passed to the learner"
    );

    // Index 7 も同じく学習される。
    let mut session = self::session();
    type_text(&mut session, "kyou", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    let update = send(&mut session, KeyEvent::ch('8'), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("候補7"));
    let learned = converter.learned();
    assert_eq!(learned.len(), 2);
    assert_eq!(learned[1].3, 7);
}

#[test]
fn direct_selection_beyond_the_old_model_window_learns() {
    let mut converter = MockConverter::with_segments(
        "きょう",
        vec![(3, wide_candidates(), false)],
    );
    converter
        .sentences
        .insert("きょう".to_string(), wide_candidates());
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);

    let update = session.select_candidate(8, Some(""), None, &converter);
    assert_eq!(update.commit_text.as_deref(), Some("候補8"));
    assert_eq!(session.state(), SessionState::Idle);
    let learned = converter.learned();
    assert_eq!(learned.len(), 1);
    assert_eq!(learned[0].3, 8);

    let mut session = self::session();
    type_text(&mut session, "kyou", &converter, READY);
    let update = session.select_candidate(2, Some(""), None, &converter);
    assert_eq!(update.commit_text.as_deref(), Some("候補2"));
    let learned = converter.learned();
    assert_eq!(learned.len(), 2);
    assert_eq!(learned[1].3, 2);
}

#[test]
fn segment_learning_uses_the_running_sentence_context() {
    let converter = MockConverter::with_segments(
        "きょうは",
        vec![
            (3, vec!["今日".to_string()], false),
            (1, vec!["は".to_string()], false),
        ],
    );
    let mut session = session();
    type_text(&mut session, "kyouha", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);

    let event = KeyEvent::plain(KeyCode::Enter);
    let update = session.process_key(&event, Some("前"), None, &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("今日は"));

    let learned = converter.learned();
    assert_eq!(learned.len(), 2);
    assert_eq!(learned[0].0, "前", "first segment uses the surrounding context");
    assert_eq!(
        learned[1].0, "前今日",
        "later segments see the confirmed prefix of the same sentence"
    );
}

#[test]
fn auto_english_switches_to_latin_on_romaji_break_and_prefix_match() {
    let converter = MockConverter::with_english(&["cmake", "rust", "rustup", "hello", "hit", "kit"]);
    let mut session = Session::with_options(500, AutoEnglishMode::Auto);

    // "cma" breaks romaji ('c' leaks) and matches prefix "cmake" → immediate LatinComposing.
    let u = type_text(&mut session, "cmake", &converter, READY);
    assert_eq!(session.state(), SessionState::LatinComposing);
    assert_eq!(span_texts(&u), vec!["cmake"]);
    let commit = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(commit.commit_text.as_deref(), Some("cmake"));
    assert_eq!(session.state(), SessionState::Idle);

    // "rust" breaks on 's'+'t' → switches immediately, continuing "up" yields "rustup".
    let u = type_text(&mut session, "rustup", &converter, READY);
    assert_eq!(session.state(), SessionState::LatinComposing);
    assert_eq!(span_texts(&u), vec!["rustup"]);
    let commit = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(commit.commit_text.as_deref(), Some("rustup "));
    assert_eq!(session.state(), SessionState::Idle);

    // Japanese words whose prefixes are English ("hito" starts with "hit", "kitte" starts with
    // "kit") must NEVER auto-switch because romaji did not break!
    type_text(&mut session, "hito", &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "ひと");
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    type_text(&mut session, "kitte", &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "きって");
}

#[test]
fn auto_english_promotes_pending_consonant_word_on_space_and_respects_mode() {
    let mut converter = MockConverter::with_english(&["git", "Git", "cmake", "home"]);
    converter
        .candidates
        .insert("ほめ".to_string(), vec!["褒め".to_string()]);

    // "git" has pending 't' (could still become ぎたー), so typing stays Composing,
    // and pressing Space promotes it to English candidates.
    let mut session = Session::with_options(500, AutoEnglishMode::Auto);
    type_text(&mut session, "git", &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    let u = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(span_texts(&u), vec!["git"]);
    let commit = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(commit.commit_text.as_deref(), Some("git"));

    // Pure-hiragana 4-char word ("home" = ほめ) keeps Japanese top-1, adds "home" as candidate.
    type_text(&mut session, "home", &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    let u = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    let cands: Vec<String> = u
        .candidates
        .unwrap()
        .items
        .into_iter()
        .map(|i| i.surface)
        .collect();
    assert_eq!(cands[0], "褒め");
    assert!(cands.contains(&"home".to_string()));
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // Candidates mode keeps Composing on "cmake" and surfaces "cmake" first on Space.
    let mut cand_session = Session::with_options(500, AutoEnglishMode::Candidates);
    type_text(&mut cand_session, "cmake", &converter, READY);
    assert_eq!(cand_session.state(), SessionState::Composing);
    let u = send(&mut cand_session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(span_texts(&u), vec!["cmake"]);

    // Off mode never auto-switches and does not promote "git" on Space.
    let mut off_session = Session::with_options(500, AutoEnglishMode::Off);
    type_text(&mut off_session, "cmake", &converter, READY);
    assert_eq!(off_session.state(), SessionState::Composing);
    // F10 still commits raw ASCII verbatim.
    let f10 = send(&mut off_session, KeyEvent::plain(KeyCode::F10), &converter, READY);
    assert_eq!(f10.commit_text.as_deref(), Some("cmake"));
}

#[test]
fn auto_english_returns_to_japanese_when_kana_follows_word() {
    let converter = MockConverter::with_english(&[
        "rust", "rustup", "cmake", "git", "linux", "poke", "nayuta", "hit", "kit", "ten",
    ]);
    let mut session = Session::with_options(500, AutoEnglishMode::Auto);

    // "rustnobenkyouhou" → auto-switches to Latin on "rust", then commits "rust" on "no" and
    // resumes Japanese composing for "のべんきょうほう".
    let mut committed = Vec::new();
    for ch in "rustnobenkyouhou".chars() {
        let u = send(&mut session, KeyEvent::ch(ch), &converter, READY);
        if let Some(c) = u.commit_text {
            committed.push(c);
        }
    }
    assert_eq!(committed, vec!["rust"]);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "のべんきょうほう");
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // Pending-consonant words followed by a particle ("gitno", "linuxno") also split cleanly.
    for (input, expected_en, expected_ja) in [
        ("cmakede", "cmake", "で"),
        ("gitno", "git", "の"),
        ("linuxno", "linux", "の"),
        ("rusttte", "rust", "って"),
        ("rustkyou", "rust", "きょう"),
        ("rustaru", "rust", "ある"),
    ] {
        let mut commits = Vec::new();
        for ch in input.chars() {
            let u = send(&mut session, KeyEvent::ch(ch), &converter, READY);
            if let Some(c) = u.commit_text {
                commits.push(c);
            }
        }
        assert_eq!(commits, vec![expected_en], "input={input}");
        assert_eq!(session.state(), SessionState::Composing, "input={input}");
        assert_eq!(session.reading(), expected_ja, "input={input}");
        send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);
    }

    // Valid Japanese words starting with English prefixes still never switch to Latin.
    for (input, expected_ja) in [("gitaa", "ぎたあ"), ("tenki", "てんき"), ("kitte", "きって")] {
        type_text(&mut session, input, &converter, READY);
        assert_eq!(session.state(), SessionState::Composing, "input={input}");
        assert_eq!(session.reading(), expected_ja, "input={input}");
        send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);
    }
}

#[test]
fn auto_return_does_not_split_explicit_shift_latin_inflections_or_identifiers() {
    let converter = MockConverter::with_english(&["rust", "rustup", "poke", "nayuta"]);
    let mut session = Session::with_options(500, AutoEnglishMode::Auto);

    // Explicit Shift+Letter enters non-auto Latin mode: proper nouns like "Pokemon" never split.
    send_with_shift(&mut session, KeyCode::Char('P'), true, &converter);
    let mut commits = Vec::new();
    for ch in "okemon".chars() {
        let u = send(&mut session, KeyEvent::ch(ch), &converter, READY);
        if let Some(c) = u.commit_text {
            commits.push(c);
        }
    }
    assert!(commits.is_empty());
    assert_eq!(session.state(), SessionState::LatinComposing);
    assert_eq!(session.reading(), "Pokemon");
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // English continuations, inflections, and code identifiers stay in LatinComposing.
    for token in ["rustup", "rusted", "rusting", "rusty", "rust_no", "rust-no"] {
        let mut commits = Vec::new();
        for ch in token.chars() {
            let u = send(&mut session, KeyEvent::ch(ch), &converter, READY);
            if let Some(c) = u.commit_text {
                commits.push(c);
            }
        }
        assert!(commits.is_empty(), "token={token} should not split");
        assert_eq!(session.state(), SessionState::LatinComposing, "token={token}");
        assert_eq!(session.reading(), token, "token={token}");
        send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);
    }

    // Mid-word Shift switches off auto-return so CamelCase stays intact.
    type_text(&mut session, "rust", &converter, READY);
    assert_eq!(session.state(), SessionState::LatinComposing);
    send_with_shift(&mut session, KeyCode::Char('H'), true, &converter);
    type_text(&mut session, "ubno", &converter, READY);
    assert_eq!(session.state(), SessionState::LatinComposing);
    assert_eq!(session.reading(), "rustHubno");
}

#[test]
fn backspace_reabsorbs_leaked_romaji_consonant_for_continuation() {
    let converter = MockConverter::default();
    let mut session = session();

    // Exact repro: "taipk" -> Backspace -> "ingu" => "たいぴんぐ" (not "たいpいんぐ").
    type_text(&mut session, "taipk", &converter, READY);
    assert_eq!(session.reading(), "たいp");
    assert_eq!(session.pending_romaji(), "k");
    let u = send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    assert_eq!(span_texts(&u), vec!["たいp"]);
    assert_eq!(session.reading(), "たい");
    assert_eq!(session.pending_romaji(), "p");
    type_text(&mut session, "ingu", &converter, READY);
    assert_eq!(session.reading(), "たいぴんぐ");
    assert_eq!(session.pending_romaji(), "");
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // Multi-char leaked prefix ("taishk" -> Backspace -> "i" => "たいし").
    type_text(&mut session, "taishk", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    assert_eq!(session.reading(), "たい");
    assert_eq!(session.pending_romaji(), "sh");
    type_text(&mut session, "i", &converter, READY);
    assert_eq!(session.reading(), "たいし");
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // Non-prefix leaked char deleted from reading ("taipq" -> Backspace -> "ingu" => "たいぴんぐ").
    type_text(&mut session, "taipq", &converter, READY);
    assert_eq!(session.pending_romaji(), "");
    send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    assert_eq!(session.reading(), "たい");
    assert_eq!(session.pending_romaji(), "p");
    type_text(&mut session, "ingu", &converter, READY);
    assert_eq!(session.reading(), "たいぴんぐ");
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // Chained typos ("taipkz" -> 2x Backspace -> "ingu" => "たいぴんぐ").
    type_text(&mut session, "taipkz", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    type_text(&mut session, "ingu", &converter, READY);
    assert_eq!(session.reading(), "たいぴんぐ");
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // Deleting the sole pending consonant returns cleanly to Idle.
    type_text(&mut session, "p", &converter, READY);
    let u = send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    assert!(u.handled);
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(session.reading(), "");
    assert_eq!(session.pending_romaji(), "");
}

#[test]
fn escape_and_shift_enter_let_user_commit_hiragana_after_live_conversion() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string(), "きょう".to_string()], false)],
    );
    let mut session = session();

    // Esc cancels live conversion back to hiragana WITHOUT re-arming the live timer.
    type_text(&mut session, "kyou", &converter, READY);
    session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);
    let canceled = send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(span_texts(&canceled), vec!["きょう"]);
    assert_eq!(canceled.live_convert_after_ms, None);
    let commit = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(commit.commit_text.as_deref(), Some("きょう"));
    assert!(converter.learned().is_empty());

    // Muhenkan also cancels live conversion without re-arming the live timer.
    type_text(&mut session, "kyou", &converter, READY);
    session.trigger_live_convert(Some(""), None, &converter, READY);
    let muhenkan = send(&mut session, KeyEvent::plain(KeyCode::Muhenkan), &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(span_texts(&muhenkan), vec!["きょう"]);
    assert_eq!(muhenkan.live_convert_after_ms, None);
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // Shift+Enter commits hiragana in one keystroke even from LiveConverted.
    type_text(&mut session, "kyou", &converter, READY);
    session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);
    let direct = send_with_shift(&mut session, KeyCode::Enter, true, &converter);
    assert_eq!(direct.commit_text.as_deref(), Some("きょう"));
    assert_eq!(session.state(), SessionState::Idle);
    assert!(converter.learned().is_empty());
}

// ---------------------------------------------------------------- input mode

#[test]
fn alphanumeric_mode_passes_every_key_through() {
    let converter = MockConverter::default();
    let mut session = session();

    let switched = session.set_input_mode(InputMode::Alphanumeric);
    assert_eq!(session.input_mode(), InputMode::Alphanumeric);
    assert_eq!(switched.mode, Some(InputMode::Alphanumeric));
    assert!(switched.handled);
    assert!(switched.preedit.is_empty());

    // `k` would normally start か; in direct input it belongs to the application.
    let passed = send(&mut session, KeyEvent::ch('k'), &converter, READY);
    assert!(!passed.handled);
    assert!(passed.preedit.is_empty());
    assert!(passed.commit_text.is_none());
    assert_eq!(session.state(), SessionState::Idle);

    // Space and Enter are the application's too, and nothing is composed.
    assert!(!send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY).handled);
    assert_eq!(session.reading(), "");

    // Back to Japanese: typing composes again.
    let back = session.toggle_input_mode();
    assert_eq!(back.mode, Some(InputMode::Hiragana));
    let update = type_text(&mut session, "kyou", &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(span_texts(&update), vec!["きょう"]);
}

#[test]
fn switching_mode_mid_composition_commits_instead_of_dropping_the_preedit() {
    let converter = MockConverter::default();
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    assert_eq!(session.state(), SessionState::Composing);

    let switched = session.set_input_mode(InputMode::Alphanumeric);
    // MS-IME behaviour: the pending reading is committed, then the mode changes.
    assert_eq!(switched.commit_text.as_deref(), Some("きょう"));
    assert!(switched.preedit.is_empty());
    assert!(switched.handled);
    assert_eq!(switched.mode, Some(InputMode::Alphanumeric));
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(session.reading(), "");
}

#[test]
fn switching_to_the_current_mode_is_a_no_op() {
    let converter = MockConverter::default();
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);

    let same = session.set_input_mode(InputMode::Hiragana);
    // Nothing is committed and the preedit survives.
    assert!(same.commit_text.is_none());
    assert_eq!(span_texts(&same), vec!["きょう"]);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "きょう");
}

#[test]
fn toggling_from_idle_reports_the_new_mode_without_committing() {
    let mut session = session();
    let update = session.toggle_input_mode();
    assert_eq!(update.mode, Some(InputMode::Alphanumeric));
    assert!(update.commit_text.is_none());
    assert!(update.handled);

    let again = session.toggle_input_mode();
    assert_eq!(again.mode, Some(InputMode::Hiragana));
}

#[test]
fn space_focuses_the_first_ambiguous_segment_by_default() {
    let converter = MockConverter::with_segments(
        "きょうはい",
        vec![
            (2, vec!["今日".to_string()], false),
            (2, vec!["歯".to_string(), "葉".to_string()], true),
            (1, vec!["い".to_string()], false),
        ],
    );
    let mut session = session();
    assert!(session.ambiguous_focus());

    // Composing -> Space focuses segment 1 (ambiguous) and opens its candidates.
    type_text(&mut session, "kyouhai", &converter, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 1);
    assert_eq!(update.preedit[1].style, PreeditStyle::Selected);
    let cands = update.candidates.expect("candidates");
    assert_eq!(
        cands.items.iter().map(|i| i.surface.as_str()).collect::<Vec<_>>(),
        vec!["歯", "葉"]
    );
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &converter, READY);

    // LiveConverted -> Space / Down also focuses segment 1.
    type_text(&mut session, "kyouhai", &converter, READY);
    session.trigger_live_convert(None, None, &converter, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::Down), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 1);
    assert_eq!(update.preedit[1].style, PreeditStyle::Selected);

    // When no segment crosses the ambiguous flag, focus goes to the highest ambiguity_score.
    let scored = MockConverter::with_scored_segments(
        "きょうは",
        vec![
            (3, vec!["今日".to_string()], false, 0.05),
            (1, vec!["は".to_string(), "歯".to_string()], false, 0.22),
        ],
    );
    let mut session = self::session();
    type_text(&mut session, "kyouha", &scored, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::Space), &scored, READY);
    assert_eq!(session.focused_segment(), 1);
    assert_eq!(update.preedit[1].style, PreeditStyle::Selected);
}

#[test]
fn digit_selection_advances_across_ambiguous_segments_and_commits() {
    let converter = MockConverter::with_segments(
        "きょうはのひ",
        vec![
            (3, vec!["今日".to_string()], false),
            (1, vec!["歯".to_string(), "葉".to_string()], true),
            (1, vec!["の".to_string()], false),
            (1, vec!["日".to_string(), "火".to_string()], true),
        ],
    );
    let mut session = session();
    type_text(&mut session, "kyouhanohi", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.focused_segment(), 1);

    // Selecting candidate 2 on segment 1 skips non-ambiguous segment 2 and moves to 3.
    let mid = send(&mut session, KeyEvent::ch('2'), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 3);
    assert_eq!(mid.preedit[3].style, PreeditStyle::Selected);

    // Selecting candidate 1 on the last ambiguous segment commits the sentence.
    let done = send(&mut session, KeyEvent::ch('1'), &converter, READY);
    assert_eq!(done.commit_text.as_deref(), Some("今日葉の日"));
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(converter.learned().len(), 4);
}

#[test]
fn live_ambiguous_candidates_shows_candidates_only_when_ambiguous() {
    let confident = MockConverter::with_segments(
        "きょうは",
        vec![
            (3, vec!["今日".to_string()], false),
            (1, vec!["は".to_string()], false),
        ],
    );
    let mut session = session();
    session.set_live_ambiguous_candidates(true);
    type_text(&mut session, "kyouha", &confident, READY);
    let live = session.trigger_live_convert(Some(""), None, &confident, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);
    assert!(live.candidates.is_none());
    // Digits still commit normally when no live candidate window is shown.
    let digit_commit = send(&mut session, KeyEvent::ch('2'), &confident, READY);
    assert_eq!(digit_commit.commit_text.as_deref(), Some("今日は2"));

    // Now with an ambiguous segment: live conversion opens candidates on the ambiguous segment.
    let ambiguous = MockConverter::with_segments(
        "きょうは",
        vec![
            (3, vec!["今日".to_string()], false),
            (1, vec!["歯".to_string(), "葉".to_string()], true),
        ],
    );
    type_text(&mut session, "kyouha", &ambiguous, READY);
    let live = session.trigger_live_convert(Some(""), None, &ambiguous, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);
    assert_eq!(session.focused_segment(), 1);
    assert_eq!(live.preedit[0].style, PreeditStyle::Underline);
    assert_eq!(live.preedit[1].style, PreeditStyle::Selected);
    let cands = live.candidates.expect("live candidates for ambiguous segment");
    assert_eq!(cands.cursor, 0);
    assert_eq!(
        cands.items.iter().map(|i| i.surface.as_str()).collect::<Vec<_>>(),
        vec!["歯", "葉"]
    );

    // Continued typing returns to Composing and dismisses the live candidate window.
    let typed = send(&mut session, KeyEvent::ch('k'), &ambiguous, READY);
    assert_eq!(session.state(), SessionState::Composing);
    assert!(typed.candidates.is_none());
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &ambiguous, READY);

    // Down / Space immediately cycles to the next candidate since the list is already open.
    type_text(&mut session, "kyouha", &ambiguous, READY);
    session.trigger_live_convert(Some(""), None, &ambiguous, READY);
    let cycled = send(&mut session, KeyEvent::plain(KeyCode::Down), &ambiguous, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(cycled.candidates.as_ref().unwrap().cursor, 1);
    assert_eq!(span_texts(&cycled), vec!["今日", "葉"]);
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &ambiguous, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Escape), &ambiguous, READY);

    // Clicking or pressing digit 2 selects the candidate directly on the ambiguous segment.
    type_text(&mut session, "kyouha", &ambiguous, READY);
    session.trigger_live_convert(Some(""), None, &ambiguous, READY);
    let picked = session.select_candidate(1, Some(""), None, &ambiguous);
    assert_eq!(picked.commit_text.as_deref(), Some("今日葉"));
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(ambiguous.learned().len(), 2);
}

#[test]
fn auto_user_dict_remembers_only_manually_edited_segments() {
    let converter = MockConverter::with_segments(
        "あらいさん",
        vec![
            (3, vec!["新井".to_string(), "アライ".to_string()], true),
            (2, vec!["さん".to_string(), "三".to_string()], false),
        ],
    );
    let mut session = session();

    // Committing directly without changing any candidate does not write to user_dict.
    type_text(&mut session, "araisan", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    let plain = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(plain.commit_text.as_deref(), Some("新井さん"));
    assert!(converter.remembered().is_empty());

    // Cycling segment 0 to "アライ" and committing remembers only ("あらい", "アライ").
    type_text(&mut session, "araisan", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    let edited = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(edited.commit_text.as_deref(), Some("アライさん"));
    assert_eq!(
        converter.remembered(),
        vec![("あらい".to_string(), "アライ".to_string())]
    );

    // Disabling auto_user_dict stops recording manual edits.
    session.set_auto_user_dict(false);
    type_text(&mut session, "araisan", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(converter.remembered().len(), 1);
}

#[test]
fn resizing_segment_resplits_remaining_tail_with_prefix_context() {
    let mut converter = MockConverter::with_segments(
        "きょうはあめ",
        vec![
            (3, vec!["今日".to_string()], false),
            (3, vec!["はあめ".to_string()], false),
        ],
    );
    converter
        .candidates
        .insert("きょ".to_string(), vec!["虚".to_string()]);
    converter.segmentations.insert(
        "うはあめ".to_string(),
        vec![
            (2, vec!["うは".to_string()], false),
            (2, vec!["雨".to_string(), "飴".to_string()], true),
        ],
    );

    let mut session = session();
    type_text(&mut session, "kyouhaame", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.segments().len(), 2);

    // Shrinking segment 0 ("きょう" -> "きょ") re-splits the remaining "うはあめ" into two segments.
    let update = send_with_shift(&mut session, KeyCode::Left, true, &converter);
    assert_eq!(session.segments().len(), 3);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 2));
    assert_eq!((session.segments()[1].start, session.segments()[1].end), (2, 4));
    assert_eq!((session.segments()[2].start, session.segments()[2].end), (4, 6));
    assert_eq!(span_texts(&update), vec!["虚", "うは", "雨"]);
    assert!(session.segments()[2].ambiguous);
}

#[test]
fn composing_cursor_moves_and_edits_in_the_middle() {
    let converter = MockConverter::default();
    let mut session = session();

    type_text(&mut session, "kyouha", &converter, READY);
    assert_eq!(session.reading(), "きょうは");
    assert_eq!(session.composing_cursor(), 4);

    // Move cursor left twice to position 2 ("きょ|うは").
    let u = send(&mut session, KeyEvent::plain(KeyCode::Left), &converter, READY);
    assert_eq!(u.preedit_cursor, Some(3));
    assert_eq!(u.live_convert_after_ms, None);
    let u = send(&mut session, KeyEvent::plain(KeyCode::Left), &converter, READY);
    assert_eq!(session.composing_cursor(), 2);
    assert_eq!(u.preedit_cursor, Some(2));
    assert_eq!(u.live_convert_after_ms, None);

    // Insert "な" at position 2 ("きょな|うは").
    let u = type_text(&mut session, "na", &converter, READY);
    assert_eq!(session.reading(), "きょなうは");
    assert_eq!(session.composing_cursor(), 3);
    assert_eq!(u.preedit_cursor, Some(3));
    assert_eq!(u.live_convert_after_ms, None);

    // Pending "n" displays as "n" at the cursor ("きょなn|うは").
    let u = send(&mut session, KeyEvent::ch('n'), &converter, READY);
    assert_eq!(span_texts(&u), vec!["きょなnうは"]);
    assert_eq!(u.preedit_cursor, Some(4));

    // First Backspace removes pending "n", second removes "な".
    let u = send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    assert_eq!(span_texts(&u), vec!["きょなうは"]);
    assert_eq!(u.preedit_cursor, Some(3));
    let u = send(&mut session, KeyEvent::plain(KeyCode::Backspace), &converter, READY);
    assert_eq!(session.reading(), "きょうは");
    assert_eq!(session.composing_cursor(), 2);
    assert_eq!(u.preedit_cursor, Some(2));

    // Delete removes the character after the cursor ("う").
    let u = send(&mut session, KeyEvent::plain(KeyCode::Delete), &converter, READY);
    assert_eq!(session.reading(), "きょは");
    assert_eq!(session.composing_cursor(), 2);
    assert_eq!(u.preedit_cursor, Some(2));

    // Home / End move to 0 and end of reading.
    let u = send(&mut session, KeyEvent::plain(KeyCode::Home), &converter, READY);
    assert_eq!(session.composing_cursor(), 0);
    assert_eq!(u.preedit_cursor, Some(0));
    let u = send(&mut session, KeyEvent::plain(KeyCode::End), &converter, READY);
    assert_eq!(session.composing_cursor(), 3);
    assert_eq!(u.preedit_cursor, None);
}

// ------------------------------------------------------------- InputAction

#[test]
fn insert_kana_builds_the_reading_and_arms_the_live_timer() {
    let converter = MockConverter::default();
    let mut session = session();

    let update = send_action(&mut session, InputAction::InsertKana("か".to_string()), &converter);
    assert!(update.handled);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "か");
    assert_eq!(span_texts(&update), vec!["か"]);
    assert_eq!(update.commit_text, None);
    assert_eq!(update.live_convert_after_ms, Some(500));

    send_action(&mut session, InputAction::InsertKana("ん".to_string()), &converter);
    assert_eq!(session.reading(), "かん");
    assert_eq!(session.composing_cursor(), 2);
}

#[test]
fn insert_kana_keeps_composing_through_a_live_conversion() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);

    // ライブ変換中に打ったかなは確定させず、読みに続ける（打鍵で確定していかない）。
    let update = send_action(&mut session, InputAction::InsertKana("は".to_string()), &converter);
    assert_eq!(update.commit_text, None);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "きょうは");
    assert_eq!(span_texts(&update), vec!["きょうは"]);
    assert_eq!(update.live_convert_after_ms, Some(500));
}

#[test]
fn escape_in_a_live_conversion_only_cancels_without_deleting() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);

    let update = send(
        &mut session,
        KeyEvent::plain(KeyCode::Escape),
        &converter,
        READY,
    );
    assert_eq!(update.commit_text, None);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "きょう");
    // 明示的な取り消しのあとはライブ変換を仕掛け直さない（Enter で読みのまま確定できる）。
    assert_eq!(update.live_convert_after_ms, None);
}

#[test]
fn insert_kana_commits_an_active_segment_conversion_first() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);

    // 候補を選んでいる最中の文字入力は、MS-IME と同じく確定してから次を打つ。
    let update = send_action(&mut session, InputAction::InsertKana("は".to_string()), &converter);
    assert_eq!(update.commit_text.as_deref(), Some("今日"));
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "は");
    assert_eq!(span_texts(&update), vec!["は"]);
}

#[test]
fn insert_kana_dakuten_and_handakuten_mark_the_previous_char() {
    let converter = MockConverter::default();
    let mut session = session();

    send_action(&mut session, InputAction::InsertKana("か".to_string()), &converter);
    let update = send_action(&mut session, InputAction::InsertKana("\u{309B}".to_string()), &converter);
    assert_eq!(session.reading(), "が");
    assert_eq!(span_texts(&update), vec!["が"]);

    send_action(&mut session, InputAction::InsertKana("は".to_string()), &converter);
    send_action(&mut session, InputAction::InsertKana("\u{309B}".to_string()), &converter);
    assert_eq!(session.reading(), "がば");
    send_action(&mut session, InputAction::InsertKana("\u{309C}".to_string()), &converter);
    assert_eq!(session.reading(), "がぱ");

    // 半濁点を持たない文字の後ろでは、単独文字として読みに入る（Android と同じ規則）。
    send_action(&mut session, InputAction::InsertKana("\u{309C}".to_string()), &converter);
    assert_eq!(session.reading(), "がぱ\u{309C}");
}

#[test]
fn insert_kana_dakuten_without_a_previous_char_inserts_the_literal() {
    // 読みが空なら単独の濁点 / 半濁点として入る。
    let converter = MockConverter::default();
    let mut literal = session();
    send_action(&mut literal, InputAction::InsertKana("\u{309B}".to_string()), &converter);
    assert_eq!(literal.reading(), "\u{309B}");

    // 読みの先頭にカーソルがあるときは直前文字が無いので何もしない。
    let mut at_start = session();
    send_action(&mut at_start, InputAction::InsertKana("か".to_string()), &converter);
    send_action(&mut at_start, InputAction::MoveComposingCursor(-1), &converter);
    assert_eq!(at_start.composing_cursor(), 0);
    send_action(&mut at_start, InputAction::InsertKana("\u{309B}".to_string()), &converter);
    assert_eq!(at_start.reading(), "か");
}

#[test]
fn insert_kana_dakuten_and_handakuten_keep_composing_during_conversion() {
    // ライブ変換中でも文節変換中でも、単独の濁点・半濁点は確定せず直前の読みを変換する。
    let converter = MockConverter::with_segments(
        "はし",
        vec![(2, vec!["橋".to_string()], false)],
    );

    let mut live = session();
    send_action(&mut live, InputAction::InsertKana("はし".to_string()), &converter);
    live.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(live.state(), SessionState::LiveConverted);
    let update = send_action(&mut live, InputAction::InsertKana("\u{309B}".to_string()), &converter);
    assert_eq!(update.commit_text, None);
    assert_eq!(live.state(), SessionState::Composing);
    assert_eq!(live.reading(), "はじ");
    assert_eq!(span_texts(&update), vec!["はじ"]);

    let mut seg = session();
    send_action(&mut seg, InputAction::InsertKana("はし".to_string()), &converter);
    send_action(&mut seg, InputAction::Convert, &converter);
    assert_eq!(seg.state(), SessionState::SegmentConverting);
    let update = send_action(&mut seg, InputAction::InsertKana("\u{309B}".to_string()), &converter);
    assert_eq!(update.commit_text, None);
    assert_eq!(seg.state(), SessionState::Composing);
    assert_eq!(seg.reading(), "はじ");
    assert_eq!(span_texts(&update), vec!["はじ"]);

    let mut handakuten = session();
    send_action(&mut handakuten, InputAction::InsertKana("はは".to_string()), &converter);
    send_action(&mut handakuten, InputAction::Convert, &converter);
    assert_eq!(handakuten.state(), SessionState::SegmentConverting);
    let update = send_action(
        &mut handakuten,
        InputAction::InsertKana("\u{309C}".to_string()),
        &converter,
    );
    assert_eq!(update.commit_text, None);
    assert_eq!(handakuten.state(), SessionState::Composing);
    assert_eq!(handakuten.reading(), "はぱ");
    assert_eq!(span_texts(&update), vec!["はぱ"]);
}

#[test]
fn cycle_kana_mark_walks_the_toggle_loop() {
    let converter = MockConverter::default();
    let mut session = session();
    send_action(&mut session, InputAction::InsertKana("か".to_string()), &converter);

    let update = send_action(&mut session, InputAction::CycleKanaMark, &converter);
    assert_eq!(session.reading(), "が");
    assert_eq!(span_texts(&update), vec!["が"]);
    send_action(&mut session, InputAction::CycleKanaMark, &converter);
    assert_eq!(session.reading(), "か");

    // は→ば→ぱ→は
    send_action(&mut session, InputAction::InsertKana("は".to_string()), &converter);
    send_action(&mut session, InputAction::CycleKanaMark, &converter);
    assert_eq!(session.reading(), "かば");
    send_action(&mut session, InputAction::CycleKanaMark, &converter);
    assert_eq!(session.reading(), "かぱ");
    send_action(&mut session, InputAction::CycleKanaMark, &converter);
    assert_eq!(session.reading(), "かは");

    // Idle では何もしない（確定済みテキストは書き換えない）。
    let update = send_action(&mut session, InputAction::Commit, &converter);
    assert_eq!(update.commit_text.as_deref(), Some("かは"));
    let update = send_action(&mut session, InputAction::CycleKanaMark, &converter);
    assert!(!update.handled);
}

#[test]
fn cycle_kana_mark_returns_to_composing_from_a_conversion() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);

    let update = send_action(&mut session, InputAction::CycleKanaMark, &converter);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "きょゔ");
    assert_eq!(update.commit_text, None);
    assert_eq!(span_texts(&update), vec!["きょゔ"]);
}

#[test]
fn move_composing_cursor_walks_the_reading_and_disarms_the_timer() {
    let converter = MockConverter::default();
    let mut session = session();
    send_action(&mut session, InputAction::InsertKana("きょうは".to_string()), &converter);
    assert_eq!(session.composing_cursor(), 4);

    let update = send_action(&mut session, InputAction::MoveComposingCursor(-2), &converter);
    assert_eq!(session.composing_cursor(), 2);
    assert_eq!(update.preedit_cursor, Some(2));
    // 読みの途中にカーソルがある間はライブ変換を仕掛けない。
    assert_eq!(update.live_convert_after_ms, None);

    send_action(&mut session, InputAction::InsertKana("な".to_string()), &converter);
    assert_eq!(session.reading(), "きょなうは");
    assert_eq!(session.composing_cursor(), 3);

    // 端を越える移動はクランプし、末尾ではタイマーが再び張られる。
    let update = send_action(&mut session, InputAction::MoveComposingCursor(10), &converter);
    assert_eq!(session.composing_cursor(), 5);
    assert_eq!(update.preedit_cursor, None);
    assert_eq!(update.live_convert_after_ms, Some(500));

    let update = send_action(&mut session, InputAction::MoveComposingCursor(-99), &converter);
    assert_eq!(session.composing_cursor(), 0);
    assert_eq!(update.live_convert_after_ms, None);
}

#[test]
fn select_segment_at_surface_offset_focuses_the_tapped_word() {
    let converter = MockConverter::with_segments(
        "きょうはあめ",
        vec![
            (2, vec!["今日".to_string()], false),
            (2, vec!["はあ".to_string()], false),
            (2, vec!["雨".to_string(), "飴".to_string()], true),
        ],
    );
    let mut session = session();
    // 曖昧文節への自動フォーカスは切って、タップ位置だけで注目文節が決まることを見る。
    session.set_ambiguous_focus(false);
    type_text(&mut session, "kyouhaame", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 0);

    // 「今日|はあ|雨」の 4 文字目は 3 番目の文節。
    let update = send_action(
        &mut session,
        InputAction::SelectSegmentAtSurfaceOffset {
            offset: 4,
            include_trailing_end: false,
        },
        &converter,
    );
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 2);
    let candidates = update.candidates.expect("candidate window");
    assert_eq!(candidates.items[0].surface, "雨");

    // 「今日はあ雨」は 5 文字。末尾ちょうどのタップは、指定が無ければ文節を動かさない。
    send_action(&mut session, InputAction::FocusSegment(-1), &converter);
    assert_eq!(session.focused_segment(), 1);
    send_action(
        &mut session,
        InputAction::SelectSegmentAtSurfaceOffset {
            offset: 5,
            include_trailing_end: false,
        },
        &converter,
    );
    assert_eq!(session.focused_segment(), 1);
    send_action(
        &mut session,
        InputAction::SelectSegmentAtSurfaceOffset {
            offset: 5,
            include_trailing_end: true,
        },
        &converter,
    );
    assert_eq!(session.focused_segment(), 2);
}

#[test]
fn resize_segment_action_retransforms_the_tail_with_the_prefix_context() {
    let mut converter = MockConverter::with_segments(
        "きょうはあめ",
        vec![
            (3, vec!["今日".to_string()], false),
            (3, vec!["はあめ".to_string()], false),
        ],
    );
    converter
        .candidates
        .insert("きょ".to_string(), vec!["虚".to_string()]);
    converter.segmentations.insert(
        "うはあめ".to_string(),
        vec![
            (2, vec!["うは".to_string()], false),
            (2, vec!["雨".to_string(), "飴".to_string()], true),
        ],
    );

    let mut session = session();
    type_text(&mut session, "kyouhaame", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.segments().len(), 2);

    // 縮める: 「きょう」→「きょ」で残り「うはあめ」を再分割する。
    let update = send_action(&mut session, InputAction::ResizeSegment(-1), &converter);
    assert_eq!(session.segments().len(), 3);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 2));
    assert_eq!((session.segments()[1].start, session.segments()[1].end), (2, 4));
    assert_eq!((session.segments()[2].start, session.segments()[2].end), (4, 6));
    assert_eq!(span_texts(&update), vec!["虚", "うは", "雨"]);
    assert!(session.segments()[2].ambiguous);
    // 固定した先頭文節の表記がそのまま末尾再変換の直前文脈になる。
    assert_eq!(converter.left_contexts().last().unwrap(), "虚");
}

#[test]
fn resize_segment_action_extends_and_clamps() {
    let converter = MockConverter::with_segments(
        "きょうはあめ",
        vec![
            (3, vec!["今日".to_string()], false),
            (3, vec!["はあめ".to_string()], false),
        ],
    );
    let mut session = session();
    type_text(&mut session, "kyouhaame", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.segments().len(), 2);

    // 伸ばす: 次の文節の先頭 1 文字を飲み込み、残り「あめ」だけを再変換する。
    send_action(&mut session, InputAction::ResizeSegment(1), &converter);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 4));
    assert_eq!((session.segments()[1].start, session.segments()[1].end), (4, 6));
    assert_eq!(session.segments()[0].candidates, vec!["きょうは".to_string()]);
    assert_eq!(converter.left_contexts().last().unwrap(), "きょうは");

    // 読みの末尾を越える伸縮はそこで止まる（文節は読み全体を覆ったまま）。
    send_action(&mut session, InputAction::ResizeSegment(5), &converter);
    assert_eq!(session.segments().len(), 1);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 6));

    // 1 文字より縮まない。
    send_action(&mut session, InputAction::ResizeSegment(-99), &converter);
    assert_eq!((session.segments()[0].start, session.segments()[0].end), (0, 1));
    assert_eq!(session.segments().len(), 2);
}

#[test]
fn convert_action_starts_segment_mode_and_advances_candidates() {
    let converter = MockConverter::with_segments(
        "きょうは",
        vec![
            (2, vec!["今日".to_string(), "京".to_string()], false),
            (2, vec!["歯".to_string()], false),
        ],
    );
    let mut session = session();
    type_text(&mut session, "kyouha", &converter, READY);

    let update = send_action(&mut session, InputAction::Convert, &converter);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 0);
    assert_eq!(update.candidates.expect("candidate window").cursor, 0);

    // 文節変換中の「変換」は次候補。
    let update = send_action(&mut session, InputAction::Convert, &converter);
    assert_eq!(session.selected_candidate(0), 1);
    assert_eq!(update.candidates.expect("candidate window").cursor, 1);

    // 注目文節の移動は端でクランプする。
    send_action(&mut session, InputAction::FocusSegment(1), &converter);
    assert_eq!(session.focused_segment(), 1);
    send_action(&mut session, InputAction::FocusSegment(1), &converter);
    assert_eq!(session.focused_segment(), 1);
    send_action(&mut session, InputAction::FocusSegment(-9), &converter);
    assert_eq!(session.focused_segment(), 0);

    let update = send_action(&mut session, InputAction::Commit, &converter);
    assert_eq!(update.commit_text.as_deref(), Some("京歯"));
    assert_eq!(session.state(), SessionState::Idle);
}

#[test]
fn convert_action_from_live_conversion_opens_the_segment_window() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string(), "京".to_string()], true)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);

    let update = send_action(&mut session, InputAction::Convert, &converter);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    let candidates = update.candidates.expect("candidate window");
    assert_eq!(candidates.items.len(), 2);
}

#[test]
fn commit_action_commits_the_reading_and_passes_through_when_idle() {
    let converter = MockConverter::default();
    let mut session = session();

    let update = send_action(&mut session, InputAction::Commit, &converter);
    assert!(!update.handled);
    assert_eq!(update.commit_text, None);

    send_action(&mut session, InputAction::InsertKana("かん".to_string()), &converter);
    let update = send_action(&mut session, InputAction::Commit, &converter);
    assert_eq!(update.commit_text.as_deref(), Some("かん"));
    assert_eq!(session.state(), SessionState::Idle);
    assert!(update.preedit.is_empty());
}

#[test]
fn backspace_action_edits_the_reading_and_defers_when_idle() {
    let converter = MockConverter::default();
    let mut session = session();

    let update = send_action(&mut session, InputAction::Backspace, &converter);
    assert!(!update.handled);
    assert!(update.preedit.is_empty());

    send_action(&mut session, InputAction::InsertKana("かん".to_string()), &converter);
    let update = send_action(&mut session, InputAction::Backspace, &converter);
    assert_eq!(session.reading(), "か");
    assert!(update.handled);
    assert_eq!(span_texts(&update), vec!["か"]);
}

#[test]
fn backspace_action_deletes_one_char_in_a_live_conversion_without_committing() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string()], false)],
    );
    let mut session = session();
    type_text(&mut session, "kyou", &converter, READY);
    session.trigger_live_convert(Some(""), None, &converter, READY);
    assert_eq!(session.state(), SessionState::LiveConverted);

    // ライブ変換中の ⌫ は「変換の取り消し」ではなく 1 文字削除。確定もしない。
    let update = send_action(&mut session, InputAction::Backspace, &converter);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "きょ");
    assert_eq!(span_texts(&update), vec!["きょ"]);
    assert_eq!(update.commit_text, None);

    // 打ち直すと読みに続く（消した文字が戻ったり、変換結果が確定したりしない）。
    let update = send_action(&mut session, InputAction::InsertKana("う".to_string()), &converter);
    assert_eq!(session.reading(), "きょう");
    assert_eq!(span_texts(&update), vec!["きょう"]);
    assert_eq!(update.commit_text, None);
}

#[test]
fn suggest_english_queries_converter_and_records_accepted_words_even_in_alphanumeric_mode() {
    let converter = MockConverter::with_english(&["hello", "help"]);
    let mut session = session();
    session.set_input_mode(InputMode::Alphanumeric);

    // 前方一致が複数返る（英字モードでも動作する）。
    let update = send_action(
        &mut session,
        InputAction::SuggestEnglish {
            prefix: "hel".to_string(),
            limit: 5,
        },
        &converter,
    );
    let candidates = update.candidates.expect("candidate list");
    let surfaces: Vec<&str> = candidates.items.iter().map(|c| c.surface.as_str()).collect();
    assert_eq!(surfaces, vec!["hello", "help"]);
    // 予測クエリはキー入力ではないので、消費済みとしては報告しない。
    assert!(!update.handled);

    // 空文字・0 件指定・未登録接頭辞では候補を返さない。
    for (prefix, limit) in [("", 5usize), ("hel", 0usize), ("zzz", 5usize)] {
        let update = send_action(
            &mut session,
            InputAction::SuggestEnglish {
                prefix: prefix.to_string(),
                limit,
            },
            &converter,
        );
        assert!(update.candidates.is_none());
    }

    // 採用記録した新しい語が次回以降の予測に現れる。
    let update = send_action(
        &mut session,
        InputAction::RecordAcceptedEnglish("helix".to_string()),
        &converter,
    );
    assert!(!update.handled);
    let update = send_action(
        &mut session,
        InputAction::SuggestEnglish {
            prefix: "heli".to_string(),
            limit: 5,
        },
        &converter,
    );
    let candidates = update.candidates.expect("learned candidate");
    assert_eq!(candidates.items[0].surface, "helix");
    assert_eq!(session.state(), SessionState::Idle);

    // 設定 `english_prediction = false` で予測も学習記録も止まる。
    let cfg = nayuta_proto::NayutaConfig {
        english_prediction: false,
        ..Default::default()
    };
    session.apply_config(&cfg);
    let update = send_action(
        &mut session,
        InputAction::SuggestEnglish {
            prefix: "hel".to_string(),
            limit: 5,
        },
        &converter,
    );
    assert!(update.candidates.is_none());
}

#[test]
fn apply_small_action_shrinks_kana_directly() {
    let converter = MockConverter::default();
    let mut session = session();
    send_action(
        &mut session,
        InputAction::InsertKana("つ".to_string()),
        &converter,
    );
    let update = send_action(&mut session, InputAction::ApplySmall, &converter);
    assert_eq!(update.preedit[0].text, "っ");
    // すでに小書きなら変化しない。
    let update = send_action(&mut session, InputAction::ApplySmall, &converter);
    assert_eq!(update.preedit[0].text, "っ");
}

#[test]
fn key_actions_delegate_to_the_key_handlers_with_both_contexts() {
    let converter = MockConverter::default();
    let mut session = session();

    let update = send_action(&mut session, InputAction::SelectCandidate(0), &converter);
    assert!(!update.handled);

    let update = session.process_action(
        &InputAction::Key(KeyEvent::ch('k')),
        Some("あ"),
        Some("い"),
        &converter,
        READY,
    );
    assert!(update.handled);
    assert_eq!(session.pending_romaji(), "k");
    // カーソル後のテキストは右文脈として保持される。
    assert_eq!(session.right_context(), "い");
}

#[test]
fn kana_actions_pass_through_in_alphanumeric_mode() {
    let converter = MockConverter::default();
    let mut session = session();
    session.set_input_mode(InputMode::Alphanumeric);

    let update = send_action(&mut session, InputAction::InsertKana("か".to_string()), &converter);
    assert!(!update.handled);
    assert_eq!(session.reading(), "");
    let update = send_action(&mut session, InputAction::CycleKanaMark, &converter);
    assert!(!update.handled);
    let update = send_action(&mut session, InputAction::Commit, &converter);
    assert!(!update.handled);
}

#[test]
fn tapping_a_candidate_advances_segment_by_segment_and_commits_at_the_end() {
    let converter = MockConverter::with_segments(
        "あしたのてんき",
        vec![
            (3, vec!["明日".to_string(), "あした".to_string()], false),
            (1, vec!["の".to_string()], false),
            (3, vec!["天気".to_string(), "てんき".to_string()], false),
        ],
    );
    let mut session = session();
    session.set_ambiguous_focus(true);
    send_action(&mut session, InputAction::InsertKana("あしたのてんき".to_string()), &converter);
    session.trigger_live_convert(Some(""), None, &converter, READY);

    send_action(
        &mut session,
        InputAction::SelectSegmentAtSurfaceOffset {
            offset: 0,
            include_trailing_end: true,
        },
        &converter,
    );
    assert_eq!(session.focused_segment(), 0);

    // 途中の文節: 表記を差し替えて次の文節へ進む（曖昧語ジャンプはせず、全文確定もしない）。
    let updated = send_action(&mut session, InputAction::ReplaceSegmentCandidate(1), &converter);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(session.focused_segment(), 1);
    assert_eq!(span_texts(&updated), vec!["あした", "の", "天気"]);
    assert_eq!(updated.commit_text, None);

    // 末尾の文節を選び終えたら全文確定する。
    send_action(&mut session, InputAction::FocusSegment(1), &converter);
    assert_eq!(session.focused_segment(), 2);
    let committed = send_action(&mut session, InputAction::ReplaceSegmentCandidate(1), &converter);
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(committed.commit_text.as_deref(), Some("あしたのてんき"));
}

#[test]
fn tapping_a_candidate_in_a_single_segment_commits_it() {
    let converter = MockConverter::with_segments(
        "てんき",
        vec![(3, vec!["天気".to_string(), "てんき".to_string()], false)],
    );
    let mut session = session();
    send_action(&mut session, InputAction::InsertKana("てんき".to_string()), &converter);
    send_action(&mut session, InputAction::Convert, &converter);
    assert_eq!(session.state(), SessionState::SegmentConverting);

    // 1 文節だけなら、候補をタップした瞬間に確定して Idle へ戻る（✓ を押す手間が無い）。
    let committed = send_action(&mut session, InputAction::ReplaceSegmentCandidate(0), &converter);
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(committed.commit_text.as_deref(), Some("天気"));
}

#[test]
fn previous_candidate_moves_back_and_wraps_to_the_last() {
    let converter = MockConverter::with_segments(
        "かんじ",
        vec![
            (3, vec!["漢字".to_string(), "感じ".to_string(), "幹事".to_string()], false),
        ],
    );
    let mut session = session();
    send_action(&mut session, InputAction::InsertKana("かんじ".to_string()), &converter);
    send_action(&mut session, InputAction::Convert, &converter);
    assert_eq!(session.state(), SessionState::SegmentConverting);

    // 先頭の候補から 1 つ戻ると末尾へ巡回する。
    let wrapped = send_action(&mut session, InputAction::PreviousCandidate, &converter);
    assert!(wrapped.handled);
    assert_eq!(span_texts(&wrapped), vec!["幹事"]);

    // さらに戻ると 1 つずつ遡る。
    let back = send_action(&mut session, InputAction::PreviousCandidate, &converter);
    assert_eq!(span_texts(&back), vec!["感じ"]);

    // 変換中でなければ読みを勝手に確定しない。
    let mut idle = self::session();
    let ignored = send_action(&mut idle, InputAction::PreviousCandidate, &converter);
    assert!(!ignored.handled);
    assert_eq!(idle.state(), SessionState::Idle);
}

#[test]
fn long_vowel_key_inserts_chokon_without_going_through_romaji() {
    // かな QWERTY のホーム行右端の `ー` キーは、かなページの文字キーと同じく
    // `KeyCode::Char('ー')` として届く。`is_romaji_char` の対象外なので、
    // ローマ字テーブルを通らずに未確定の読みへそのまま積まれる。
    let converter = MockConverter::default();
    let mut session = session();

    type_text(&mut session, "ko", &converter, READY);
    let update = type_text(&mut session, "ー", &converter, READY);

    assert!(update.handled);
    assert_eq!(session.state(), SessionState::Composing);
    assert_eq!(session.reading(), "こー");
    assert_eq!(span_texts(&update), vec!["こー"]);
    assert_eq!(update.commit_text, None);
    assert_eq!(session.pending_romaji(), "");
}

#[test]
fn segment_learning_sends_the_following_segments_as_right_context() {
    let converter = MockConverter::with_segments(
        "きしゃにのる",
        vec![
            (3, vec!["記者".to_string(), "汽車".to_string()], true),
            (1, vec!["に".to_string()], false),
            (2, vec!["乗る".to_string()], false),
        ],
    );
    let mut session = session();
    type_text(&mut session, "kishaninoru", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    // 先頭文節（きしゃ）を「記者」から「汽車」へ選び直す。
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Right), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Right), &converter, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("汽車に乗る"));

    let learned = converter.learned_with_right();
    assert_eq!(learned.len(), 3);
    // 先頭文節は後続の「に乗る」を右文脈として受け取る（SOV の手がかりは後ろ）。
    assert_eq!(learned[0].0, "", "文頭は左文脈なし");
    assert_eq!(learned[0].1, "に乗る");
    assert_eq!(learned[0].2, "きしゃ");
    assert_eq!(learned[0].4, 1);
    assert!(learned[0].5, "選び直した文節は touched");
    // 末尾文節の右文脈は空（カーソル後ろも空）。
    assert_eq!(learned[2].1, "");
}

#[test]
fn inhibited_learning_skips_both_the_learner_and_the_user_dictionary() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string(), "京".to_string()], false)],
    );
    let mut session = session();
    assert!(session.online_learning());
    session.set_learning_inhibited(true);
    assert!(session.is_learning_inhibited());
    type_text(&mut session, "kyou", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    let update = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(update.commit_text.as_deref(), Some("京"));
    assert!(converter.learned().is_empty(), "機密欄では学習しない");
    assert!(
        converter.remembered().is_empty(),
        "機密欄では辞書登録もしない"
    );

    // フラグを外せば通常どおり学習する。
    let mut session = self::session();
    type_text(&mut session, "kyou", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    let _ = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert!(!converter.learned().is_empty());
}

#[test]
fn focus_out_and_reset_clear_learning_inhibited() {
    let converter = MockConverter::with_segments(
        "きょう",
        vec![(3, vec!["今日".to_string()], false)],
    );
    let mut session = session();
    session.set_learning_inhibited(true);
    session.focus_out();
    assert!(!session.is_learning_inhibited());

    session.set_learning_inhibited(true);
    session.reset();
    assert!(!session.is_learning_inhibited());
    let _ = converter;
}

#[test]
fn direct_selection_on_multi_segment_sentence_does_not_learn_whole_sentence() {
    let mut converter = MockConverter::with_segments(
        "きょうは",
        vec![
            (3, vec!["今日".to_string(), "京".to_string()], false),
            (1, vec!["は".to_string()], false),
        ],
    );
    converter.sentences.insert(
        "きょうは".to_string(),
        vec![
            "今日は".to_string(),
            "京は".to_string(),
            "別文全体".to_string(),
        ],
    );

    // 1 文節だけ差がある場合はその文節（きょう）と右文脈（は）だけを学習する。
    let mut session = session();
    type_text(&mut session, "kyouha", &converter, READY);
    let update = session.select_candidate(1, Some(""), None, &converter);
    assert_eq!(update.commit_text.as_deref(), Some("京は"));
    let learned = converter.learned_with_right();
    assert_eq!(learned.len(), 1);
    assert_eq!(learned[0].1, "は");
    assert_eq!(learned[0].2, "きょう");
    assert_eq!(learned[0].4, 1);

    // どの単一文節差分にも一致しない全文候補は学習しない。
    let mut session = self::session();
    type_text(&mut session, "kyouha", &converter, READY);
    let update = session.select_candidate(2, Some(""), None, &converter);
    assert_eq!(update.commit_text.as_deref(), Some("別文全体"));
    assert_eq!(converter.learned().len(), 1);

    // 全文候補 1 位を選んだ場合は、各文節を chosen=0, touched=false で学習呼び出しし、
    // エンジン側の未知語ウォームアップ（record_usage）だけを通す。
    let mut session = self::session();
    type_text(&mut session, "kyouha", &converter, READY);
    let update = session.select_candidate(0, Some(""), None, &converter);
    assert_eq!(update.commit_text.as_deref(), Some("今日は"));
    let learned = converter.learned_with_right();
    assert_eq!(learned.len(), 3);
    assert_eq!((learned[1].0.as_str(), learned[1].1.as_str(), learned[1].2.as_str(), learned[1].4, learned[1].5), ("", "は", "きょう", 0, false));
    assert_eq!((learned[2].0.as_str(), learned[2].1.as_str(), learned[2].2.as_str(), learned[2].4, learned[2].5), ("今日", "", "は", 0, false));
}

// ---------------------------------------------------------------------------
// タッチ曖昧打鍵（ソフト代替読み）とアンカー付き双方向再変換
// ---------------------------------------------------------------------------

/// 「へんかんせいど」を [返還|制度] と分割し、ピン留め再変換では
/// 操作した側の表記に合わせてもう片方が連動するモックを作る。
fn cascade_converter(tail_surface: &str, head_surface: &str) -> MockConverter {
    let mut converter = MockConverter::with_segments(
        "へんかんせいど",
        vec![
            (4, vec!["返還".to_string(), "変換".to_string()], false),
            (3, vec!["制度".to_string(), "精度".to_string()], false),
        ],
    );
    converter.pinned_segmentations.insert(
        "へんかんせいど".to_string(),
        vec![
            (4, vec![head_surface.to_string()], false, f32::NEG_INFINITY),
            (3, vec![tail_surface.to_string()], false, f32::NEG_INFINITY),
        ],
    );
    converter
}

#[test]
fn forward_fix_cascades_to_the_following_segment() {
    let converter = cascade_converter("精度", "変換");
    let mut session = crate::session();
    type_text(&mut session, "henkanseido", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    assert_eq!(session.state(), SessionState::SegmentConverting);

    // 先頭文節を Space で「変換」へ巡回する（cycle_candidate）。
    let update = send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    // ピン留めした先頭文節の候補列・選択インデックスは維持されたまま、
    // 未操作の後ろの文節だけが「精度」へ更新される。
    assert_eq!(
        session.segments()[0].candidates,
        vec!["返還".to_string(), "変換".to_string()]
    );
    assert_eq!(session.selected_candidate(0), 1);
    assert!(session.touched_flags()[0]);
    assert!(!session.touched_flags()[1]);
    assert_eq!(session.segments()[1].surface(0), "精度");
    assert_eq!(span_texts(&update), vec!["変換", "精度"]);
    // フォーカスと候補ウィンドウも先頭文節のまま維持される。
    assert_eq!(session.focused_segment(), 0);
    let candidates = update.candidates.expect("candidate window");
    assert_eq!(
        candidates.items.iter().map(|i| i.surface.as_str()).collect::<Vec<_>>(),
        vec!["返還", "変換"]
    );
    assert_eq!(candidates.cursor, 1);
}

#[test]
fn backward_fix_cascades_forward_and_stays_converting() {
    let converter = cascade_converter("精度", "変換");
    let mut session = crate::session();
    type_text(&mut session, "henkanseido", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    send_action(&mut session, InputAction::FocusSegment(1), &converter);

    // 末尾文節を候補バーのタップで「精度」へ直す（replace_segment_candidate）。
    let update = send_action(&mut session, InputAction::ReplaceSegmentCandidate(1), &converter);
    // 前方が「変換」へ連動して変わったので、確定せず SegmentConverting に留まる。
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert!(update.commit_text.is_none());
    assert_eq!(span_texts(&update), vec!["変換", "精度"]);
    assert_eq!(session.segments()[0].surface(0), "変換");
    assert_eq!(session.selected_candidate(1), 1);
    assert!(session.touched_flags()[1]);
    // ✓ / Enter で確定できる。
    let committed = send(&mut session, KeyEvent::plain(KeyCode::Enter), &converter, READY);
    assert_eq!(committed.commit_text.as_deref(), Some("変換精度"));
    assert_eq!(session.state(), SessionState::Idle);

    // 数字キーの選択（pick_candidate_index）でも末尾確定分岐は連動時は留まる。
    let mut session2 = crate::session();
    type_text(&mut session2, "henkanseido", &converter, READY);
    send(&mut session2, KeyEvent::plain(KeyCode::Space), &converter, READY);
    send_action(&mut session2, InputAction::FocusSegment(1), &converter);
    let update2 = send(&mut session2, KeyEvent::ch('2'), &converter, READY);
    assert_eq!(session2.state(), SessionState::SegmentConverting);
    assert!(update2.commit_text.is_none());
    assert_eq!(span_texts(&update2), vec!["変換", "精度"]);
}

#[test]
fn tapping_the_last_segment_commits_when_nothing_else_changed() {
    // ピン留め再変換しても先頭が「返還」のまま（連動変化なし）。
    let converter = cascade_converter("精度", "返還");
    let mut session = crate::session();
    type_text(&mut session, "henkanseido", &converter, READY);
    send(&mut session, KeyEvent::plain(KeyCode::Space), &converter, READY);
    send_action(&mut session, InputAction::FocusSegment(1), &converter);
    let update = send_action(&mut session, InputAction::ReplaceSegmentCandidate(1), &converter);
    // 他文節に変化が無いので従来どおり即確定する。
    assert_eq!(update.commit_text.as_deref(), Some("返還精度"));
    assert_eq!(session.state(), SessionState::Idle);
}

#[test]
fn ambiguous_actions_feed_soft_alts_to_the_conversion_hints() {
    let converter = MockConverter::with_segments("け", vec![(1, vec!["け".to_string()], false)]);

    // InsertKanaAmbiguous: 主文字「け」の区間に代替「こ」がソフト代替読みとして記録される。
    let mut session = crate::session();
    send_action(
        &mut session,
        InputAction::InsertKanaAmbiguous {
            primary: "け".to_string(),
            alts: vec![SoftKeyAlt {
                text: "こ".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    assert_eq!(session.reading(), "け");
    assert_eq!(
        session.soft_alts(),
        &[SoftReadingAlt {
            start: 0,
            end: 1,
            alt: "こ".to_string(),
            penalty: 900,
        }]
    );
    // 変換時は soft_alts がヒントとして変換器へ渡る。
    send_action(&mut session, InputAction::Convert, &converter);
    let (_, soft_alts) = converter.received_hints().last().unwrap().clone();
    assert_eq!(
        soft_alts,
        vec![SoftReadingAlt {
            start: 0,
            end: 1,
            alt: "こ".to_string(),
            penalty: 900,
        }]
    );

    // KeyAmbiguous: ローマ字 "ke" の "e" に代替キー "o" → 代替ひらがな「こ」が記録される。
    let mut session2 = crate::session();
    send_action(
        &mut session2,
        InputAction::KeyAmbiguous {
            key: KeyEvent::ch('k'),
            alts: vec![],
        },
        &converter,
    );
    send_action(
        &mut session2,
        InputAction::KeyAmbiguous {
            key: KeyEvent::ch('e'),
            alts: vec![SoftKeyAlt {
                text: "o".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    assert_eq!(session2.reading(), "け");
    assert_eq!(
        session2.soft_alts(),
        &[SoftReadingAlt {
            start: 0,
            end: 1,
            alt: "こ".to_string(),
            penalty: 900,
        }]
    );

    // touch_typo_correction = false では記録もヒント渡しもしない。
    let mut session3 = crate::session();
    session3.set_touch_typo_correction(false);
    send_action(
        &mut session3,
        InputAction::InsertKanaAmbiguous {
            primary: "け".to_string(),
            alts: vec![SoftKeyAlt {
                text: "こ".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    assert_eq!(session3.reading(), "け");
    assert!(session3.soft_alts().is_empty());
    send_action(&mut session3, InputAction::Convert, &converter);
    let (_, soft_alts) = converter.received_hints().last().unwrap().clone();
    assert!(soft_alts.is_empty());
}

#[test]
fn kana_marks_transform_one_char_soft_alts() {
    let converter = MockConverter::default();

    // CycleKanaMark: け→げ に合わせて 1 文字 alt の こ→ご も変換される。
    let mut session = crate::session();
    send_action(
        &mut session,
        InputAction::InsertKanaAmbiguous {
            primary: "け".to_string(),
            alts: vec![SoftKeyAlt {
                text: "こ".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    send_action(&mut session, InputAction::CycleKanaMark, &converter);
    assert_eq!(session.reading(), "げ");
    assert_eq!(
        session.soft_alts(),
        &[SoftReadingAlt {
            start: 0,
            end: 1,
            alt: "ご".to_string(),
            penalty: 900,
        }]
    );

    // ApplySmall: あ→ぁ に合わせて代替 い→ぃ も変換される。
    let mut session2 = crate::session();
    send_action(
        &mut session2,
        InputAction::InsertKanaAmbiguous {
            primary: "あ".to_string(),
            alts: vec![SoftKeyAlt {
                text: "い".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    send_action(&mut session2, InputAction::ApplySmall, &converter);
    assert_eq!(session2.reading(), "ぁ");
    assert_eq!(
        session2.soft_alts(),
        &[SoftReadingAlt {
            start: 0,
            end: 1,
            alt: "ぃ".to_string(),
            penalty: 900,
        }]
    );

    // 単独の「゛」挿入（InsertKana）: け→げ と同時に既存 alt こ→ご へ変換される。
    let mut session3 = crate::session();
    send_action(
        &mut session3,
        InputAction::InsertKanaAmbiguous {
            primary: "け".to_string(),
            alts: vec![SoftKeyAlt {
                text: "こ".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    send_action(&mut session3, InputAction::InsertKana("゛".to_string()), &converter);
    assert_eq!(session3.reading(), "げ");
    assert_eq!(
        session3.soft_alts(),
        &[SoftReadingAlt {
            start: 0,
            end: 1,
            alt: "ご".to_string(),
            penalty: 900,
        }]
    );

    // 曖昧な「゛」挿入: 代替「゜」は直前の元の文字への半濁点変換（は→ぱ）として記録される。
    let mut session4 = crate::session();
    send_action(
        &mut session4,
        InputAction::InsertKanaAmbiguous {
            primary: "は".to_string(),
            alts: vec![SoftKeyAlt {
                text: "ひ".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    send_action(
        &mut session4,
        InputAction::InsertKanaAmbiguous {
            primary: "゛".to_string(),
            alts: vec![SoftKeyAlt {
                text: "゜".to_string(),
                penalty: 500,
            }],
        },
        &converter,
    );
    assert_eq!(session4.reading(), "ば");
    assert_eq!(
        session4.soft_alts(),
        &[
            SoftReadingAlt {
                start: 0,
                end: 1,
                alt: "び".to_string(),
                penalty: 900,
            },
            SoftReadingAlt {
                start: 0,
                end: 1,
                alt: "ぱ".to_string(),
                penalty: 500,
            },
        ]
    );
}

#[test]
fn soft_alts_follow_mid_insert_and_backspace() {
    let converter = MockConverter::default();
    let mut session = crate::session();
    send_action(
        &mut session,
        InputAction::InsertKanaAmbiguous {
            primary: "け".to_string(),
            alts: vec![SoftKeyAlt {
                text: "こ".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    // 先頭へ「あ」を挿入: 既存 alt は 1 文字分右へシフトする。
    send_action(&mut session, InputAction::MoveComposingCursor(-1), &converter);
    send_action(
        &mut session,
        InputAction::InsertKana("あ".to_string()),
        &converter,
    );
    assert_eq!(session.reading(), "あけ");
    assert_eq!(
        session.soft_alts(),
        &[SoftReadingAlt {
            start: 1,
            end: 2,
            alt: "こ".to_string(),
            penalty: 900,
        }]
    );
    // Backspace で「あ」を削除: alt は左へシフトして戻る。
    send_action(&mut session, InputAction::Backspace, &converter);
    assert_eq!(session.reading(), "け");
    assert_eq!(
        session.soft_alts(),
        &[SoftReadingAlt {
            start: 0,
            end: 1,
            alt: "こ".to_string(),
            penalty: 900,
        }]
    );
    // alt の区間そのものを Backspace で削除すると alt も消える。
    send_action(&mut session, InputAction::MoveComposingCursor(1), &converter);
    send_action(&mut session, InputAction::Backspace, &converter);
    assert_eq!(session.reading(), "");
    assert!(session.soft_alts().is_empty());

    // 2 文字にまたがる alt（ローマ字 "kya" の "a"→"u"）へ途中挿入すると、
    // 挿入位置を跨ぐ alt は削除される。
    let mut session2 = crate::session();
    send(&mut session2, KeyEvent::ch('k'), &converter, READY);
    send(&mut session2, KeyEvent::ch('y'), &converter, READY);
    send_action(
        &mut session2,
        InputAction::KeyAmbiguous {
            key: KeyEvent::ch('a'),
            alts: vec![SoftKeyAlt {
                text: "u".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    assert_eq!(session2.reading(), "きゃ");
    assert_eq!(
        session2.soft_alts(),
        &[SoftReadingAlt {
            start: 0,
            end: 2,
            alt: "きゅ".to_string(),
            penalty: 900,
        }]
    );
    send_action(&mut session2, InputAction::MoveComposingCursor(-1), &converter);
    send_action(
        &mut session2,
        InputAction::InsertKana("あ".to_string()),
        &converter,
    );
    assert_eq!(session2.reading(), "きあゃ");
    assert!(session2.soft_alts().is_empty());
}

#[test]
fn commit_learns_with_matched_reading_instead_of_the_typo() {
    let mut converter = MockConverter::default();
    // タイポ読み「せいと」に対し、ソフト代替読み「せいど」で「精度」が採用されたものとする。
    converter.soft_alt_segmentations.insert(
        "せいと".to_string(),
        vec![(3, vec!["精度".to_string()], Some("せいど".to_string()))],
    );
    let mut session = crate::session();
    send_action(&mut session, InputAction::InsertKana("せ".to_string()), &converter);
    send_action(&mut session, InputAction::InsertKana("い".to_string()), &converter);
    send_action(
        &mut session,
        InputAction::InsertKanaAmbiguous {
            primary: "と".to_string(),
            alts: vec![SoftKeyAlt {
                text: "ど".to_string(),
                penalty: 900,
            }],
        },
        &converter,
    );
    assert_eq!(session.reading(), "せいと");
    send_action(&mut session, InputAction::Convert, &converter);
    assert_eq!(session.state(), SessionState::SegmentConverting);
    assert_eq!(
        session.segments()[0].matched_reading.as_deref(),
        Some("せいど")
    );
    send_action(&mut session, InputAction::Commit, &converter);
    // 学習にはタイポ「せいと」ではなく、採用された本来の読み「せいど」が渡る。
    let learned = converter.learned_with_right();
    assert_eq!(learned.len(), 1);
    assert_eq!(learned[0].2, "せいど");
}
