//! Integration tests mirroring the legacy .NET G2P, tone sandhi, mixed-language,
//! text normalization, and BERT alignment test cases. These use the repository's
//! non-model test data (dictionaries, tokenizer JSON, small GRU NPZ).

use std::path::PathBuf;

use soltts_frontend::bert::{
    BertFeatureExtractor, BertOutput, BertSession, BertTokenizer, FnBertSession,
};
use soltts_frontend::chinese::tone_sandhi;
use soltts_frontend::chinese::ChineseG2p;
use soltts_frontend::english::{EnglishG2p, EnglishG2pConfig};
use soltts_frontend::g2p::mixed::MixedLanguageG2p;
use soltts_frontend::g2p::{G2p, G2pResult, PhoneLanguage};
use soltts_frontend::japanese::{JapaneseG2p, JapaneseG2pConfig};
use soltts_frontend::symbols;
use soltts_frontend::text_norm;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn chinese_dir() -> PathBuf {
    repo_root().join("resources/shared/g2p/dicts/chinese")
}

fn load_chinese() -> ChineseG2p {
    let dir = chinese_dir();
    ChineseG2p::load(
        &dir.join("opencpop-strict.txt"),
        &dir.join("mandarin_pinyin.dict"),
        None,
        &dir.join("polyphonic.json"),
        &dir.join("jieba"),
    )
    .expect("load Chinese G2P")
}

fn load_english() -> EnglishG2p {
    let root = repo_root();
    let base = root.join("resources/shared/g2p/models/english");
    let mut cfg =
        EnglishG2pConfig::new(root.join("resources/shared/g2p/dicts/english/cmudict.dict"));
    cfg.neural_g2p_model_path = Some(base.join("checkpoint20.npz"));
    cfg.pos_tagger_dir = Some(base.join("taggers/averaged_perceptron_tagger_eng"));
    cfg.word_segment_dir = Some(base.join("wordsegment"));
    cfg.special_dict_path =
        Some(root.join("resources/shared/g2p/dicts/english/en_special_words.txt"));
    EnglishG2p::load(&cfg).expect("load English G2P")
}

fn load_japanese_optional() -> Option<JapaneseG2p> {
    let dir = repo_root().join("resources/shared/g2p/dicts/japanese/open_jtalk_dic_utf_8-1.11");
    if dir.is_dir() {
        Some(JapaneseG2p::load(&JapaneseG2pConfig::new(dir)).expect("load Japanese G2P"))
    } else {
        None
    }
}

fn load_mixed(langs: &[&str]) -> MixedLanguageG2p {
    let chinese = load_chinese();
    let english = load_english();
    let japanese = load_japanese_optional();
    let langs: Vec<String> = langs.iter().map(|s| s.to_string()).collect();
    MixedLanguageG2p::new(chinese, english, japanese, Some(&langs))
}

fn pinyin_at(res: &G2pResult, char_idx: usize) -> String {
    let start: usize = res.word2ph[..char_idx].iter().map(|v| *v as usize).sum();
    let count = res.word2ph[char_idx] as usize;
    res.phones[start..start + count].concat()
}

// --- ChineseG2PTests ---

#[test]
fn chinese_basic_g2p() {
    let res = load_chinese().process("你好", None).unwrap();
    assert!(!res.phones.is_empty());
    assert!(res.phones.contains(&"n".to_string()));
    assert!(res.phones.contains(&"i2".to_string()));
    assert!(res.phones.contains(&"h".to_string()));
    assert!(res.phones.contains(&"ao3".to_string()));
}

#[test]
fn chinese_tone_sandhi_integration() {
    let res = load_chinese().process("一二三", None).unwrap();
    assert_eq!(res.phones[1], "i2");
}

#[test]
fn chinese_polyphonic_correct() {
    let res = load_chinese().process("湖泊", None).unwrap();
    assert_eq!(pinyin_at(&res, 0), "hu2");
    assert_eq!(pinyin_at(&res, 1), "po1");
}

#[test]
fn chinese_erhua_integration() {
    let res = load_chinese().process("小院儿", None).unwrap();
    assert!(res.phones.iter().any(|p| p.contains("er")));
}

#[test]
fn chinese_native_mode() {
    let res = load_chinese().process("{ni3}{hao3}", None).unwrap();
    assert_eq!(res.phones, vec!["n", "i3", "h", "ao3"]);
}

// --- ToneSandhiTests ---

#[test]
fn tone_sandhi_theory_cases() {
    let cases: &[(&str, &str, &[&str], &[&str])] = &[
        ("不怕", "n", &["bu4", "pa4"], &["bu2", "pa4"]),
        (
            "看不懂",
            "v",
            &["kan4", "bu4", "dong3"],
            &["kan4", "bu5", "dong3"],
        ),
        ("一段", "m", &["yi1", "duan4"], &["yi2", "duan4"]),
        ("一天", "m", &["yi1", "tian1"], &["yi4", "tian1"]),
        (
            "看一看",
            "v",
            &["kan4", "yi1", "kan4"],
            &["kan4", "yi5", "kan4"],
        ),
        ("你好", "l", &["ni3", "hao3"], &["ni2", "hao3"]),
        ("妈妈", "n", &["ma1", "ma1"], &["ma1", "ma5"]),
        ("什么", "r", &["shen2", "me5"], &["shen2", "me5"]),
        ("孩子", "n", &["hai2", "zi3"], &["hai2", "zi5"]),
    ];
    for (word, pos, input, expected) in cases {
        let finals: Vec<String> = input.iter().map(|s| s.to_string()).collect();
        let result = tone_sandhi::modify_tones(word, pos, finals);
        let expected: Vec<String> = expected.iter().map(|s| s.to_string()).collect();
        assert_eq!(result, expected, "word={word} pos={pos}");
    }
}

#[test]
fn tone_sandhi_three_syllable_21_structure() {
    let input = vec!["meng3".to_string(), "gu3".to_string(), "bao3".to_string()];
    let result = tone_sandhi::modify_tones("蒙古包", "n", input);
    assert_eq!(result, vec!["meng2", "gu2", "bao3"]);
}

#[test]
fn tone_sandhi_pre_merge() {
    let segments: Vec<(String, String)> = [
        ("不", "d"),
        ("怕", "v"),
        ("看", "v"),
        ("一", "m"),
        ("看", "v"),
        ("好", "a"),
        ("好", "a"),
        ("小", "a"),
        ("院", "n"),
        ("儿", "n"),
    ]
    .iter()
    .map(|(w, p)| (w.to_string(), p.to_string()))
    .collect();
    let merged = tone_sandhi::pre_merge_for_modify(segments);
    let words: Vec<&str> = merged.iter().map(|(w, _)| w.as_str()).collect();
    assert!(words.contains(&"不怕"));
    assert!(words.contains(&"看一看"));
    assert!(words.contains(&"好好"));
    assert!(words.contains(&"院儿"));
}

// --- MixedLanguageG2PTests ---

#[test]
fn mixed_numeric_routing_inheritance() {
    let mixed = load_mixed(&["zh", "en", "ja"]);
    let res1 = mixed.process("你好123", None).unwrap();
    assert!(res1
        .segments
        .as_ref()
        .unwrap()
        .iter()
        .any(|s| { s.text.contains("一百二十三") && s.language == PhoneLanguage::Chinese }));

    let res2 = mixed.process("Apple 123", None).unwrap();
    assert!(res2.segments.as_ref().unwrap().iter().any(|s| {
        s.text.to_lowercase().contains("one hundred twenty three")
            && s.language == PhoneLanguage::English
    }));
}

#[test]
fn mixed_language_tag() {
    let mixed = load_mixed(&["zh", "en", "ja"]);
    let res = mixed.process("{en 123}", None).unwrap();
    assert!(res.segments.as_ref().unwrap().iter().any(|s| {
        s.text.to_lowercase().contains("one hundred twenty three")
            && s.language == PhoneLanguage::English
    }));
}

#[test]
fn mixed_reported_issue_tag_boundaries() {
    let mixed = load_mixed(&["zh", "en", "ja"]);
    let res = mixed.process("GPT{zh 5.3}-Codex", None).unwrap();
    let segments = res.segments.as_ref().unwrap();
    assert!(segments
        .iter()
        .any(|s| s.text.contains("五点三") && s.language == PhoneLanguage::Chinese));
    assert!(segments.iter().any(|s| {
        s.text.replace(' ', "").contains("GPT") && s.language == PhoneLanguage::English
    }));
    assert!(segments
        .iter()
        .any(|s| s.text.contains("Codex") && s.language == PhoneLanguage::English));
}

#[test]
fn mixed_numeric_dominant_language() {
    let mixed = load_mixed(&["zh", "en", "ja"]);

    let res1 = mixed.process("GPT 5.3 Codex 刚刚发布", None).unwrap();
    let seg1 = res1.segments.as_ref().unwrap();
    assert!(
        seg1.iter()
            .any(|s| s.text.contains("五点三") && s.language == PhoneLanguage::Chinese),
        "segments: {seg1:?}"
    );

    let res2 = mixed.process("GPT 5.3 Codex just released", None).unwrap();
    let seg2 = res2.segments.as_ref().unwrap();
    assert!(
        seg2.iter().any(|s| {
            s.language == PhoneLanguage::English
                && s.text.to_lowercase().contains("five point three")
        }),
        "segments: {seg2:?}"
    );
}

#[test]
fn mixed_language_restriction() {
    let restricted = load_mixed(&["zh", "en"]);
    let err = restricted.process("さくら", None).unwrap_err();
    assert_eq!(err.kind(), soltts_contract::TtsErrorKind::Validation);

    let tri = load_mixed(&["zh", "en", "ja"]);
    let err = tri.process("GPT さくら 刚刚发布", None).unwrap_err();
    assert_eq!(err.kind(), soltts_contract::TtsErrorKind::Validation);
}

#[test]
fn mixed_native_mode_tag() {
    let mixed = load_mixed(&["zh", "en", "ja"]);
    let res = mixed.process("你好 {ni3}{hao3}", None).unwrap();
    assert!(res.phones.contains(&"n".to_string()));
    assert!(res.phones.contains(&"i3".to_string()));
}

#[test]
fn mixed_complex_english_normalization() {
    let mixed = load_mixed(&["zh", "en", "ja"]);

    let res1 = mixed.process("$5.20", None).unwrap();
    assert!(res1.segments.as_ref().unwrap().iter().any(|s| s
        .text
        .to_lowercase()
        .contains("five dollars and twenty cents")));

    let res2 = mixed.process("10/1/2023", None).unwrap();
    assert!(res2.segments.as_ref().unwrap().iter().any(|s| {
        s.text
            .to_lowercase()
            .contains("october first, twenty twenty three")
    }));

    let res3 = mixed.process("Apple's price", None).unwrap();
    assert!(res3.phones.iter().any(|p| p.eq_ignore_ascii_case("z")));

    let res4 = mixed.process("价格为$5.20", None).unwrap();
    let segs4 = res4.segments.as_ref().unwrap();
    assert!(segs4
        .iter()
        .any(|s| s.language == PhoneLanguage::Chinese && s.text.contains("价格为")));
    assert!(segs4.iter().any(|s| {
        s.language == PhoneLanguage::English
            && s.text
                .to_lowercase()
                .contains("five dollars and twenty cents")
    }));
}

#[test]
fn mixed_special_dict_and_acronyms() {
    let mixed = load_mixed(&["zh", "en", "ja"]);

    let res = mixed.process("OpenAI", None).unwrap();
    assert!(res.phones.iter().any(|p| p.eq_ignore_ascii_case("ey0")));
    assert!(!res.phones.iter().any(|p| p.eq_ignore_ascii_case("sp")));

    let res_ai = mixed.process("AI is helpful", None).unwrap();
    assert!(res_ai.phones.iter().any(|p| p.eq_ignore_ascii_case("ey1")));
    assert!(res_ai.phones.iter().any(|p| p.eq_ignore_ascii_case("ay1")));
    assert!(!res_ai.phones[0].eq_ignore_ascii_case("ah0"));

    let res_gpt4 = mixed.process("GPT4", None).unwrap();
    assert!(res_gpt4.phones.iter().any(|p| p.eq_ignore_ascii_case("jh")));
    assert!(res_gpt4.phones.iter().any(|p| p.eq_ignore_ascii_case("f")));
    assert!(res_gpt4
        .phones
        .iter()
        .any(|p| p.eq_ignore_ascii_case("ao1")));
}

fn phones_lower(res: &G2pResult) -> Vec<String> {
    res.phones.iter().map(|p| p.to_lowercase()).collect()
}

#[test]
fn mixed_homographs() {
    let mixed = load_mixed(&["zh", "en", "ja"]);

    let res1 = mixed.process("I will read it", None).unwrap();
    assert!(phones_lower(&res1).contains(&"iy1".to_string()));

    let res2 = mixed.process("I read it yesterday", None).unwrap();
    let p2 = phones_lower(&res2);
    assert!(p2.contains(&"eh1".to_string()), "phones: {:?}", res2.phones);
    assert!(
        !p2.contains(&"iy1".to_string()),
        "phones: {:?}",
        res2.phones
    );

    let res2b = mixed.process("I have read this yesterday", None).unwrap();
    let p2b = phones_lower(&res2b);
    assert!(p2b.contains(&"eh1".to_string()));
    assert!(!p2b.contains(&"iy1".to_string()));

    let res3 = mixed.process("lead pipe", None).unwrap();
    assert!(phones_lower(&res3).contains(&"eh1".to_string()));
    assert!(!phones_lower(&res3).contains(&"iy1".to_string()));

    let res4 = mixed.process("they lead the way", None).unwrap();
    assert!(phones_lower(&res4).contains(&"iy1".to_string()));

    let res5 = mixed.process("they present the award", None).unwrap();
    let p5 = phones_lower(&res5);
    assert!(p5.contains(&"z".to_string()));
    assert!(p5.contains(&"iy0".to_string()));

    let res6 = mixed.process("a birthday present", None).unwrap();
    let p6 = phones_lower(&res6);
    assert!(!p6.contains(&"iy0".to_string()));

    let res7 = mixed.process("They live here", None).unwrap();
    assert!(phones_lower(&res7).contains(&"ih1".to_string()));
    assert!(!phones_lower(&res7).contains(&"ay1".to_string()));

    let res8 = mixed.process("a live show", None).unwrap();
    assert!(phones_lower(&res8).contains(&"ay1".to_string()));
    assert!(!phones_lower(&res8).contains(&"ih1".to_string()));

    let res9 = mixed.process("I record a song", None).unwrap();
    assert!(phones_lower(&res9).contains(&"ih0".to_string()));
    assert!(!phones_lower(&res9).contains(&"eh1".to_string()));

    let res10 = mixed.process("a new record", None).unwrap();
    assert!(phones_lower(&res10).contains(&"eh1".to_string()));
    assert!(!phones_lower(&res10).contains(&"ih0".to_string()));

    let res11 = mixed.process("I object", None).unwrap();
    assert!(phones_lower(&res11).contains(&"ah0".to_string()));

    let res12 = mixed.process("a flying object", None).unwrap();
    assert!(phones_lower(&res12).contains(&"aa1".to_string()));

    let res13 = mixed.process("do not desert me", None).unwrap();
    assert!(phones_lower(&res13).contains(&"er1".to_string()));

    let res14 = mixed.process("a hot desert", None).unwrap();
    assert!(phones_lower(&res14).contains(&"eh1".to_string()));
}

#[test]
fn mixed_compound_words() {
    let mixed = load_mixed(&["zh", "en", "ja"]);
    let res1 = mixed.process("overload", None).unwrap();
    assert!(phones_lower(&res1).contains(&"v".to_string()));
    assert!(phones_lower(&res1).contains(&"l".to_string()));

    let res2 = mixed.process("waterfall", None).unwrap();
    assert!(phones_lower(&res2).contains(&"w".to_string()));
    assert!(phones_lower(&res2).contains(&"f".to_string()));
}

#[test]
fn mixed_japanese_language_switching() {
    // A stub backend keeps this test independent of the native OpenJTalk library.
    struct Stub;
    impl soltts_frontend::JapaneseLabelBackend for Stub {
        fn get_labels(&self, _text: &str) -> Result<Vec<String>, soltts_contract::TtsError> {
            Ok(vec!["xx^xx-s+sil:0".to_string(), "xx^s-a:0".to_string()])
        }
    }
    let jp_dir = repo_root().join("resources/shared/g2p/dicts/japanese/open_jtalk_dic_utf_8-1.11");
    let japanese = JapaneseG2p::load(&JapaneseG2pConfig::new(jp_dir))
        .unwrap()
        .with_backend(Box::new(Stub));
    let langs = vec!["zh".to_string(), "en".to_string(), "ja".to_string()];
    let mixed = MixedLanguageG2p::new(load_chinese(), load_english(), Some(japanese), Some(&langs));

    let res = mixed
        .process("我刚才在听《さくら》，旋律非常优美。", None)
        .unwrap();
    let segments = res.segments.as_ref().unwrap();
    assert!(segments
        .iter()
        .any(|s| s.text.contains("我刚才在听") && s.language == PhoneLanguage::Chinese));
    assert!(segments
        .iter()
        .any(|s| s.text.contains("さくら") && s.language == PhoneLanguage::Japanese));
    assert!(segments
        .iter()
        .any(|s| s.text.contains("旋律非常优美") && s.language == PhoneLanguage::Chinese));
    assert!(res.phones.contains(&",".to_string()));
    assert!(res.phones.contains(&".".to_string()));
}

// --- Text normalization & language detection ---

#[test]
fn text_norm_language_detection_and_sentence_split() {
    assert_eq!(text_norm::detect_mode(""), text_norm::LanguageMode::English);
    assert_eq!(
        text_norm::detect_mode("你好"),
        text_norm::LanguageMode::Chinese
    );
    assert_eq!(
        text_norm::detect_mode("hello"),
        text_norm::LanguageMode::English
    );
    assert_eq!(
        text_norm::detect_mode("你好 world"),
        text_norm::LanguageMode::Mixed
    );
    assert_eq!(
        text_norm::detect_mode("こんにちは"),
        text_norm::LanguageMode::Japanese
    );

    assert_eq!(
        text_norm::normalize_punctuation("你好，世界！"),
        "你好,世界!"
    );

    let sentences = text_norm::split_sentences("你好。世界！3.14 is pi.");
    assert_eq!(sentences, vec!["你好。", "世界！", "3.14 is pi."]);

    let tagged = text_norm::split_sentences("GPT{zh 5.3}-Codex. next");
    assert_eq!(tagged, vec!["GPT{zh 5.3}-Codex.", "next"]);
}

// --- Symbols and BERT ---

#[test]
fn symbols_inventory_matches_legacy_positions() {
    assert_eq!(symbols::MASTER_LIST.len(), 732);
    assert_eq!(symbols::get_id("UNK"), 86);
    assert_eq!(symbols::get_id("SP"), 77);
    assert_eq!(symbols::get_id("not-a-symbol"), 86);
    assert!(symbols::is_punctuation("，"));
    assert!(!symbols::is_punctuation("你好"));
}

#[test]
fn bert_tokenizer_and_repeats_alignment() {
    let tokenizer_path =
        repo_root().join("resources/shared/v1_extra/bert/tokenizer/tokenizer.json");
    let tok = BertTokenizer::from_file(&tokenizer_path).unwrap();
    let enc = tok.encode("你好");
    assert_eq!(enc.ids, vec![101, 872, 1962, 102]);

    let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Vec<i64>>::new()));
    let requests_clone = requests.clone();
    let session: std::sync::Arc<dyn BertSession> = std::sync::Arc::new(FnBertSession(
        move |req: &soltts_frontend::BertInferenceRequest| {
            requests_clone.lock().unwrap().push(req.repeats.clone());
            assert_eq!(req.input_ids.len(), 4);
            assert_eq!(req.attention_mask, vec![1, 1, 1, 1]);
            Ok(BertOutput::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap())
        },
    ));
    let extractor = BertFeatureExtractor::new(&tokenizer_path, Some(session), true).unwrap();
    let (out, stats) = extractor.extract("你好", &[2, 3]).unwrap();
    assert_eq!(out.rows, 2);
    assert_eq!(out.hidden, 2);
    assert_eq!(out.data, vec![1.0, 2.0, 3.0, 4.0]);
    assert!(!stats.from_cache);
    assert_eq!(requests.lock().unwrap().as_slice(), &[vec![2, 3]]);

    // Cache hit avoids a second session call.
    let (_, stats2) = extractor.extract("你好", &[2, 3]).unwrap();
    assert!(stats2.from_cache);
    assert_eq!(requests.lock().unwrap().len(), 1);

    // Different alignment must miss.
    let _ = extractor.extract("你好", &[1, 1]).unwrap();
    assert_eq!(
        requests.lock().unwrap().as_slice(),
        &[vec![2, 3], vec![1, 1]]
    );
}

#[test]
fn bert_extractor_without_session_reports_missing_resource() {
    let tokenizer_path =
        repo_root().join("resources/shared/v1_extra/bert/tokenizer/tokenizer.json");
    let extractor = BertFeatureExtractor::new(&tokenizer_path, None, false).unwrap();
    let err = extractor.extract("你好", &[2, 3]).unwrap_err();
    assert_eq!(err.kind(), soltts_contract::TtsErrorKind::ResourceMissing);
}

// --- Resource diagnostics and English priority modes ---

#[test]
fn missing_required_resources_return_resource_missing() {
    let missing = repo_root().join("resources/__definitely_missing__");

    let err = ChineseG2p::load(
        &missing.join("opencpop-strict.txt"),
        &missing.join("mandarin_pinyin.dict"),
        None,
        &missing.join("polyphonic.json"),
        &missing.join("jieba"),
    )
    .err()
    .expect("missing Chinese resources should fail");
    assert_eq!(err.kind(), soltts_contract::TtsErrorKind::ResourceMissing);

    let err = EnglishG2p::load(&EnglishG2pConfig::new(missing.join("cmudict.dict")))
        .err()
        .expect("missing cmudict should fail");
    assert_eq!(err.kind(), soltts_contract::TtsErrorKind::ResourceMissing);

    let err =
        JapaneseG2p::load(&JapaneseG2pConfig::new(missing.join("open_jtalk_dic"))).unwrap_err();
    assert_eq!(err.kind(), soltts_contract::TtsErrorKind::ResourceMissing);

    let err = BertTokenizer::from_file(&missing.join("tokenizer.json"))
        .err()
        .expect("missing tokenizer should fail");
    assert_eq!(err.kind(), soltts_contract::TtsErrorKind::ResourceMissing);
}

#[test]
fn optional_english_components_missing_path_is_an_error() {
    let mut cfg =
        EnglishG2pConfig::new(repo_root().join("resources/shared/g2p/dicts/english/cmudict.dict"));
    cfg.pos_tagger_dir = Some(repo_root().join("resources/__missing_tagger__"));
    let err = EnglishG2p::load(&cfg)
        .err()
        .expect("missing tagger should fail");
    assert_eq!(err.kind(), soltts_contract::TtsErrorKind::ResourceMissing);
}

#[test]
fn english_priority_modes() {
    let english = load_english();
    assert!(english.has_pos_tagger());
    assert!(english.has_word_segmenter());
    assert!(english.has_neural_g2p());

    // Dictionary-only mode (1) never invokes neural G2P; unknown word is spelled out.
    let res = english.process("qwxz", Some(1)).unwrap();
    let letters: Vec<String> = res.phones.iter().filter(|p| *p != "SP").cloned().collect();
    assert_eq!(
        letters,
        vec!["K", "Y", "Y", "UW1", "D", "AH1", "B", "L", "Y", "UW1", "EH1", "K", "S", "Z", "IY1"]
    );

    // Model-first mode (2) uses the neural model for OOV words.
    let res_model = english.process("qwxz", Some(2)).unwrap();
    assert!(!res_model.phones.is_empty());
    assert_ne!(res_model.phones, res.phones);

    // Dictionary-first mode (0) still prefers dictionary entries.
    let res_dict = english.process("hello", Some(0)).unwrap();
    assert!(res_dict.phones.iter().any(|p| p == "HH"));
}

#[test]
fn mixed_without_japanese_processor_reports_missing_resource() {
    let langs = vec!["zh".to_string(), "en".to_string(), "ja".to_string()];
    let mixed = MixedLanguageG2p::new(load_chinese(), load_english(), None, Some(&langs));
    let err = mixed.process("こんにちは", None).unwrap_err();
    assert_eq!(err.kind(), soltts_contract::TtsErrorKind::ResourceMissing);
}

#[test]
fn facade_loads_shipped_resources_from_default_config() {
    let config = soltts_contract::Config::default();
    let mixed = soltts_frontend::facade::load_mixed_g2p(&config, &repo_root()).unwrap();
    assert!(mixed.has_japanese());
    let res = mixed.process("你好", None).unwrap();
    assert!(res.phones.contains(&"n".to_string()));
    assert_eq!(res.language_tags.as_ref().unwrap().len(), res.phones.len());
    assert_eq!(res.segments.as_ref().unwrap().len(), 1);
}

#[test]
fn mixed_short_input_padding_and_trailing_period() {
    let mixed = load_mixed(&["zh", "en", "ja"]);
    let res = mixed.process("a", None).unwrap();
    assert!(res.phones.len() >= 6);
    assert_eq!(res.phones.first().map(|s| s.as_str()), Some("SP"));
    assert_eq!(res.phones.last().map(|s| s.as_str()), Some("."));
    assert_eq!(res.phones.len(), res.word2ph.len());
    assert_eq!(res.phones.len(), res.language_tags.as_ref().unwrap().len());
    // Segment start indices are shifted by the inserted padding.
    let seg = &res.segments.as_ref().unwrap()[0];
    assert!(seg.start_phone_index >= 1);
}

#[test]
fn chinese_custom_dictionary_overrides_base_dictionary() {
    let dir = std::env::temp_dir().join(format!("soltts_cn_custom_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let custom = dir.join("custom.txt");
    std::fs::write(
        &custom,
        "# comment line
索尔	suo1 er2
",
    )
    .unwrap();
    let chinese_dir = chinese_dir();
    let g2p = ChineseG2p::load(
        &chinese_dir.join("opencpop-strict.txt"),
        &chinese_dir.join("mandarin_pinyin.dict"),
        Some(&custom),
        &chinese_dir.join("polyphonic.json"),
        &chinese_dir.join("jieba"),
    )
    .unwrap();
    let res = g2p.process("索尔", None).unwrap();
    assert!(res.phones.contains(&"uo1".to_string()));
    assert!(res.phones.contains(&"er2".to_string()));
    let _ = std::fs::remove_file(&custom);
    let _ = std::fs::remove_dir(&dir);
}

#[test]
fn english_custom_dictionary_overrides_special_and_cmu() {
    let dir = std::env::temp_dir().join(format!("soltts_en_custom_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let custom = dir.join("custom.txt");
    std::fs::write(&custom, "gpt\tG IY1 T IY1 P IY1\n").unwrap();
    let root = repo_root();
    let base = root.join("resources/shared/g2p/models/english");
    let mut cfg =
        EnglishG2pConfig::new(root.join("resources/shared/g2p/dicts/english/cmudict.dict"));
    cfg.custom_dict_path = Some(custom.clone());
    cfg.special_dict_path =
        Some(root.join("resources/shared/g2p/dicts/english/en_special_words.txt"));
    cfg.pos_tagger_dir = Some(base.join("taggers/averaged_perceptron_tagger_eng"));
    cfg.word_segment_dir = Some(base.join("wordsegment"));
    cfg.neural_g2p_model_path = Some(base.join("checkpoint20.npz"));
    let g2p = EnglishG2p::load(&cfg).unwrap();
    let res = g2p.process("GPT", None).unwrap();
    assert_eq!(
        res.phones
            .iter()
            .filter(|p| *p != "SP")
            .cloned()
            .collect::<Vec<_>>(),
        vec!["G", "IY1", "T", "IY1", "P", "IY1"]
    );
    let _ = std::fs::remove_file(&custom);
    let _ = std::fs::remove_dir(&dir);
}

#[test]
fn japanese_backend_cache_avoids_repeated_calls() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct CountingBackend(Arc<AtomicUsize>);
    impl soltts_frontend::JapaneseLabelBackend for CountingBackend {
        fn get_labels(&self, _text: &str) -> Result<Vec<String>, soltts_contract::TtsError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(vec!["xx^xx-k+o:0".to_string()])
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let jp_dir = repo_root().join("resources/shared/g2p/dicts/japanese/open_jtalk_dic_utf_8-1.11");
    let g2p = JapaneseG2p::load(&JapaneseG2pConfig::new(jp_dir))
        .unwrap()
        .with_backend(Box::new(CountingBackend(calls.clone())));
    let r1 = g2p.process("こんにちは", None).unwrap();
    let r2 = g2p.process("こんにちは", None).unwrap();
    assert_eq!(r1.phones, r2.phones);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(g2p.cache_len(), 1);
}

#[test]
fn bert_extract_for_g2p_strips_space_alignment_and_merges_chinese_segments() {
    let tokenizer_path =
        repo_root().join("resources/shared/v1_extra/bert/tokenizer/tokenizer.json");
    let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let requests_clone = requests.clone();
    let session: std::sync::Arc<dyn BertSession> = std::sync::Arc::new(FnBertSession(
        move |req: &soltts_frontend::BertInferenceRequest| {
            requests_clone.lock().unwrap().push(req.clone());
            // 2 content tokens -> return 2 rows of hidden size 2.
            Ok(BertOutput::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap())
        },
    ));
    let extractor = BertFeatureExtractor::new(&tokenizer_path, Some(session), false).unwrap();

    let mixed = load_mixed(&["zh", "en", "ja"]);
    let res = mixed.process("你好 world", None).unwrap();
    let segs = res.segments.as_ref().unwrap();
    let zh_seg = segs
        .iter()
        .find(|s| s.language == PhoneLanguage::Chinese)
        .unwrap();
    // The mixed-language Chinese segment contains a trailing separator or
    // spaces in its normalized text; extract_for_g2p must strip them while
    // keeping word2ph aligned.
    let features = extractor
        .extract_for_g2p(&res, Some(2))
        .expect("extract for g2p");
    assert_eq!(features.len(), res.phone_ids.len() * 2);
    let reqs = requests.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    // 你, 好 fair tokens; [CLS] + 2 + [SEP]
    assert_eq!(reqs[0].input_ids.len(), 4);
    assert_eq!(reqs[0].repeats.len(), 2);
    assert_eq!(
        reqs[0].repeats,
        zh_seg.word2ph[..2]
            .iter()
            .map(|v| *v as i64)
            .collect::<Vec<_>>()
    );
}
