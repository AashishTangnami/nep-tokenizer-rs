use crate::ratio;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{borrow::Cow, sync::OnceLock};
use unicode_general_category::{GeneralCategory::*, get_general_category};
use unicode_normalization::{
    IsNormalized, UnicodeNormalization, char::canonical_combining_class, is_nfkc_quick,
};

pub fn space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}
// What the filters need to know about a character. The low byte is its
// canonical combining class.
const SPACE: u16 = 1 << 8;
/// NFKC may change this character.
const UNSTABLE: u16 = 1 << 9;
const LETTER_OR_DIGIT: u16 = 1 << 10;
const DIGIT: u16 = 1 << 11;
const ALNUM: u16 = 1 << 12;
/// A Devanagari letter or digit.
const DEVANAGARI: u16 = 1 << 13;
fn describe(c: char) -> u16 {
    let cat = get_general_category(c);
    let letter = matches!(
        cat,
        UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
    );
    // Numeric_Type=Digit that survives compatibility normalization.
    let digit = cat == DecimalNumber
        || matches!(c as u32,0xb2|0xb3|0xb9|0x1369..=0x1371|0x19da|0x2070|0x2074..=0x2079|0x2080..=0x2089|0x2460..=0x2468|0x2474..=0x247c|0x2488..=0x2490|0x24ea|0x24f5..=0x24fd|0x24ff|0x2776..=0x277e|0x2780..=0x2788|0x278a..=0x2792|0x10a40..=0x10a43|0x10e60..=0x10e68|0x11052..=0x1105a|0x1f100..=0x1f10a);
    let mut bits = canonical_combining_class(c) as u16;
    if space(c) {
        bits |= SPACE
    }
    if is_nfkc_quick(std::iter::once(c)) != IsNormalized::Yes {
        bits |= UNSTABLE
    }
    if letter || digit {
        bits |= LETTER_OR_DIGIT;
        if matches!(c as u32,0x900..=0x97f|0xa8e0..=0xa8ff|0x1cd0..=0x1cff) {
            bits |= DEVANAGARI
        }
    }
    if digit {
        bits |= DIGIT
    }
    if letter || matches!(cat, DecimalNumber | LetterNumber | OtherNumber) {
        bits |= ALNUM
    }
    bits
}
/// `describe` for the Basic Multilingual Plane, computed once.
fn classes() -> &'static [u16] {
    static TABLE: OnceLock<Vec<u16>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=0xffff)
            .map(|code| char::from_u32(code).map_or(0, describe))
            .collect()
    })
}
#[inline]
fn class(table: &[u16], c: char) -> u16 {
    match table.get(c as usize) {
        Some(&bits) => bits,
        None => describe(c),
    }
}
/// NFKC with runs of whitespace collapsed to one space and the ends trimmed.
pub fn normalize(s: &str) -> String {
    clean(s).into_owned()
}
/// `normalize` that borrows the text when it is already in that form.
pub fn clean(s: &str) -> Cow<'_, str> {
    let table = classes();
    // `stable` is the Unicode quick check: no character that NFKC may change
    // and no combining marks out of order. `tidy` means the spacing is final.
    let (mut stable, mut tidy) = (true, true);
    let (mut last, mut gap) = (0, true);
    for c in s.chars() {
        let bits = class(table, c);
        let mark = bits as u8;
        if bits & UNSTABLE != 0 || (mark != 0 && last > mark) {
            stable = false;
            break;
        }
        last = mark;
        if bits & SPACE != 0 {
            tidy &= c == ' ' && !gap;
            gap = true
        } else {
            gap = false
        }
    }
    if stable && tidy && (s.is_empty() || !gap) {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut gap = false;
    let mut keep = |c: char| {
        if class(table, c) & SPACE != 0 {
            gap = !out.is_empty();
            return;
        }
        if gap {
            out.push(' ');
            gap = false;
        }
        out.push(c);
    };
    if stable {
        s.chars().for_each(&mut keep)
    } else {
        s.nfkc().for_each(&mut keep)
    }
    Cow::Owned(out)
}
#[derive(Debug, Serialize)]
pub struct Metrics {
    pub length: u64,
    pub word_count: u64,
    pub devanagari_ratio: f64,
    pub digit_ratio: f64,
    pub symbol_ratio: f64,
    pub max_repeated_char_ratio: f64,
    pub has_sentence_punct: f64,
}
pub fn metrics(text: &str) -> Metrics {
    let table = classes();
    let (mut n, mut words, mut dev, mut digits, mut letters_digits, mut alnum, mut visible) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut run, mut longest) = (0u64, 0u64);
    let mut prev = None;
    let mut boundary = true;
    let mut punct = false;
    for c in text.chars() {
        n += 1;
        run = if prev == Some(c) { run + 1 } else { 1 };
        longest = longest.max(run);
        prev = Some(c);
        let bits = class(table, c);
        if bits & SPACE != 0 {
            boundary = true;
            continue;
        }
        visible += 1;
        words += boundary as u64;
        boundary = false;
        punct |= matches!(c, '।' | '?' | '!');
        letters_digits += (bits & LETTER_OR_DIGIT != 0) as u64;
        dev += (bits & DEVANAGARI != 0) as u64;
        digits += (bits & DIGIT != 0) as u64;
        alnum += (bits & ALNUM != 0) as u64;
    }
    Metrics {
        length: n,
        word_count: words,
        devanagari_ratio: ratio(dev, letters_digits),
        digit_ratio: ratio(digits, alnum),
        symbol_ratio: ratio(visible - alnum, visible),
        max_repeated_char_ratio: ratio(longest, n),
        has_sentence_punct: if punct { 1.0 } else { 0.0 },
    }
}
#[derive(Debug, Deserialize)]
#[serde(default)]
struct Short {
    max_chars: u64,
    min_words: u64,
    require_sentence_punct: bool,
}
impl Default for Short {
    fn default() -> Self {
        Self {
            max_chars: 80,
            min_words: 6,
            require_sentence_punct: true,
        }
    }
}
#[derive(Default, Debug, Deserialize)]
#[serde(default)]
pub struct Filters {
    min_chars: u64,
    min_words: u64,
    min_devanagari_ratio: f64,
    short_text: Option<Short>,
    max_digit_ratio: Option<f64>,
    max_symbol_ratio: Option<f64>,
    max_repeated_char_ratio: Option<f64>,
}
impl Filters {
    pub fn merged(base: &Value, over: &Value) -> anyhow::Result<Self> {
        fn merge(v: &mut Value, patch: &Value) {
            if let Some(fields) = patch.as_object() {
                if !v.is_object() {
                    *v = serde_json::json!({});
                }
                for (k, val) in fields {
                    merge(&mut v[k], val)
                }
            } else {
                *v = patch.clone()
            }
        }
        let mut v = serde_json::json!({});
        for patch in [base, over] {
            if !patch.is_null() {
                anyhow::ensure!(patch.is_object(), "expected a filter mapping");
                merge(&mut v, patch)
            }
        }
        if let Some(enabled) = v["short_text"].as_bool() {
            v["short_text"] = if enabled {
                serde_json::json!({})
            } else {
                Value::Null
            };
        }
        Ok(serde_json::from_value(v)?)
    }
    pub fn passes(&self, text: &str) -> bool {
        let m = metrics(text);
        m.length >= self.min_chars
            && m.word_count >= self.min_words
            && m.devanagari_ratio >= self.min_devanagari_ratio
            && self.max_digit_ratio.is_none_or(|x| m.digit_ratio <= x)
            && self.max_symbol_ratio.is_none_or(|x| m.symbol_ratio <= x)
            && self
                .max_repeated_char_ratio
                .is_none_or(|x| m.max_repeated_char_ratio <= x)
            && self.short_text.as_ref().is_none_or(|s| {
                m.length >= s.max_chars
                    || (m.word_count >= s.min_words
                        && (!s.require_sentence_punct || m.has_sentence_punct > 0.0))
            })
    }
}
