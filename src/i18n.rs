//! Minimal two-language localisation (Russian / English).
//!
//! Strings live right next to the code that uses them: `t("Русский", "English")`.
//! This keeps translations in sync with the UI and needs no key management.

use std::sync::atomic::{AtomicU8, Ordering};

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Lang {
    #[default]
    Ru,
    En,
}

impl Lang {
    pub fn label(self) -> &'static str {
        match self {
            Lang::Ru => "Русский",
            Lang::En => "English",
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Lang::Ru => "ru",
            Lang::En => "en",
        }
    }

    /// Picks the language from the operating system locale.
    pub fn from_system() -> Lang {
        let locale = sys_locale::get_locale().unwrap_or_default().to_lowercase();
        // Russian UI for ru/uk/be/kk — users of these locales usually read Russian.
        if ["ru", "uk", "be", "kk"].iter().any(|p| locale.starts_with(p)) { Lang::Ru } else { Lang::En }
    }
}

static CURRENT: AtomicU8 = AtomicU8::new(0);

pub fn set_lang(lang: Lang) {
    CURRENT.store(lang as u8, Ordering::Relaxed);
}

pub fn lang() -> Lang {
    match CURRENT.load(Ordering::Relaxed) {
        0 => Lang::Ru,
        _ => Lang::En,
    }
}

pub fn is_ru() -> bool {
    lang() == Lang::Ru
}

/// Returns the string for the active language.
pub fn t(ru: &'static str, en: &'static str) -> &'static str {
    if is_ru() { ru } else { en }
}

/// A localised string stored in data (catalog, task descriptions).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct L {
    pub ru: String,
    pub en: String,
}

impl L {
    pub fn get(&self) -> &str {
        if is_ru() || self.en.is_empty() { &self.ru } else { &self.en }
    }
}

/// `tf!("Найдено {} файлов", "Found {} files", n)` — localised `format!`.
#[macro_export]
macro_rules! tf {
    ($ru:literal, $en:literal $(, $arg:expr)* $(,)?) => {
        if $crate::i18n::is_ru() { format!($ru $(, $arg)*) } else { format!($en $(, $arg)*) }
    };
}

/// Russian plural forms: 1 файл, 2 файла, 5 файлов.
pub fn plural_ru<'a>(n: u64, one: &'a str, few: &'a str, many: &'a str) -> &'a str {
    let n100 = n % 100;
    let n10 = n % 10;
    if (11..=14).contains(&n100) {
        many
    } else if n10 == 1 {
        one
    } else if (2..=4).contains(&n10) {
        few
    } else {
        many
    }
}

/// "12 примеров" / "12 examples".
pub fn count_examples(n: u64) -> String {
    if is_ru() {
        format!("{n} {}", plural_ru(n, "пример", "примера", "примеров"))
    } else if n == 1 {
        "1 example".into()
    } else {
        format!("{n} examples")
    }
}

/// Human-friendly duration: "3 мин 20 с" / "3 min 20 s".
pub fn duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "—".into();
    }
    let s = secs.round() as u64;
    let (h, m, s) = (s / 3600, (s % 3600) / 60, s % 60);
    if is_ru() {
        if h > 0 {
            format!("{h} ч {m} мин")
        } else if m > 0 {
            format!("{m} мин {s} с")
        } else {
            format!("{s} с")
        }
    } else if h > 0 {
        format!("{h} h {m} min")
    } else if m > 0 {
        format!("{m} min {s} s")
    } else {
        format!("{s} s")
    }
}

pub fn gigabytes(gb: f64) -> String {
    if gb < 1.0 { tf!("{:.0} МБ", "{:.0} MB", gb * 1024.0) } else { tf!("{:.1} ГБ", "{:.1} GB", gb) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn russian_plurals() {
        assert_eq!(plural_ru(1, "a", "b", "c"), "a");
        assert_eq!(plural_ru(3, "a", "b", "c"), "b");
        assert_eq!(plural_ru(11, "a", "b", "c"), "c");
        assert_eq!(plural_ru(21, "a", "b", "c"), "a");
        assert_eq!(plural_ru(25, "a", "b", "c"), "c");
    }
}
