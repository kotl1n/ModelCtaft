//! Built-in example datasets so a beginner can try the whole flow in one click,
//! without searching for data. Generated natively (no Python needed).

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::catalog::TaskKind;
use crate::i18n::is_ru;

/// Tiny deterministic PRNG (xorshift) — no extra dependency needed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f()
    }
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.f().max(1e-12), self.f());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

pub fn create(task: TaskKind, dest_dir: &Path) -> anyhow::Result<PathBuf> {
    std::fs::create_dir_all(dest_dir)?;
    match task {
        TaskKind::Tabular => tabular(dest_dir),
        TaskKind::TextClassification => reviews(dest_dir),
        TaskKind::Chat => coffee_shop(dest_dir),
        TaskKind::ImageClassification => shapes(dest_dir),
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
}

fn tabular(dir: &Path) -> anyhow::Result<PathBuf> {
    let ru = is_ru();
    let path = dir.join(if ru { "студенты.csv" } else { "students.csv" });
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    let header = if ru {
        "часы_подготовки,часы_сна,посещаемость_процент,прошлый_балл,чашек_кофе,подработка,сдал_экзамен"
    } else {
        "study_hours,sleep_hours,attendance_pct,previous_score,coffee_cups,part_time_job,passed_exam"
    };
    writeln!(f, "{header}")?;
    let mut rng = Rng(0x5EED_1234_ABCD);
    let (yes, no) = if ru { ("да", "нет") } else { ("yes", "no") };
    for _ in 0..400 {
        let study = rng.range(0.0, 12.0);
        let sleep = rng.range(4.0, 9.5);
        let attendance = rng.range(35.0, 100.0);
        let prev = rng.range(30.0, 100.0);
        let coffee = (rng.f() * 6.0).floor();
        let job = rng.f() < 0.35;
        let score = 0.45 * study + 0.35 * (sleep - 6.5) + 0.04 * (attendance - 70.0) + 0.05 * (prev - 65.0)
            - 0.15 * coffee
            - if job { 0.6 } else { 0.0 }
            + rng.normal() * 0.9;
        writeln!(
            f,
            "{:.1},{:.1},{:.0},{:.0},{},{},{}",
            study,
            sleep,
            attendance,
            prev,
            coffee,
            if job { yes } else { no },
            if score > 2.0 { yes } else { no }
        )?;
    }
    Ok(path)
}

type ReviewWords = (
    &'static [&'static str],
    &'static [&'static str],
    &'static [&'static str],
    &'static [&'static str],
    [&'static str; 3],
);

fn reviews(dir: &Path) -> anyhow::Result<PathBuf> {
    let ru = is_ru();
    let (objects, pos, neg, neu, labels): ReviewWords = if ru {
        (
            &[
                "Телефон",
                "Доставка",
                "Курьер",
                "Ноутбук",
                "Магазин",
                "Кофеварка",
                "Сервис",
                "Приложение",
                "Наушники",
                "Пицца",
            ],
            &[
                "просто супер, всем советую!",
                "качество на высоте",
                "всё работает быстро и без проблем",
                "очень доволен покупкой",
                "лучше, чем я ожидал",
                "рекомендую, спасибо!",
                "приятно удивили, буду заказывать ещё",
            ],
            &[
                "деньги на ветер",
                "через неделю всё сломалось",
                "очень разочарован",
                "не рекомендую никому",
                "ужасное качество",
                "верните мои деньги",
                "больше никогда не закажу",
            ],
            &[
                "ничего особенного",
                "есть плюсы и минусы",
                "в целом нормально",
                "соответствует описанию, не более",
                "средне, за свои деньги сойдёт",
                "пока сложно сказать",
                "обычно, как у всех",
            ],
            ["позитив", "негатив", "нейтрально"],
        )
    } else {
        (
            &[
                "Phone",
                "Delivery",
                "Courier",
                "Laptop",
                "Store",
                "Coffee maker",
                "Service",
                "App",
                "Headphones",
                "Pizza",
            ],
            &[
                "is just amazing, highly recommend!",
                "has top quality",
                "works fast with no issues",
                "made me very happy",
                "is better than I expected",
                "is great, thank you!",
                "was a pleasant surprise, will order again",
            ],
            &[
                "is a waste of money",
                "broke after a week",
                "was a huge disappointment",
                "is not worth it at all",
                "has awful quality",
                "— I want my money back",
                "— never ordering again",
            ],
            &[
                "is nothing special",
                "has pros and cons",
                "is okay overall",
                "matches the description, no more",
                "is average, fine for the price",
                "is hard to judge so far",
                "is ordinary, like any other",
            ],
            ["positive", "negative", "neutral"],
        )
    };
    let path = dir.join(if ru { "отзывы.csv" } else { "reviews.csv" });
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    writeln!(f, "{}", if ru { "текст,тональность" } else { "text,sentiment" })?;
    let mut rows = Vec::new();
    for o in objects {
        for (phrases, label) in [(pos, labels[0]), (neg, labels[1]), (neu, labels[2])] {
            for p in phrases {
                let sep = if ru { " — " } else { " " };
                rows.push((format!("{o}{sep}{p}"), label));
            }
        }
    }
    // Shuffle so the preview shows a mix of classes.
    let mut rng = Rng(42);
    for i in (1..rows.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        rows.swap(i, j);
    }
    for (text, label) in rows {
        writeln!(f, "{},{}", csv_escape(&text), label)?;
    }
    Ok(path)
}

fn coffee_shop(dir: &Path) -> anyhow::Result<PathBuf> {
    let ru = is_ru();
    let facts: &[(&[&str], &str)] = if ru {
        &[
            (
                &["Во сколько вы открываетесь?", "Какой у вас график работы?", "До скольки вы работаете?"],
                "«Лунный кофе» работает каждый день с 8:00 до 23:00, а по пятницам и субботам — до полуночи.",
            ),
            (
                &["Где вы находитесь?", "Какой у вас адрес?", "Как вас найти?"],
                "Мы находимся на улице Звёздной, 12 — в двух минутах от метро «Космическая».",
            ),
            (
                &["Сколько стоит капучино?", "Какие у вас цены?", "Почём кофе?"],
                "Капучино стоит 220 руб., латте — 240 руб., американо — 180 руб. Десерты — от 150 руб.",
            ),
            (
                &["У вас есть Wi-Fi?", "Можно у вас поработать с ноутбуком?", "Какой пароль от вайфая?"],
                "Да, Wi-Fi бесплатный! Сеть «MoonCoffee», пароль написан на вашем чеке. Розетки есть у каждого столика у окна.",
            ),
            (
                &["Есть ли у вас доставка?", "Можно заказать кофе домой?", "Вы доставляете?"],
                "Да, доставляем в радиусе 3 км через наше приложение. Доставка бесплатная при заказе от 700 руб.",
            ),
            (
                &["Можно оплатить картой?", "Какие способы оплаты?", "Принимаете наличные?"],
                "Принимаем карты, оплату телефоном, СБП и наличные.",
            ),
            (
                &["Можно прийти с собакой?", "Вы пускаете с животными?", "Можно с питомцем?"],
                "Конечно! Мы pet-friendly: для собак есть миска с водой и лакомства.",
            ),
            (
                &["Есть ли у вас растительное молоко?", "У вас есть овсяное молоко?", "Есть безлактозное молоко?"],
                "Да, есть овсяное, миндальное и кокосовое молоко — без доплаты.",
            ),
            (
                &["Есть ли карта лояльности?", "Как получить скидку?", "У вас есть бонусы?"],
                "Каждый шестой кофе — в подарок по нашей карте лояльности. Оформить её можно у бариста за минуту.",
            ),
            (
                &["Можно забронировать столик?", "Как забронировать место?", "Вы принимаете бронь?"],
                "Да, бронь столиков — по телефону +7 (900) 000-00-00 или в приложении «Лунный кофе».",
            ),
            (
                &["Есть ли скидки студентам?", "Студенческая скидка у вас есть?", "Скидки для студентов?"],
                "Да, по студенческому билету скидка 15% в будни с 8:00 до 12:00.",
            ),
            (
                &["Есть ли кофе без кофеина?", "У вас есть декаф?", "Что можно выпить без кофеина?"],
                "Да, любой кофейный напиток можем приготовить на декафе. Ещё есть травяные чаи и какао.",
            ),
            (
                &["Вы проводите мероприятия?", "Бывают ли у вас концерты?", "Что у вас интересного по вечерам?"],
                "По четвергам в 19:00 у нас вечер настольных игр, а по воскресеньям — живая акустическая музыка.",
            ),
            (
                &["Есть ли парковка?", "Где поставить машину?", "Можно приехать на машине?"],
                "Рядом с кафе есть бесплатная парковка на 20 мест и велопарковка.",
            ),
            (
                &["Кто ты?", "Ты кто?", "Чем ты можешь помочь?"],
                "Я — помощник кофейни «Лунный кофе». Подскажу про меню, цены, часы работы и всё остальное ☕",
            ),
        ]
    } else {
        &[
            (
                &["What time do you open?", "What are your opening hours?", "Until when are you open?"],
                "Moon Coffee is open every day from 8 am to 11 pm, and until midnight on Fridays and Saturdays.",
            ),
            (
                &["Where are you located?", "What's your address?", "How do I find you?"],
                "We're at 12 Star Street — a two-minute walk from Cosmos station.",
            ),
            (
                &["How much is a cappuccino?", "What are your prices?", "How much does coffee cost?"],
                "A cappuccino is $3.20, a latte $3.50 and an americano $2.60. Desserts start at $2.",
            ),
            (
                &["Do you have Wi-Fi?", "Can I work on my laptop there?", "What's the Wi-Fi password?"],
                "Yes, Wi-Fi is free! The network is “MoonCoffee”, the password is printed on your receipt. Window tables have power outlets.",
            ),
            (
                &["Do you deliver?", "Can I order coffee to my home?", "Is there delivery?"],
                "Yes, we deliver within 3 km through our app. Delivery is free for orders over $10.",
            ),
            (
                &["Can I pay by card?", "What payment methods do you accept?", "Do you take cash?"],
                "We accept cards, phone payments and cash.",
            ),
            (
                &["Can I bring my dog?", "Are pets allowed?", "Can I come with my pet?"],
                "Of course! We're pet-friendly: there's a water bowl and treats for dogs.",
            ),
            (
                &["Do you have plant-based milk?", "Do you have oat milk?", "Is there lactose-free milk?"],
                "Yes, we have oat, almond and coconut milk at no extra charge.",
            ),
            (
                &["Do you have a loyalty card?", "How can I get a discount?", "Do you have rewards?"],
                "Every sixth coffee is free with our loyalty card. The barista can set it up in a minute.",
            ),
            (
                &["Can I book a table?", "How do I reserve a table?", "Do you take reservations?"],
                "Yes, book a table by phone at +1 (555) 000-0000 or in the Moon Coffee app.",
            ),
            (
                &["Do you have student discounts?", "Is there a student discount?", "Any discounts for students?"],
                "Yes, 15% off with a student ID on weekdays from 8 am to noon.",
            ),
            (
                &["Do you have decaf?", "Is there decaffeinated coffee?", "What can I drink without caffeine?"],
                "Yes, any coffee drink can be made with decaf. We also have herbal teas and hot chocolate.",
            ),
            (
                &["Do you host events?", "Do you have concerts?", "What's on in the evenings?"],
                "Thursdays at 7 pm are board game nights, and on Sundays we have live acoustic music.",
            ),
            (
                &["Is there parking?", "Where can I park?", "Can I come by car?"],
                "There's free parking for 20 cars and bike racks right next to the café.",
            ),
            (
                &["Who are you?", "What are you?", "How can you help me?"],
                "I'm the Moon Coffee assistant. I can help with the menu, prices, opening hours and more ☕",
            ),
        ]
    };
    let path = dir.join(if ru { "кофейня_вопросы.csv" } else { "coffee_shop_qa.csv" });
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    writeln!(f, "{}", if ru { "вопрос,ответ" } else { "question,answer" })?;
    for (questions, answer) in facts {
        for q in *questions {
            writeln!(f, "{},{}", csv_escape(q), csv_escape(answer))?;
        }
    }
    Ok(path)
}

fn shapes(dir: &Path) -> anyhow::Result<PathBuf> {
    use image::{Rgb, RgbImage};
    let ru = is_ru();
    let root = dir.join(if ru { "фигуры" } else { "shapes" });
    let classes: [(&str, u8); 3] = if ru {
        [("круги", 0), ("квадраты", 1), ("треугольники", 2)]
    } else {
        [("circles", 0), ("squares", 1), ("triangles", 2)]
    };
    let mut rng = Rng(0xC0FFEE);
    const S: u32 = 96;
    for (name, kind) in classes {
        let class_dir = root.join(name);
        std::fs::create_dir_all(&class_dir)?;
        for i in 0..60 {
            let bg = [rng.range(150.0, 255.0) as u8, rng.range(150.0, 255.0) as u8, rng.range(150.0, 255.0) as u8];
            let fg = [rng.range(0.0, 140.0) as u8, rng.range(0.0, 140.0) as u8, rng.range(0.0, 140.0) as u8];
            let r = rng.range(16.0, 34.0);
            let cx = rng.range(r + 4.0, S as f64 - r - 4.0);
            let cy = rng.range(r + 4.0, S as f64 - r - 4.0);
            let angle = rng.range(0.0, std::f64::consts::PI * 2.0);
            let tri: Vec<(f64, f64)> = (0..3)
                .map(|k| {
                    let a = angle + k as f64 * 2.0 * std::f64::consts::PI / 3.0;
                    (cx + r * 1.2 * a.cos(), cy + r * 1.2 * a.sin())
                })
                .collect();
            let mut img = RgbImage::new(S, S);
            for (x, y, px) in img.enumerate_pixels_mut() {
                let (fx, fy) = (x as f64 + 0.5, y as f64 + 0.5);
                let inside = match kind {
                    0 => (fx - cx).powi(2) + (fy - cy).powi(2) <= r * r,
                    1 => {
                        // Rotated square.
                        let (dx, dy) = (fx - cx, fy - cy);
                        let (c, s) = (angle.cos(), angle.sin());
                        let (u, v) = (dx * c + dy * s, -dx * s + dy * c);
                        u.abs() <= r * 0.85 && v.abs() <= r * 0.85
                    }
                    _ => {
                        let sign = |p1: (f64, f64), p2: (f64, f64), p3: (f64, f64)| {
                            (p1.0 - p3.0) * (p2.1 - p3.1) - (p2.0 - p3.0) * (p1.1 - p3.1)
                        };
                        let p = (fx, fy);
                        let d1 = sign(p, tri[0], tri[1]);
                        let d2 = sign(p, tri[1], tri[2]);
                        let d3 = sign(p, tri[2], tri[0]);
                        let neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
                        let pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
                        !(neg && pos)
                    }
                };
                let noise = (rng.normal() * 8.0) as i32;
                let base = if inside { fg } else { bg };
                *px = Rgb(base.map(|c| (c as i32 + noise).clamp(0, 255) as u8));
            }
            img.save(class_dir.join(format!("{i:03}.png")))?;
        }
    }
    Ok(root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset;

    #[test]
    fn demos_pass_validation() {
        let dir = std::env::temp_dir().join(format!("mc-demo-{}", std::process::id()));
        for task in TaskKind::ALL {
            let path = create(task, &dir.join(task.api_name())).unwrap();
            let report = dataset::inspect(&path, task, "").unwrap();
            let mut cfg = crate::project::DataConfig::default();
            dataset::suggest_mapping(&report, task, &mut cfg);
            let issues = dataset::validate(&report, task, &cfg);
            assert!(!dataset::has_errors(&issues), "{task:?}: {issues:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
