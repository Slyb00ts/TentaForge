// =============================================================================
// File: date.rs
// Description: The one date a rendering may read, today's as the caller hands it, and the `strftime` directives a chat
//              template formats it with (Muse Glimmer's `strftime_now('%Y-%m-%d')`).
// Example: let today = TemplateDate::of_unix_seconds(1_797_638_400); assert_eq!(today.format("%Y-%m-%d")?, "2026-12-19");
// =============================================================================

//! **A rendering reads no clock.** The caller hands it a date ([`crate::RenderOptions::with_today`]): the server its
//! UTC calendar date at the request's rendering, a test a fixed one. A template reads it only through `strftime_now`,
//! and a request's own `current_date` (`none` included) comes before it wherever the template asks for one first.

/// **A calendar date** of the proleptic Gregorian calendar, as `strftime_now` formats it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemplateDate {
    year: i32,
    month: u8,
    day: u8,
}

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Monday first, as `strftime`'s `%u` counts.
const WEEKDAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

impl TemplateDate {
    /// The date, where it is one (years 1 to 9999, a month's own days).
    #[must_use]
    pub fn new(year: i32, month: u8, day: u8) -> Option<Self> {
        let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
        let days = match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 if leap => 29,
            2 => 28,
            _ => return None,
        };
        ((1..=9999).contains(&year) && (1..=days).contains(&day)).then_some(Self {
            year,
            month,
            day,
        })
    }

    /// **The UTC calendar date of a Unix time** (days since 1970-01-01, Howard Hinnant's `civil_from_days`).
    #[must_use]
    pub fn of_unix_seconds(seconds: i64) -> Self {
        let days = seconds.div_euclid(86_400);
        let shifted = days + 719_468;
        let era = shifted.div_euclid(146_097);
        let of_era = shifted.rem_euclid(146_097);
        let year_of_era = (of_era - of_era / 1460 + of_era / 36_524 - of_era / 146_096) / 365;
        let day_of_year = of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
        let shifted_month = (5 * day_of_year + 2) / 153;
        let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
        let month = if shifted_month < 10 {
            shifted_month + 3
        } else {
            shifted_month - 9
        };
        let year = year_of_era + era * 400 + i64::from(month <= 2);
        Self {
            year: i32::try_from(year).unwrap_or(i32::MAX),
            month: u8::try_from(month).unwrap_or(1),
            day: u8::try_from(day).unwrap_or(1),
        }
    }

    /// **Today's UTC calendar date**, as the system clock reads it now (a clock before 1970 reads as 1970-01-01).
    #[must_use]
    pub fn today() -> Self {
        let seconds = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| {
                i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
            });
        Self::of_unix_seconds(seconds)
    }

    /// The day of the week, Monday 0.
    fn weekday(self) -> usize {
        // 1970-01-01 was a Thursday (3)
        let (month, year) = if self.month <= 2 {
            (i64::from(self.month) + 9, i64::from(self.year) - 1)
        } else {
            (i64::from(self.month) - 3, i64::from(self.year))
        };
        let era = year.div_euclid(400);
        let year_of_era = year.rem_euclid(400);
        let day_of_year = (153 * month + 2) / 5 + i64::from(self.day) - 1;
        let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
        let days = era * 146_097 + day_of_era - 719_468;
        usize::try_from((days + 3).rem_euclid(7)).unwrap_or(0)
    }

    /// **The date written by a `strftime` format**: `%Y` `%m` `%d` `%y` `%e` `%B` `%b` `%A` `%a` `%j` and `%%`, as C's
    /// `strftime` writes them in the C locale; any other directive is the refusal's text.
    ///
    /// # Errors
    ///
    /// The directive this build does not write (a time of day, a zone or a locale's), or a format ending in `%`.
    pub fn format(self, format: &str) -> Result<String, String> {
        let mut out = String::with_capacity(format.len() + 16);
        let mut characters = format.chars();
        while let Some(character) = characters.next() {
            if character != '%' {
                out.push(character);
                continue;
            }
            let month = MONTHS
                .get(usize::from(self.month).saturating_sub(1))
                .copied()
                .unwrap_or("");
            let weekday = WEEKDAYS.get(self.weekday()).copied().unwrap_or("");
            match characters.next() {
                Some('Y') => out.push_str(&format!("{:04}", self.year)),
                Some('m') => out.push_str(&format!("{:02}", self.month)),
                Some('d') => out.push_str(&format!("{:02}", self.day)),
                Some('e') => out.push_str(&format!("{:2}", self.day)),
                Some('y') => out.push_str(&format!("{:02}", self.year.rem_euclid(100))),
                Some('B') => out.push_str(month),
                Some('b') => out.push_str(month.get(..3).unwrap_or(month)),
                Some('A') => out.push_str(weekday),
                Some('a') => out.push_str(weekday.get(..3).unwrap_or(weekday)),
                Some('j') => out.push_str(&format!("{:03}", self.day_of_year())),
                Some('%') => out.push('%'),
                Some(other) => {
                    return Err(format!(
                        "`%{other}`, a directive a date of this build does not write"
                    ));
                }
                None => return Err("a format that ends in `%`".to_owned()),
            }
        }
        Ok(out)
    }

    fn day_of_year(self) -> u16 {
        (1..self.month)
            .map(|month| {
                (28..=31)
                    .rev()
                    .find(|day| Self::new(self.year, month, *day).is_some())
                    .map_or(28, u16::from)
            })
            .sum::<u16>()
            + u16::from(self.day)
    }
}

#[cfg(test)]
mod tests {
    use super::TemplateDate;

    /// **The calendar and the directives**: Unix days to dates across leap days and the epoch, the weekday, and each
    /// directive as C's `strftime` writes it.
    ///
    /// **Mutation caught:** a month off by one, a leap year missed, the weekday shifted, or `%e` zero-padded.
    #[test]
    fn dates_and_directives_are_cs() {
        let date = |seconds| TemplateDate::of_unix_seconds(seconds);
        assert_eq!(date(0), TemplateDate::new(1970, 1, 1).expect("a date"));
        assert_eq!(date(-1), TemplateDate::new(1969, 12, 31).expect("a date"));
        assert_eq!(
            date(951_782_400),
            TemplateDate::new(2000, 2, 29).expect("a date")
        );
        assert_eq!(
            date(1_797_638_400),
            TemplateDate::new(2026, 12, 19).expect("a date")
        );
        assert_eq!(
            date(1_797_724_799),
            TemplateDate::new(2026, 12, 19).expect("a date")
        );
        let day = TemplateDate::new(2026, 12, 19).expect("a date");
        assert_eq!(day.format("%Y-%m-%d").as_deref(), Ok("2026-12-19"));
        assert_eq!(
            day.format("%A %a %B %b %y %j %e %%").as_deref(),
            Ok("Saturday Sat December Dec 26 353 19 %")
        );
        let first = TemplateDate::new(2024, 3, 1).expect("a date");
        assert_eq!(
            first.format("%a %d %b %Y, %e, %j").as_deref(),
            Ok("Fri 01 Mar 2024,  1, 061")
        );
        assert_eq!(date(0).format("%A").as_deref(), Ok("Thursday"));
        assert!(day.format("%H:%M").is_err());
        assert!(day.format("50%").is_err());
        assert!(TemplateDate::new(2026, 2, 29).is_none());
        assert!(TemplateDate::new(2026, 13, 1).is_none());
    }
}
