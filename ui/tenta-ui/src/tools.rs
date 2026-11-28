// =============================================================================
// File: tools.rs
// Description: The tools the chat can offer a model and run itself: the current time and arithmetic.
// Example: let out = tools::run("calculate", r#"{"expression":"2*(3+4)"}"#); // Ok("14")
// =============================================================================

use serde_json::{Value, json};

/// The tool declarations sent to the engine in the OpenAI `tools` shape.
pub fn definitions() -> Value {
    json!([
        { "type": "function", "function": {
            "name": "current_time",
            "description": "The current date and time in UTC, as an ISO 8601 string.",
            "parameters": { "type": "object", "properties": {}, "required": [] } } },
        { "type": "function", "function": {
            "name": "calculate",
            "description": "Evaluates an arithmetic expression with + - * / % ^ and parentheses, and returns the number.",
            "parameters": { "type": "object", "properties": { "expression": { "type": "string", "description": "For example 12.5 * (3 + 4)" } }, "required": ["expression"] } } },
    ])
}

/// Runs one tool. A refusal is returned as text for the model to read, never as a failure of the chat.
pub fn run(name: &str, arguments: &str) -> String {
    let args: Value = serde_json::from_str(arguments).unwrap_or(Value::Null);
    match name {
        "current_time" => now_iso(),
        "calculate" => match args["expression"].as_str() {
            Some(text) => match evaluate(text) {
                Ok(value) => format_number(value),
                Err(why) => format!("error: {why}"),
            },
            None => "error: the argument `expression` is required".to_owned(),
        },
        other => format!("error: there is no tool named `{other}`"),
    }
}

fn format_number(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 { format!("{}", value as i64) } else { format!("{value}") }
}

fn now_iso() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    iso_from_unix(secs)
}

/// Days since 1970-01-01 to a calendar date (the proleptic Gregorian civil-from-days algorithm).
fn iso_from_unix(secs: u64) -> String {
    let (days, rest) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rest / 3600, rest % 3600 / 60, rest % 60)
}

/// Recursive descent over `+ - * / % ^`, unary minus and parentheses.
pub fn evaluate(text: &str) -> Result<f64, String> {
    let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    if chars.is_empty() {
        return Err("the expression is empty".into());
    }
    if chars.len() > 200 {
        return Err("the expression is longer than 200 characters".into());
    }
    let mut parser = Parser { chars: &chars, at: 0, depth: 0 };
    let value = parser.sum()?;
    if parser.at != chars.len() {
        return Err(format!("unexpected `{}` at position {}", chars[parser.at], parser.at + 1));
    }
    if value.is_finite() { Ok(value) } else { Err("the result is not a finite number".into()) }
}

struct Parser<'a> {
    chars: &'a [char],
    at: usize,
    depth: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    fn sum(&mut self) -> Result<f64, String> {
        let mut left = self.product()?;
        while let Some(op @ ('+' | '-')) = self.peek() {
            self.at += 1;
            let right = self.product()?;
            left = if op == '+' { left + right } else { left - right };
        }
        Ok(left)
    }

    fn product(&mut self) -> Result<f64, String> {
        let mut left = self.power()?;
        while let Some(op @ ('*' | '/' | '%')) = self.peek() {
            self.at += 1;
            let right = self.power()?;
            if op != '*' && right == 0.0 {
                return Err("division by zero".into());
            }
            left = match op { '*' => left * right, '/' => left / right, _ => left % right };
        }
        Ok(left)
    }

    fn power(&mut self) -> Result<f64, String> {
        let base = self.unary()?;
        if self.peek() == Some('^') {
            self.at += 1;
            let exponent = self.power()?;
            return Ok(base.powf(exponent));
        }
        Ok(base)
    }

    fn unary(&mut self) -> Result<f64, String> {
        if self.peek() == Some('-') {
            self.at += 1;
            return Ok(-self.unary()?);
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some('(') => {
                self.depth += 1;
                if self.depth > 32 {
                    return Err("parentheses are nested more than 32 deep".into());
                }
                self.at += 1;
                let value = self.sum()?;
                if self.peek() != Some(')') {
                    return Err("a closing parenthesis is missing".into());
                }
                self.at += 1;
                self.depth -= 1;
                Ok(value)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => {
                let start = self.at;
                while self.peek().is_some_and(|c| c.is_ascii_digit() || c == '.') {
                    self.at += 1;
                }
                let number: String = self.chars[start..self.at].iter().collect();
                number.parse::<f64>().map_err(|_| format!("`{number}` is not a number"))
            }
            Some(c) => Err(format!("unexpected `{c}` at position {}", self.at + 1)),
            None => Err("the expression ends too early".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_follows_precedence_and_associativity() {
        assert_eq!(evaluate("2+3*4"), Ok(14.0));
        assert_eq!(evaluate("2*(3+4)"), Ok(14.0));
        assert_eq!(evaluate("2^3^2"), Ok(512.0));
        assert_eq!(evaluate("-3+5"), Ok(2.0));
        assert_eq!(evaluate("10 % 4 + 12.5 / 5"), Ok(4.5));
    }

    #[test]
    fn bad_input_is_refused_with_a_reason() {
        for (text, needle) in [("1/0", "division"), ("2+", "ends too early"), ("(1+2", "parenthesis"), ("a+1", "unexpected"), ("", "empty"), ("1..2", "not a number")] {
            let why = evaluate(text).unwrap_err();
            assert!(why.contains(needle), "{text}: {why}");
        }
        assert!(evaluate(&"(".repeat(40)).is_err());
        assert!(evaluate("9^9^9^9").is_err(), "an overflowing result is not a number");
    }

    #[test]
    fn the_tools_answer_the_model_in_text() {
        assert_eq!(run("calculate", r#"{"expression":"6*7"}"#), "42");
        assert!(run("calculate", "{}").starts_with("error"));
        assert!(run("nope", "{}").contains("no tool named"));
        let time = run("current_time", "{}");
        assert!(time.len() == 20 && time.ends_with('Z'), "{time}");
    }

    #[test]
    fn dates_come_out_right() {
        assert_eq!(iso_from_unix(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_from_unix(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(iso_from_unix(1_792_498_947), "2026-10-20T12:22:27Z");
    }
}
