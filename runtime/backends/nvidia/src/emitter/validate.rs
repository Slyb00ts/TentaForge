// =============================================================================
// File: validate.rs
// Description: The numerics rule of ADR-0059, decision 6: every IEEE floating-point arithmetic
//              instruction carries an explicit rounding modifier, so the driver's compiler may neither
//              contract nor reassociate, and a float atomic add (whose order is not fixed) is refused.
//              The text is split into statements first, so a label, a second instruction on the same
//              line, braces, a predicate with spaces or a comment cannot hide an instruction.
// Example: check_rounding("add.rn.f32 %f1, %f2, %f3;")
// =============================================================================

/// The first instruction that breaks the rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundingViolation {
    /// 1-based line of the statement's first character.
    pub line: usize,
    pub text: String,
}

const ARITHMETIC: [&str; 8] = ["add", "sub", "mul", "fma", "mad", "div", "sqrt", "rcp"];
const FLOAT_TYPES: [&str; 7] = ["f16", "f16x2", "bf16", "bf16x2", "f32", "f32x2", "f64"];
const ROUNDING: [&str; 4] = ["rn", "rz", "rm", "rp"];

/// Removes `//` and `/* */` comments, keeping newlines so line numbers stay true.
fn without_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, chars.peek()) {
            ('/', Some('/')) => {
                while let Some(&n) = chars.peek() {
                    if n == '\n' {
                        break;
                    }
                    chars.next();
                }
            }
            ('/', Some('*')) => {
                chars.next();
                let mut previous = ' ';
                for n in chars.by_ref() {
                    if n == '\n' {
                        out.push('\n');
                    }
                    if previous == '*' && n == '/' {
                        break;
                    }
                    previous = n;
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// Drops leading `label:` prefixes and a `@pred` / `@!pred` guard (spaces allowed after `@`).
fn instruction(statement: &str) -> &str {
    let mut s = statement.trim();
    loop {
        let end = s
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
            .unwrap_or(s.len());
        if end > 0 && s[end..].starts_with(':') && !s[end..].starts_with("::") {
            s = s[end + 1..].trim_start();
        } else {
            break;
        }
    }
    if let Some(rest) = s.strip_prefix('@') {
        let rest = rest.trim_start().trim_start_matches('!').trim_start();
        let guard_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        s = rest[guard_end..].trim_start();
    }
    s
}

/// Checks every instruction of `text`.
///
/// # Errors
/// The first arithmetic instruction on a float type without `.rn`, `.rz`, `.rm`, `.rp` or `.approx`, or a float
/// `atom` / `red` add.
pub fn check_rounding(text: &str) -> Result<(), RoundingViolation> {
    let clean = without_comments(text);
    let mut line = 1usize;
    let mut statement = String::new();
    let mut statement_line = 1usize;
    let flush = |statement: &mut String, at: usize| -> Result<(), RoundingViolation> {
        let body = instruction(statement);
        let opcode = body.split(char::is_whitespace).next().unwrap_or("");
        let mut parts = opcode.split('.');
        let base = parts.next().unwrap_or("");
        let modifiers: Vec<&str> = parts.collect();
        let is_float = modifiers.iter().any(|m| FLOAT_TYPES.contains(m));
        let broken = if ARITHMETIC.contains(&base) {
            // an estimate says what it is, and has no mode
            let states = |m: &&str| ROUNDING.contains(m) || *m == "approx";
            is_float && !modifiers.iter().any(states)
        } else {
            matches!(base, "atom" | "red") && is_float && modifiers.contains(&"add")
        };
        let result = if broken {
            Err(RoundingViolation {
                line: at,
                text: body.to_string(),
            })
        } else {
            Ok(())
        };
        statement.clear();
        result
    };
    for c in clean.chars() {
        match c {
            ';' | '{' | '}' => flush(&mut statement, statement_line)?,
            _ => {
                if statement.trim().is_empty() {
                    statement_line = line;
                }
                statement.push(c);
            }
        }
        if c == '\n' {
            line += 1;
        }
    }
    flush(&mut statement, statement_line)
}
