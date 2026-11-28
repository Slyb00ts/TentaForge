// =============================================================================
// File: artifacts.rs
// Description: Finds previewable results (HTML pages, SVG images) inside a model's answer.
// Example: let found = extract("```html\n<h1>Hi</h1>\n```");
// =============================================================================

//! A result is previewed only when the model fenced it as `html` or `svg`. The preview itself is
//! served from its own route with a sandboxing CSP (see `server.rs`); this module only finds the text.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    pub kind: &'static str,
    pub content: String,
}

const MIN_LEN: usize = 16;

pub fn extract(answer: &str) -> Vec<Found> {
    let mut found = Vec::new();
    let mut rest = answer;
    while let Some(open) = rest.find("```") {
        let after = &rest[open + 3..];
        let Some(line_end) = after.find('\n') else { break };
        let lang = after[..line_end].trim().to_ascii_lowercase();
        let body = &after[line_end + 1..];
        let Some(close) = body.find("```") else { break };
        let code = body[..close].trim_end_matches('\n');
        let kind = match lang.as_str() {
            "html" if code.contains('<') => Some("html"),
            "svg" if code.contains("<svg") => Some("svg"),
            "xml" if code.trim_start().starts_with("<svg") => Some("svg"),
            _ => None,
        };
        if let Some(kind) = kind.filter(|_| code.len() >= MIN_LEN) {
            found.push(Found { kind, content: code.to_owned() });
        }
        rest = &body[close + 3..];
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_html_and_svg_fences_and_ignores_other_code() {
        let text = "intro\n```html\n<!doctype html><h1>Hi</h1>\n```\ntext\n```rust\nfn main() {}\n```\n```svg\n<svg viewBox=\"0 0 1 1\"></svg>\n```";
        let found = extract(text);
        assert_eq!(found.iter().map(|f| f.kind).collect::<Vec<_>>(), ["html", "svg"]);
        assert!(found[0].content.starts_with("<!doctype"));
    }

    #[test]
    fn an_unterminated_fence_while_streaming_is_not_an_artifact() {
        assert!(extract("```html\n<h1>Half a page").is_empty());
        assert!(extract("```html\n<b>x</b>\n```").is_empty(), "too short to be a page");
    }
}
