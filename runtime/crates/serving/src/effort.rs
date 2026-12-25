//! **The reasoning effort a client names, and what a model's chat template makes of it** (`reasoning_effort` of the
//! chat-completions shape). A client sends one of seven words to every model; a template knows some of them, only a
//! switch, or nothing, and one of its own refuses the rest. What each word becomes is read off the template once, by
//! rendering it, never from a list of models.

use tenta_templates::TemplateData;

use crate::error::{ServingRefusal, ServingResult};

/// The words clients send, from no thinking to the most. `off` is read as `none`.
const WORDS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// The variable a template reads a word from.
pub(crate) const EFFORT: &str = "reasoning_effort";

/// The variable a template switches its thinking by.
pub(crate) const SWITCH: &str = "enable_thinking";

/// A word no template defines: what a template that checks its word refuses, and one that does not renders as it renders
/// any word it has no meaning for.
const UNDEFINED: &str = "undefined-effort";

/// **What a template knows of a request's effort.**
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Efforts {
    /// The words of [`WORDS`] behind the first that it takes, as places there, ascending.
    takes: Vec<usize>,
    /// Its own word for no thinking.
    off: Option<&'static str>,
    /// Whether it reads [`SWITCH`].
    switch: bool,
}

/// What one of [`WORDS`] becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Becomes {
    /// A word the template takes, its thinking on.
    Word(&'static str),
    /// The template's thinking on, where it has a switch and no words.
    On,
    /// The template's thinking off, by its switch.
    Off,
    /// The template's thinking off, by its own word.
    OffWord(&'static str),
    /// The answer begun behind the thought by the server, at the prompt's end, the template at the least it knows.
    ThoughtClosed(Option<&'static str>),
    /// Nothing: the template thinks at no word's bidding.
    Nothing,
}

impl Efforts {
    /// Reads them off a template: which of the two variables it `reads`, whether it `quotes` a word, and what it `renders`
    /// for a word, `None` where it refuses it.
    pub(crate) fn of(
        reads: impl Fn(&str) -> bool,
        quotes: impl Fn(&str) -> bool,
        renders: impl Fn(&str) -> Option<String>,
    ) -> Self {
        let mut efforts = Self {
            switch: reads(SWITCH),
            ..Self::default()
        };
        if reads(EFFORT) {
            let undefined = renders(UNDEFINED);
            // a template that refuses nothing renders a word it has no meaning for as it renders any such word
            let takes = |word: &str| {
                renders(word).is_some_and(|text| undefined.as_ref() != Some(&text) || quotes(word))
            };
            let taken = { WORDS.iter().enumerate().skip(1) }.filter(|(_, word)| takes(word));
            efforts.takes = taken.map(|(at, _)| at).collect();
            efforts.off = ["none", "off"].into_iter().find(|word| takes(word));
        }
        efforts
    }

    /// What `word` becomes: itself where the template takes it, else the nearest it takes, the higher of two as near; for
    /// `none`, the thinking off by whatever the template has for it. `None` for a word outside [`WORDS`].
    fn becomes(&self, word: &str) -> Option<Becomes> {
        let word = if word == "off" { "none" } else { word };
        let asked = WORDS.iter().position(|known| *known == word)?;
        let takes = |at: Option<&usize>| at.and_then(|at| WORDS.get(*at)).copied();
        if asked == 0 {
            return Some(match self.off {
                _ if self.switch => Becomes::Off,
                Some(off) => Becomes::OffWord(off),
                None => Becomes::ThoughtClosed(takes(self.takes.first())),
            });
        }
        let nearest =
            { self.takes.iter() }.min_by_key(|at| (at.abs_diff(asked), std::cmp::Reverse(**at)));
        Some(match takes(nearest) {
            Some(word) => Becomes::Word(word),
            None if self.switch => Becomes::On,
            None => Becomes::Nothing,
        })
    }

    /// **`variables` as the template takes them**: the effort a client named written as [`Self::becomes`] says, beside the
    /// switch the client set itself, if it did. A word outside [`WORDS`] reaches a template that `defines` it.
    ///
    /// # Errors
    ///
    /// A word nobody defines, and `none` beside a switch the client turned on.
    pub(crate) fn told(
        &self,
        variables: &mut Vec<(String, TemplateData)>,
        defines: impl FnOnce(&str) -> bool,
    ) -> ServingResult<()> {
        let Some(word) = asked(variables).map(str::to_owned) else {
            return Ok(());
        };
        let Some(becomes) = self.becomes(&word) else {
            if defines(&word) {
                return Ok(());
            }
            return Err(ServingRefusal::ChatTemplateLacks {
                field: EFFORT.to_owned(),
                reason: format!(
                    "`{word}` is no reasoning effort: it is one of {}",
                    WORDS.join(", ")
                ),
            });
        };
        let (word, thinks) = match becomes {
            Becomes::Word(word) => (Some(word), self.switch.then_some(true)),
            Becomes::On => (None, Some(true)),
            Becomes::Off => (None, Some(false)),
            Becomes::OffWord(word) => (Some(word), None),
            Becomes::ThoughtClosed(least) => (least, None),
            Becomes::Nothing => (None, None),
        };
        variables.retain(|(name, _)| name != EFFORT);
        variables.extend(word.map(|word| (EFFORT.to_owned(), TemplateData::Text(word.to_owned()))));
        if let Some(thinks) = thinks {
            match variables.iter().find(|(name, _)| name == SWITCH) {
                None => variables.push((SWITCH.to_owned(), TemplateData::Bool(thinks))),
                Some((_, TemplateData::Bool(true))) if !thinks => {
                    return Err(ServingRefusal::ChatTemplateLacks {
                        field: EFFORT.to_owned(),
                        reason: "`none` asks for no thinking and `enable_thinking` of `chat_template_kwargs` for \
                                 thinking; send one of the two"
                            .to_owned(),
                    });
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// Whether the server has to end the thought of a request with `variables`, or begin its reply: it asks for no
    /// thinking, and the template has no word and no switch for that.
    pub(crate) fn closes_the_thought(&self, variables: &[(String, TemplateData)]) -> bool {
        asked(variables)
            .and_then(|word| self.becomes(word))
            .is_some_and(|becomes| matches!(becomes, Becomes::ThoughtClosed(_)))
    }

    /// What every word becomes, for the start line and the documentation: `none:off,minimal:low,…`.
    pub(crate) fn line(&self) -> String {
        let became = WORDS.iter().map(|word| {
            let became = match self.becomes(word) {
                Some(Becomes::Word(word) | Becomes::OffWord(word)) => word,
                Some(Becomes::On) => "on",
                Some(Becomes::Off) => "off",
                Some(Becomes::ThoughtClosed(_)) => "no-thought",
                Some(Becomes::Nothing) | None => "nothing",
            };
            format!("{word}:{became}")
        });
        became.collect::<Vec<_>>().join(",")
    }
}

/// The effort `variables` name, where they name one by a word.
fn asked(variables: &[(String, TemplateData)]) -> Option<&str> {
    let named = variables.iter().find(|(name, _)| name == EFFORT);
    named.and_then(|(_, value)| value.as_text())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The efforts of a template that reads `reads` and takes `words`; one that `checks` refuses every other word.
    fn efforts(reads: &[&str], words: &[&str], checks: bool) -> Efforts {
        Efforts::of(
            |name| reads.contains(&name),
            |word| words.contains(&word),
            |word| match words.contains(&word) {
                true => Some(format!("effort {word}")),
                false => (!checks).then(|| "effort".to_owned()),
            },
        )
    }

    /// **Every word a client sends becomes something on every kind of template**: a word the template takes stays, one
    /// between two goes to the nearest and the higher of two as near, `none` goes to the switch, else the template's own
    /// word, else the prompt's end, and a template that ignores a word it does not know is read like one that refuses it.
    ///
    /// **Mutation caught.** The lower of two as near; the switch behind the word for `none`; a word a template ignores
    /// taken for one it knows.
    #[test]
    fn every_word_becomes_what_the_template_has_for_it() {
        let both: &[&str] = &[EFFORT, SWITCH];
        for (reads, words, checks, line) in [
            (
                &[EFFORT][..],
                &["low", "high", "max"][..],
                true,
                "none:no-thought,minimal:low,low:low,medium:high,high:high,xhigh:max,max:max",
            ),
            (
                both,
                &["low", "medium", "xhigh"],
                true,
                "none:off,minimal:low,low:low,medium:medium,high:xhigh,xhigh:xhigh,max:xhigh",
            ),
            (
                &[EFFORT],
                &["none", "high"],
                false,
                "none:none,minimal:high,low:high,medium:high,high:high,xhigh:high,max:high",
            ),
            (
                &[SWITCH],
                &[],
                false,
                "none:off,minimal:on,low:on,medium:on,high:on,xhigh:on,max:on",
            ),
            (
                &[],
                &[],
                false,
                "none:no-thought,minimal:nothing,low:nothing,medium:nothing,high:nothing,xhigh:nothing,max:nothing",
            ),
        ] {
            assert_eq!(
                efforts(reads, words, checks).line(),
                line,
                "{reads:?} {words:?}"
            );
        }
    }

    /// **What a client set itself stands**: its switch beside a word, its variables of other names; `none` beside a switch
    /// turned on is refused, and so is a word nobody defines, where one the template takes as its own reaches it.
    #[test]
    fn the_clients_own_variables_stand_beside_the_word() {
        let text = |name: &str, word: &str| (name.to_owned(), TemplateData::Text(word.to_owned()));
        let flag = |name: &str, on| (name.to_owned(), TemplateData::Bool(on));
        let knows = efforts(&[EFFORT, SWITCH], &["low", "high"], false);
        let told = |sent: &[(String, TemplateData)]| {
            let mut variables = sent.to_vec();
            knows
                .told(&mut variables, |word| word == "turbo")
                .map(|()| variables)
        };
        let kept = flag("preserve_thinking", true);
        for (sent, reach) in [
            (vec![], vec![]),
            (vec![flag(SWITCH, false)], vec![flag(SWITCH, false)]),
            (
                vec![kept.clone(), text(EFFORT, "medium")],
                vec![kept, text(EFFORT, "high"), flag(SWITCH, true)],
            ),
            (
                vec![flag(SWITCH, false), text(EFFORT, "max")],
                vec![flag(SWITCH, false), text(EFFORT, "high")],
            ),
            (vec![text(EFFORT, "none")], vec![flag(SWITCH, false)]),
            (
                vec![text(EFFORT, "off"), flag(SWITCH, false)],
                vec![flag(SWITCH, false)],
            ),
            (vec![text(EFFORT, "turbo")], vec![text(EFFORT, "turbo")]),
        ] {
            assert_eq!(told(&sent).expect("told"), reach, "{sent:?}");
        }
        for (sent, says) in [
            (
                vec![text(EFFORT, "loud")],
                "none, minimal, low, medium, high, xhigh, max",
            ),
            (
                vec![text(EFFORT, "none"), flag(SWITCH, true)],
                "send one of the two",
            ),
        ] {
            let refusal = told(&sent).expect_err("refused");
            assert_eq!(refusal.http_status(), 400);
            let body = crate::wire::write_chat_refusal(&refusal);
            assert!(body.contains(says) && body.contains(EFFORT), "{body}");
        }
    }
}
