//! **Qwen4's chat format against the release's own encoder** (`testdata/qwen4-chat-encoder-v1.json`): each
//! conversation as the release's `Qwen4Tokenizer.apply_chat_template` renders it (`tokenize=False`) and encodes it
//! (`tokenize=True`, each `EncodeSegment` on its own), generated 2026-12-10 from `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`
//! by `AutoTokenizer.from_pretrained(.., trust_remote_code=True)`. The conversations: one user turn; a system, user,
//! assistant (its outer whitespace stripped) and user; thinking off; efforts `low` and `xhigh` (the second without a
//! generation prompt); control-token spellings in a system and a user turn; two tools, a call with its result and an
//! answer; two calls answered by two results ending in `}` and a user turn; a call after text, a result ending in `}` and a second call; a tool beside a system turn with two calls (a nested argument) and two results ending in text the flat
//! string would join (`flat_differs`: re-encoding the rendered text gives other ids).
//!
//! The text is held here on every host; the ids by the ignored test, which reads the release's `tiktoken.model`.

use crate::ports::{ChatTemplateRenderer, PromptText, PromptTurn, RenderContext};
use crate::template::ModelDeclaredTemplate;
use tenta_model_formats::{JsonValue, read_hf_json};
use tenta_templates::{TemplateData, TemplateFormat, ToolCall};

const FIXTURE: &str = include_str!("../testdata/qwen4-chat-encoder-v1.json");

fn field<'a>(members: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    members
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

fn data_of(value: &JsonValue) -> TemplateData {
    match value {
        JsonValue::Object(members) => TemplateData::Map(
            members
                .iter()
                .map(|(key, value)| (key.clone(), data_of(value)))
                .collect(),
        ),
        JsonValue::Array(items) => TemplateData::List(items.iter().map(data_of).collect()),
        JsonValue::Text(text) => TemplateData::Text(text.clone()),
        JsonValue::Number(number) => {
            TemplateData::Integer(number.lexeme().parse().expect("an integer"))
        }
        JsonValue::Bool(flag) => TemplateData::Bool(*flag),
        JsonValue::Null => TemplateData::Null,
    }
}

/// One fixture conversation: its name, turns, tools, variables, whether it asks for a generation prompt, the
/// encoder's text and ids.
struct Conversation {
    name: String,
    turns: Vec<PromptTurn>,
    tools: Vec<TemplateData>,
    variables: Vec<(String, TemplateData)>,
    generation: bool,
    text: String,
    ids: Vec<u32>,
}

fn conversations() -> Vec<Conversation> {
    let fixture = read_hf_json(FIXTURE.as_bytes()).expect("the fixture");
    let chats = field(fixture.as_object().expect("an object"), "chats")
        .and_then(JsonValue::as_array)
        .expect("chats");
    chats
        .iter()
        .map(|chat| {
            let chat = chat.as_object().expect("a chat");
            let text = |key| {
                field(chat, key)
                    .and_then(JsonValue::as_text)
                    .expect("a text")
                    .to_owned()
            };
            let turns = field(chat, "messages")
                .and_then(JsonValue::as_array)
                .expect("messages")
                .iter()
                .map(|message| {
                    let message = message.as_object().expect("a message");
                    let role = field(message, "role")
                        .and_then(JsonValue::as_text)
                        .expect("a role");
                    let content = field(message, "content")
                        .and_then(JsonValue::as_text)
                        .expect("a content");
                    let calls = field(message, "tool_calls")
                        .and_then(JsonValue::as_array)
                        .map(|calls| {
                            calls
                                .iter()
                                .map(|call| {
                                    let call = call.as_object().expect("a call");
                                    let function = field(call, "function")
                                        .and_then(JsonValue::as_object)
                                        .expect("a function");
                                    ToolCall {
                                        id: field(call, "id")
                                            .and_then(JsonValue::as_text)
                                            .expect("an id")
                                            .to_owned(),
                                        name: field(function, "name")
                                            .and_then(JsonValue::as_text)
                                            .expect("a name")
                                            .to_owned(),
                                        arguments: data_of(
                                            field(function, "arguments").expect("arguments"),
                                        ),
                                    }
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    match role {
                        "tool" => PromptTurn::tool_result("tool", content),
                        "assistant" => PromptTurn::assistant_calling(content, calls),
                        _ => PromptTurn::of(role, content),
                    }
                })
                .collect();
            let tools = field(chat, "tools")
                .and_then(JsonValue::as_array)
                .map(|tools| tools.iter().map(data_of).collect())
                .unwrap_or_default();
            let variables = field(chat, "variables")
                .and_then(JsonValue::as_object)
                .map(|variables| {
                    variables
                        .iter()
                        .map(|(name, value)| (name.clone(), data_of(value)))
                        .collect()
                })
                .unwrap_or_default();
            let ids = field(chat, "ids")
                .and_then(JsonValue::as_array)
                .expect("ids")
                .iter()
                .map(|id| {
                    id.as_unsigned()
                        .ok()
                        .flatten()
                        .and_then(|id| u32::try_from(id).ok())
                        .expect("an id")
                })
                .collect();
            Conversation {
                name: text("name"),
                turns,
                tools,
                variables,
                generation: matches!(field(chat, "generation"), Some(JsonValue::Bool(true))),
                text: text("text"),
                ids,
            }
        })
        .collect()
}

fn template() -> ModelDeclaredTemplate {
    let bundle = tenta_core_types::ContentHash::new(
        tenta_core_types::SchemaId::new("test-bundle", 1).expect("schema"),
        [7; 32],
    );
    ModelDeclaredTemplate::of_format(TemplateFormat::Qwen4Chat, "", "", "<|im_end|>", bundle)
        .expect("the format renders its probe")
}

fn render(template: &ModelDeclaredTemplate, conversation: &Conversation) -> PromptText {
    let context = RenderContext {
        response_format: None,
        tools: &conversation.tools,
        variables: &conversation.variables,
    };
    let prompt = if conversation.generation {
        template.render_with(&conversation.turns, &context)
    } else {
        template
            .render_without_generation_prompt(&conversation.turns, &context)
            .map(|prompt| prompt.expect("a format renders without its generation prompt"))
    };
    prompt.unwrap_or_else(|refusal| panic!("{}: {refusal:?}", conversation.name))
}

/// **Every conversation renders to the encoder's text**, byte for byte, and its client text is content: a control
/// spelling in a turn lies inside a content range, never in the markup.
#[test]
fn qwen4s_format_renders_the_encoders_text() {
    let template = template();
    let conversations = conversations();
    assert_eq!(conversations.len(), 10);
    // the tool turns: calls with string and integer arguments, results ending in `}` before a turn's newline
    let calling = conversations
        .iter()
        .filter(|conversation| {
            conversation.name.starts_with("tool") && conversation.text.contains("<tool_call>")
        })
        .count();
    assert_eq!(calling, 4);
    for conversation in &conversations {
        let prompt = render(&template, conversation);
        assert_eq!(prompt.as_str(), conversation.text, "{}", conversation.name);
        assert!(!prompt.cuts().is_empty(), "{} is cut", conversation.name);
        if conversation.name == "markers-in-content" {
            let at = prompt
                .as_str()
                .find("<think>not a marker")
                .expect("the user's spelling");
            assert!(
                prompt
                    .content_ranges()
                    .iter()
                    .any(|range| range.start <= at && at < range.end),
                "a client's marker spelling is content"
            );
        }
    }
}

/// **A contradiction of the thinking controls, an image and a tools field are answered as the encoder answers**: the
/// conflict refused, an image refused by name (the model is served as text), tools read.
#[test]
fn qwen4s_format_refuses_what_its_encoder_refuses() {
    let template = template();
    let turns = [PromptTurn::of("user", "x")];
    let variables = [
        ("enable_thinking".to_owned(), TemplateData::Bool(false)),
        (
            "reasoning_effort".to_owned(),
            TemplateData::Text("low".to_owned()),
        ),
    ];
    let context = RenderContext {
        response_format: None,
        tools: &[],
        variables: &variables,
    };
    assert!(template.render_with(&turns, &context).is_err());
    let unknown = [("add_vision_id".to_owned(), TemplateData::Bool(true))];
    let context = RenderContext {
        response_format: None,
        tools: &[],
        variables: &unknown,
    };
    assert!(template.render_with(&turns, &context).is_err());
    assert_eq!(
        ModelDeclaredTemplate::format_reasoning("qwen4-chat"),
        Some(("<think>,</think>", "high"))
    );
    assert_eq!(ModelDeclaredTemplate::format_reasoning("jinja"), None);
}

/// **Every conversation encodes to the encoder's ids, token for token**: the format's cuts read by the release's
/// tokenizer (the tiktoken road of the release door), each piece on its own, markers parsed only in the markup.
#[test]
#[ignore = "reads the release's tiktoken.model from the test-models directory"]
fn qwen4s_format_encodes_to_the_encoders_ids() {
    let directory = tenta_test_models::path("mlx/Qwen4-35B-A3B-oQ4e-mtp");
    let document = tenta_model_formats::read_release_tokenizer(std::path::Path::new(&directory))
        .expect("the release's tokenizer");
    let mut original = tenta_tokenizer::TokenizerConstruction::prepare(
        document,
        tenta_tokenizer::TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: tenta_tokenizer::VocabularyLimits::default(),
        },
    );
    assert!(tenta_tokenizer::Tokenizer::from_admitted_document(
        &mut original
    ));
    let tokenizer = original.tokenizer().expect("a tokenizer");
    let template = template();
    let mut flat_differs = 0;
    for conversation in conversations() {
        let prompt = render(&template, &conversation);
        let ids = tokenizer
            .encode_prompt(&prompt, tenta_tokenizer::AddedTokens::None)
            .expect("an encode");
        assert_eq!(ids, conversation.ids, "{}", conversation.name);
        let flat = tokenizer
            .encode_prompt(
                &PromptText::markup(prompt.as_str()),
                tenta_tokenizer::AddedTokens::None,
            )
            .expect("an encode");
        flat_differs += usize::from(flat != conversation.ids);
    }
    // the flat string reads two of them otherwise: a client's markers, and a result joined to its turn's newline
    assert_eq!(flat_differs, 2);
}
