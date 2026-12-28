pub mod calc;
pub mod search;
pub mod time;

use std::io::Write;

use crate::core::gpt::{GptModel, Vocab};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub arg: String,
    pub raw: String,
}

#[derive(Clone, Debug)]
pub struct ToolRunResult {
    pub tool_call: Option<ToolCall>,
    pub observation: Option<String>,
    pub reply: String,
}

pub fn parse_tool_call(text: &str) -> Option<ToolCall> {
    let lower = text.to_lowercase();
    for (prefix, name) in [("(search:", "search"), ("(calc:", "calc")] {
        if let Some(start) = lower.find(prefix) {
            let rest = &text[start + prefix.len()..];
            if let Some(end) = rest.find(')') {
                let arg = rest[..end].trim().to_string();
                let raw = text[start..start + prefix.len() + end + 1].to_string();
                return Some(ToolCall {
                    name: name.to_string(),
                    arg,
                    raw,
                });
            }
        }
    }
    if let Some(start) = lower.find("(time)") {
        return Some(ToolCall {
            name: "time".to_string(),
            arg: String::new(),
            raw: text[start..start + 6].to_string(),
        });
    }
    return None
}

pub fn execute_tool(name: &str, arg: &str) -> String {
    return match name {
        "search" => {
            let q = arg.trim();
            if !q.is_empty() {
                println!("\x1b[90mTool[search]> Searching the internet for \"{q}\"...\x1b[0m");
                let _ = std::io::stdout().flush();
            }
            search::search(arg)
        }
        "calc" => calc::eval_math(arg).unwrap_or_else(|e| format!("calc error: {e}")),
        "time" => time::current_time_str(),
        _ => format!("unknown tool \"{name}\""),
    }
}

fn extract_reply(full: &str, prompt: &str) -> String {
    if let Some(stripped) = full.strip_prefix(prompt) {
        return stripped.trim().to_string();
    }

    if let Some((_, after)) = full.rsplit_once("\na: ") {
        return after.trim().to_string();
    }

    return full.trim().to_string()
}


fn capitalize_sentences(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cap_next = true;
    for ch in text.chars() {
        if cap_next && ch.is_ascii_alphabetic() {
            out.push(ch.to_ascii_uppercase());
            cap_next = false;
        } else {
            out.push(ch);
            if matches!(ch, '.' | '!' | '?') {
                cap_next = true;
            } else if !ch.is_whitespace() {
                cap_next = false;
            }
        }
    }
    out
}

fn ensure_sentence_end(text: &str) -> String {
    let t = text.trim();
    if t.is_empty() {
        return String::new();
    }
    if t.ends_with(['.', '!', '?']) {
        t.to_string()
    } else {
        format!("{t}.")
    }
}

/// Formats a tool observation into a clean, grammatical sentence using the tool's data.
pub fn format_tool_sentence(call: &ToolCall, obs: &str) -> String {
    let obs_trim = obs.trim();
    let arg_trim = call.arg.trim();

    match call.name.as_str() {
        "calc" => {
            if let Some(err) = obs_trim.strip_prefix("calc error:") {
                let err_clean = err.trim().trim_end_matches('.');
                if arg_trim.is_empty() {
                    format!("I could not calculate that expression because of an error: {err_clean}.")
                } else {
                    format!("I could not calculate \"{arg_trim}\" because of an error: {err_clean}.")
                }
            } else if arg_trim.is_empty() {
                format!("The answer is {obs_trim}.")
            } else {
                format!("The result of {arg_trim} is {obs_trim}.")
            }
        }
        "time" => {
            if obs_trim.is_empty() || obs_trim == "unknown time" {
                "I could not determine the current time.".to_string()
            } else {
                format!("It is currently {obs_trim}.")
            }
        }
        "search" => {
            if obs_trim.starts_with("search error:")
                || obs_trim.starts_with("no wikipedia results")
                || obs_trim.starts_with("empty search query")
            {
                let err_clean = obs_trim.trim_end_matches('.');
                if arg_trim.is_empty() {
                    format!("I could not complete the search: {err_clean}.")
                } else {
                    format!("I could not find information about \"{arg_trim}\": {err_clean}.")
                }
            } else {
                let sentence = ensure_sentence_end(&capitalize_sentences(obs_trim));
                if sentence.split_whitespace().count() < 3 && !arg_trim.is_empty() {
                    format!("Here is what I found for {arg_trim}: {sentence}")
                } else {
                    sentence
                }
            }
        }
        _ => ensure_sentence_end(&capitalize_sentences(obs_trim)),
    }
}

fn contains_exact_token(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '-')
        .any(|tok| tok.trim_end_matches('.') == needle.trim_end_matches('.'))
}

/// Checks whether the model's generated reply is a proper sentence that faithfully
/// uses the data returned by the tool.
pub fn reply_uses_tool_data(call: &ToolCall, obs: &str, reply: &str) -> bool {
    let r = reply.trim();
    if r.len() < 8 || !r.ends_with(['.', '!', '?']) || r.split_whitespace().count() < 3 {
        return false;
    }
    let r_lower = r.to_lowercase();
    let obs_lower = obs.trim().to_lowercase();

    match call.name.as_str() {
        "calc" => {
            if obs_lower.starts_with("calc error:") {
                return false;
            }
            contains_exact_token(&r_lower, &obs_lower)
        }
        "time" => {
            if obs_lower.is_empty() || obs_lower == "unknown time" {
                return false;
            }
            let time_part = obs_lower.split(',').next().unwrap_or(&obs_lower).trim();
            !time_part.is_empty() && r_lower.contains(time_part)
        }
        "search" => {
            if obs_lower.starts_with("search error:")
                || obs_lower.starts_with("no wikipedia results")
                || obs_lower.starts_with("empty search query")
            {
                return false;
            }
            let obs_words: Vec<&str> = obs_lower
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.len() >= 4)
                .collect();
            if obs_words.is_empty() {
                return r_lower.contains(&obs_lower);
            }
            let matched = obs_words.iter().filter(|w| r_lower.contains(**w)).count();
            matched >= 2 && matched * 2 >= obs_words.len().min(6)
        }
        _ => false,
    }
}

pub fn answer_with_tool(model: &GptModel, vocab: &Vocab, user_message: &str, call: ToolCall, max_steps: usize, temperature: f64, top_p: f64) -> Result<ToolRunResult, &'static str> {
    let obs = execute_tool(&call.name, &call.arg);
    let follow_prompt = format!("q: {}\na: {}\nobs: {obs}\na: ", user_message.trim(), call.raw);
    let second_full = model.generate_top_p(vocab, &follow_prompt, max_steps, temperature, top_p, true)?;
    let model_reply = extract_reply(&second_full, &follow_prompt);

    let final_reply = if reply_uses_tool_data(&call, &obs, &model_reply) {
        ensure_sentence_end(&capitalize_sentences(&model_reply))
    } else {
        format_tool_sentence(&call, &obs)
    };

    return Ok(ToolRunResult {
        tool_call: Some(call),
        observation: Some(obs),
        reply: final_reply,
    })
}

pub fn infer_tool_call(user_message: &str) -> Option<ToolCall> {
    let trimmed = user_message.trim();
    let lower = trimmed.to_lowercase();
    let clean = lower.trim_end_matches(['?', '.', '!']).trim();

    if matches!(
        clean,
        "what time is it"
            | "what's the time"
            | "whats the time"
            | "current time"
            | "tell me the time"
            | "time"
    ) || clean.starts_with("what time is it ")
    {
        return Some(ToolCall {
            name: "time".to_string(),
            arg: String::new(),
            raw: "(time)".to_string(),
        });
    }

    for prefix in [
        "calculate ",
        "compute ",
        "eval ",
        "evaluate ",
        "what is ",
        "what's ",
        "whats ",
    ] {
        if let Some(rest) = clean.strip_prefix(prefix) {
            let expr = rest.trim();
            let has_digit = expr.chars().any(|c| c.is_ascii_digit());
            let has_op = expr.chars().any(|c| matches!(c, '+' | '-' | '*' | '/' | '%'));
            let only_math = expr
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '*' | '/' | '%' | '(' | ')' | '.' | ' '));
            if has_digit && (has_op || prefix == "calculate " || prefix == "compute ") && only_math {
                return Some(ToolCall {
                    name: "calc".to_string(),
                    arg: expr.to_string(),
                    raw: format!("(calc: {expr})"),
                });
            }
        }
    }

    for prefix in ["search for ", "search ", "look up ", "find info about ", "wiki "] {
        if let Some(rest) = clean.strip_prefix(prefix) {
            let q = rest.trim();
            if !q.is_empty() {
                return Some(ToolCall {
                    name: "search".to_string(),
                    arg: q.to_string(),
                    raw: format!("(search: {q})"),
                });
            }
        }
    }

    return None
}

pub fn run_chat_with_tools(model: &GptModel, vocab: &Vocab, user_message: &str, max_steps: usize, temperature: f64, top_p: f64) -> Result<ToolRunResult, &'static str> {
    run_chat_with_history(model, vocab, "", user_message, max_steps, temperature, top_p)
}

pub fn run_chat_with_history(model: &GptModel, vocab: &Vocab, history: &str, user_message: &str, max_steps: usize, temperature: f64, top_p: f64) -> Result<ToolRunResult, &'static str> {
    let base_prompt = format!("{history}q: {}\na: ", user_message.trim().to_lowercase());
    let first_full = model.generate_top_p(vocab, &base_prompt, max_steps, temperature, top_p, true)?;
    let first_reply = extract_reply(&first_full, &base_prompt);

    if let Some(call) = parse_tool_call(&first_reply).or_else(|| infer_tool_call(user_message)) {
        return answer_with_tool(model, vocab, user_message, call, max_steps, temperature, top_p);
    }

    return Ok(ToolRunResult {
        tool_call: None,
        observation: None,
        reply: first_reply,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_executes_tools() {
        assert_eq!(
            parse_tool_call("let me check (search: yellowstone park)"),
            Some(ToolCall {
                name: "search".to_string(),
                arg: "yellowstone park".to_string(),
                raw: "(search: yellowstone park)".to_string(),
            })
        );
        assert_eq!(
            parse_tool_call("(calc: 24 * 17)"),
            Some(ToolCall {
                name: "calc".to_string(),
                arg: "24 * 17".to_string(),
                raw: "(calc: 24 * 17)".to_string(),
            })
        );
        assert_eq!(
            parse_tool_call("(time)"),
            Some(ToolCall {
                name: "time".to_string(),
                arg: String::new(),
                raw: "(time)".to_string(),
            })
        );
        assert_eq!(execute_tool("calc", "(10 + 5) * 3"), "45");
        assert_eq!(execute_tool("calc", "24 * 17"), "408");
    }

    #[test]
    fn formats_and_validates_tool_sentences() {
        let calc_call = ToolCall {
            name: "calc".to_string(),
            arg: "24 * 17".to_string(),
            raw: "(calc: 24 * 17)".to_string(),
        };
        assert_eq!(
            format_tool_sentence(&calc_call, "408"),
            "The result of 24 * 17 is 408."
        );
        assert!(reply_uses_tool_data(&calc_call, "408", "the answer is 408."));
        assert!(!reply_uses_tool_data(
            &calc_call,
            "408",
            "\"the garden cats around 8 and 24,001."
        ));

        let time_call = ToolCall {
            name: "time".to_string(),
            arg: String::new(),
            raw: "(time)".to_string(),
        };
        assert_eq!(
            format_tool_sentence(&time_call, "10:05 am, friday dec 25"),
            "It is currently 10:05 am, friday dec 25."
        );
        assert!(!reply_uses_tool_data(&time_call, "10:05 am, friday dec 25", "1."));

        let search_call = ToolCall {
            name: "search".to_string(),
            arg: "venus".to_string(),
            raw: "(search: venus)".to_string(),
        };
        assert_eq!(
            format_tool_sentence(
                &search_call,
                "venus is the second planet from the sun. it has no liquid water."
            ),
            "Venus is the second planet from the sun. It has no liquid water."
        );
        assert!(!reply_uses_tool_data(
            &search_call,
            "venus is the second planet from the sun.",
            "there's any work is."
        ));
    }
}