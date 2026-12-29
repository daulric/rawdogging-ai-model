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

fn truncate_at_turn_marker(text: &str) -> String {
    let lower = text.to_lowercase();
    let mut end = text.len();
    for marker in ["\nq:", "\nobs:", "\nmem:", "\nsummarize:"] {
        if let Some(idx) = lower.find(marker) {
            end = end.min(idx);
        }
    }
    text[..end].trim().to_string()
}

fn extract_reply(full: &str, prompt: &str) -> String {
    if let Some(stripped) = full.strip_prefix(prompt) {
        return truncate_at_turn_marker(stripped);
    }

    if let Some((_, after)) = full.rsplit_once("\na: ") {
        return truncate_at_turn_marker(after);
    }

    truncate_at_turn_marker(full)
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
    if r.len() < 8 || r.split_whitespace().count() < 3 {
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
                .filter(|w| w.len() >= 4 && w.chars().any(|c| c.is_alphabetic()))
                .collect();
            if obs_words.is_empty() {
                return r_lower.contains(&obs_lower);
            }
            let matched = obs_words.iter().filter(|w| r_lower.contains(**w)).count();
            matched >= obs_words.len().min(2)
        }
        _ => false,
    }
}

/// In-memory conversation state for a single CLI/chat session (forgotten on exit).
#[derive(Clone, Debug)]
pub struct ConversationMemory {
    pub summary: String,
    pub recent_turns: Vec<String>,
    pub all_turns: Vec<String>,
    pub max_recent_turns: usize,
}

impl ConversationMemory {
    pub fn new(max_recent_turns: usize) -> Self {
        Self {
            summary: String::new(),
            recent_turns: Vec::new(),
            all_turns: Vec::new(),
            max_recent_turns: max_recent_turns.max(1),
        }
    }

    pub fn clear(&mut self) {
        self.summary.clear();
        self.recent_turns.clear();
        self.all_turns.clear();
    }

    pub fn format_prompt_prefix(&self) -> String {
        let mut out = String::new();
        if !self.summary.trim().is_empty() {
            out.push_str(&format!("mem: {}\n", self.summary.trim()));
        }
        for turn in &self.recent_turns {
            out.push_str(turn);
        }
        out
    }

    pub fn push_turn(&mut self, model: &GptModel, vocab: &Vocab, user_message: &str, reply: &str, max_history_tokens: usize) {
        let turn = format!(
            "q: {}\na: {}\n",
            user_message.trim().to_lowercase(),
            reply.trim().to_lowercase()
        );

        self.all_turns.push(turn.clone());
        self.recent_turns.push(turn);
        self.compact_if_needed(model, vocab, max_history_tokens);
    }

    pub fn push_tool_turn(&mut self, model: &GptModel, vocab: &Vocab, user_message: &str, call: &ToolCall, obs: &str, reply: &str, max_history_tokens: usize) {
        let full_turn = format!(
            "q: {}\na: {}\nobs: {}\na: {}\n",
            user_message.trim().to_lowercase(),
            call.raw.to_lowercase(),
            obs.trim().to_lowercase(),
            reply.trim().to_lowercase()
        );

        self.all_turns.push(full_turn);

        let compact_turn = format!(
            "q: {} ({})\na: {}\n",
            user_message.trim().to_lowercase(),
            call.name,
            reply.trim().to_lowercase()
        );
        self.recent_turns.push(compact_turn);
        return self.compact_if_needed(model, vocab, max_history_tokens);
    }

    pub fn export_training_text(&self) -> String {
        let mut out = String::new();
        for turn in &self.all_turns {
            out.push_str(turn);
        }
        if !self.summary.trim().is_empty() {
            out.push_str(&format!("mem: {}\n", self.summary.trim()));
        }
        return out
    }

    pub fn export_session_json(&self) -> String {
        return serde_json::json!({
            "memory_summary": self.summary,
            "recent_turns": self.recent_turns,
            "all_turns": self.all_turns,
            "training_text": self.export_training_text(),
        })
        .to_string()
    }

    fn compact_if_needed(&mut self, model: &GptModel, vocab: &Vocab, max_history_tokens: usize) {
        while self.recent_turns.len() > 1 {
            let over_turns = self.recent_turns.len() > self.max_recent_turns;
            let over_tokens = vocab.encode(&self.format_prompt_prefix()).len() > max_history_tokens;
            if !over_turns && !over_tokens {
                break;
            }
            let evicted = self.recent_turns.remove(0);
            self.summary = compact_memory_turn(model, vocab, &self.summary, &evicted, 240);
        }

        // If a single turn + summary still exceeds the budget, trim the summary from the left.
        while !self.summary.is_empty() && vocab.encode(&self.format_prompt_prefix()).len() > max_history_tokens {
            if let Some((_, rest)) = self.summary.split_once("; ") {
                self.summary = rest.to_string();
            } else {
                self.summary.clear();
            }
        }
    }
}

fn compact_turn_fallback(existing_summary: &str, evicted_turn: &str, max_chars: usize) -> String {
    let mut q_part = "";
    let mut a_part = "";

    for line in evicted_turn.lines() {
        if let Some(q) = line.strip_prefix("q: ") {
            q_part = q.trim();
        } else if let Some(a) = line.strip_prefix("a: ") {
            a_part = a.trim();
        }
    }

    let snippet = if !q_part.is_empty() && !a_part.is_empty() {
        format!("{q_part} -> {a_part}")
    } else {
        evicted_turn.replace('\n', " ").trim().to_string()
    };

    let mut combined = if existing_summary.trim().is_empty() {
        snippet
    } else {
        format!("{}; {}", existing_summary.trim(), snippet)
    };

    while combined.len() > max_chars {
        if let Some((_, rest)) = combined.split_once("; ") {
            combined = rest.to_string();
        } else {
            let start = combined.len().saturating_sub(max_chars);
            combined = combined.chars().skip(start).collect();
            break;
        }
    }
    
    return combined
}

fn compact_memory_turn(model: &GptModel, vocab: &Vocab, existing_summary: &str, evicted_turn: &str, max_chars: usize) -> String {
    let prompt = if existing_summary.trim().is_empty() {
        format!("{evicted_turn}summarize: ")
    } else {
        format!("mem: {}\n{evicted_turn}summarize: ", existing_summary.trim())
    };

    if vocab.encode(&prompt).len() + 48 <= model.context {
        if let Ok(full) = model.generate_top_p(vocab, &prompt, 64, 0.35, 0.85, true) {
            let candidate = truncate_at_turn_marker(full.strip_prefix(&prompt).unwrap_or(&full));
            let words = candidate.split_whitespace().count();
            if words >= 4 && candidate.len() <= max_chars && !candidate.contains("summarize:") {
                return candidate;
            }
        }
    }

    compact_turn_fallback(existing_summary, evicted_turn, max_chars)
}

pub fn answer_with_tool(model: &GptModel, vocab: &Vocab, user_message: &str, call: ToolCall, max_steps: usize, temperature: f64, top_p: f64) -> Result<ToolRunResult, &'static str> {
    return answer_with_tool_with_history(model, vocab, "", user_message, call, max_steps, temperature, top_p)
}

pub fn answer_with_tool_with_history(model: &GptModel, vocab: &Vocab, history: &str,  user_message: &str, call: ToolCall, max_steps: usize, temperature: f64, top_p: f64) -> Result<ToolRunResult, &'static str> {
    let obs = execute_tool(&call.name, &call.arg);
    let core_prompt = format!(
        "q: {}\na: {}\nobs: {obs}\na: ",
        user_message.trim().to_lowercase(),
        call.raw
    );
    // Keep q: and obs: intact inside model.context; only prepend history if it fits.
    let core_tokens = vocab.encode(&core_prompt).len();
    let follow_prompt = if !history.is_empty()
        && core_tokens + vocab.encode(history).len() + 64 <= model.context
    {
        format!("{history}{core_prompt}")
    } else {
        core_prompt
    };
    let obs_temp = temperature.min(0.45);
    let second_full = model.generate_top_p(vocab, &follow_prompt, max_steps, obs_temp, top_p, true)?;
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

    for prefix in [
        "what is the definition of ",
        "what's the definition of ",
        "whats the definition of ",
        "what is the meaning of ",
        "what's the meaning of ",
        "whats the meaning of ",
        "definition of ",
        "meaning of ",
        "define ",
        "who is ",
        "who was ",
        "what is a ",
        "what is an ",
        "what is the ",
        "what's a ",
        "what's an ",
        "what's the ",
        "whats a ",
        "whats an ",
        "whats the ",
    ] {
        if let Some(rest) = clean.strip_prefix(prefix) {
            let mut q = rest.trim();
            for article in ["a ", "an ", "the "] {
                if let Some(stripped) = q.strip_prefix(article) {
                    q = stripped.trim();
                    break;
                }
            }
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
    return run_chat_with_history(model, vocab, "", user_message, max_steps, temperature, top_p)
}

pub fn run_chat_with_history(model: &GptModel, vocab: &Vocab, history: &str, user_message: &str, max_steps: usize, temperature: f64, top_p: f64) -> Result<ToolRunResult, &'static str> {
    // Check deterministic user intent first so the model cannot mutate numbers or queries.
    if let Some(call) = infer_tool_call(user_message) {
        return answer_with_tool_with_history(model, vocab, history, user_message, call, max_steps, temperature, top_p);
    }

    let base_prompt = format!("{history}q: {}\na: ", user_message.trim().to_lowercase());
    let first_full = model.generate_top_p(vocab, &base_prompt, max_steps, temperature, top_p, true)?;
    let first_reply = extract_reply(&first_full, &base_prompt);

    if let Some(call) = parse_tool_call(&first_reply) {
        return answer_with_tool_with_history(model, vocab, history, user_message, call, max_steps, temperature, top_p);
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

    #[test]
    fn infers_exact_math_and_truncates_turn_markers() {
        assert_eq!(
            infer_tool_call("whats 2+2"),
            Some(ToolCall {
                name: "calc".to_string(),
                arg: "2+2".to_string(),
                raw: "(calc: 2+2)".to_string(),
            })
        );
        assert_eq!(
            infer_tool_call("whats the definition of a company"),
            Some(ToolCall {
                name: "search".to_string(),
                arg: "company".to_string(),
                raw: "(search: company)".to_string(),
            })
        );
        assert_eq!(infer_tool_call("whats up?"), None);
        assert_eq!(
            truncate_at_turn_marker("the answer is 4.\nq: what else?\na: nothing"),
            "the answer is 4."
        );
    }

    #[test]
    fn conversation_memory_compacts_in_memory() {
        use crate::core::gpt::GptConfig;

        let vocab = Vocab::from_text("abcdefghijklmnopqrstuvwxyz0123456789 :;.,->?\n");
        let cfg = GptConfig {
            vocab_size: vocab.tokens.len(),
            context: 64,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            eps: 1e-5,
        };
        let model = GptModel::new(&cfg).expect("tiny gpt");

        let mut mem = ConversationMemory::new(2);
        mem.push_turn(&model, &vocab, "hi", "hello there.", 200);
        mem.push_turn(&model, &vocab, "my name is sam", "nice to meet you sam.", 200);
        mem.push_turn(&model, &vocab, "whats 2+2", "the result of 2+2 is 4.", 200);

        assert_eq!(mem.recent_turns.len(), 2);
        assert!(!mem.summary.is_empty());
        let prefix = mem.format_prompt_prefix();
        assert!(prefix.starts_with("mem: "));
        assert!(mem.export_training_text().contains("q: hi\na: hello there.\n"));
        assert!(mem.export_session_json().contains("memory_summary"));

        mem.clear();
        assert!(mem.summary.is_empty());
        assert!(mem.recent_turns.is_empty());
        assert!(mem.all_turns.is_empty());
    }
}