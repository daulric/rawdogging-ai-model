use std::io::{self, Write};
use std::path::Path;

use rawdogging_ai_model::aggregation::get_data_set::get_data_set_txt;
use rawdogging_ai_model::core::gpt::{import_gpt_weights, SerializedGptModel};
use rawdogging_ai_model::tools::{
    answer_with_tool_with_history, run_chat_with_history, ConversationMemory, ToolCall,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let weights_path = if Path::new("./out/conversational/gpt_chat_weights.json").exists() {
        "./out/conversational/gpt_chat_weights.json"
    } else if Path::new("./out/gpt_chat_weights.json").exists() {
        "./out/gpt_chat_weights.json"
    } else if Path::new("./out/natural_language/gpt_weights.json").exists() {
        "./out/natural_language/gpt_weights.json"
    } else {
        "./out/gpt_weights.json"
    };

    println!("Loading weights from {weights_path}...");
    let raw = get_data_set_txt(weights_path)?;
    let serialized: SerializedGptModel = serde_json::from_str(&raw)?;
    let (model, vocab) = import_gpt_weights(&serialized)?;
    println!(
        "Loaded GPT ({} layers, d_model={}, ctx={}, params={}).",
        model.num_layers(),
        model.d_model,
        model.context,
        model.parameter_count()
    );
    println!("Commands: /search <query> | /calc <expr> | /time | /memory | /export [name] | /clear | /quit");

    let mut memory = ConversationMemory::new(4);
    let max_history_tokens = model.context.saturating_sub(64);
    let stdin = io::stdin();
    loop {
        print!("\nYou> ");
        io::stdout().flush()?;
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/quit" || input == "/exit" {
            break;
        }
        if input == "/clear" {
            memory.clear();
            println!("Conversation memory cleared.");
            continue;
        }
        if input == "/memory" {
            if memory.summary.is_empty() && memory.recent_turns.is_empty() {
                println!("Memory is empty.");
            } else {
                if !memory.summary.is_empty() {
                    println!("Summary: {}", memory.summary);
                }
                println!("Recent turns: {}", memory.recent_turns.len());
            }
            continue;
        }

        if input == "/export" || input.starts_with("/export ") {
            if memory.all_turns.is_empty() {
                println!("Nothing to export yet.");
                continue;
            }
            let base = input
                .strip_prefix("/export")
                .unwrap_or("")
                .trim()
                .trim_end_matches(".txt")
                .trim_end_matches(".json");
            let stem = if base.is_empty() { "chat_export" } else { base };
            let txt_path = format!("./out/conversational/{stem}.txt");
            let json_path = format!("./out/conversational/{stem}.json");
            std::fs::create_dir_all("./out/conversational")?;
            std::fs::write(&txt_path, memory.export_training_text())?;
            std::fs::write(&json_path, memory.export_session_json())?;
            println!("Exported {} turns to {txt_path} and {json_path}.", memory.all_turns.len());
            continue;
        }

        let history = memory.format_prompt_prefix();

        if let Some(q) = input.strip_prefix("/search ") {
            let call = ToolCall {
                name: "search".to_string(),
                arg: q.to_string(),
                raw: format!("(search: {q})"),
            };
            let user_q = format!("search {q}");
            let res = answer_with_tool_with_history(
                &model,
                &vocab,
                &history,
                &user_q,
                call.clone(),
                140,
                0.7,
                0.9,
            )?;
            let obs_str = res.observation.as_deref().unwrap_or("");
            if let Some(ref obs) = res.observation {
                println!("\x1b[90mTool[search: {q}]> {obs}\x1b[0m");
            }
            println!("GPT> {}", res.reply);
            memory.push_tool_turn(&model, &vocab, &user_q, &call, obs_str, &res.reply, max_history_tokens);
            continue;
        }

        if let Some(expr) = input.strip_prefix("/calc ") {
            let call = ToolCall {
                name: "calc".to_string(),
                arg: expr.to_string(),
                raw: format!("(calc: {expr})"),
            };
            let user_q = format!("calculate {expr}");
            let res = answer_with_tool_with_history(
                &model,
                &vocab,
                &history,
                &user_q,
                call.clone(),
                100,
                0.7,
                0.9,
            )?;
            let obs_str = res.observation.as_deref().unwrap_or("");
            if let Some(ref obs) = res.observation {
                println!("Tool[calc]> {obs}");
            }
            println!("GPT> {}", res.reply);
            memory.push_tool_turn(&model, &vocab, &user_q, &call, obs_str, &res.reply, max_history_tokens);
            continue;
        }

        if input == "/time" {
            let call = ToolCall {
                name: "time".to_string(),
                arg: String::new(),
                raw: "(time)".to_string(),
            };
            let user_q = "what time is it?";
            let res = answer_with_tool_with_history(
                &model,
                &vocab,
                &history,
                user_q,
                call.clone(),
                100,
                0.7,
                0.9,
            )?;
            let obs_str = res.observation.as_deref().unwrap_or("");
            if let Some(ref obs) = res.observation {
                println!("Tool[time]> {obs}");
            }
            println!("GPT> {}", res.reply);
            memory.push_tool_turn(&model, &vocab, user_q, &call, obs_str, &res.reply, max_history_tokens);
            continue;
        }

        let res = run_chat_with_history(&model, &vocab, &history, input, 140, 0.7, 0.9)?;
        if let (Some(ref call), Some(ref obs)) = (&res.tool_call, &res.observation) {
            let line = if call.arg.trim().is_empty() {
                format!("Tool[{}]> {obs}", call.name)
            } else {
                format!("Tool[{}: {}]> {obs}", call.name, call.arg.trim())
            };
            if call.name == "search" {
                println!("\x1b[90m{line}\x1b[0m");
            } else {
                println!("{line}");
            }
        }
        println!("GPT> {}", res.reply);

        if let Some(ref call) = res.tool_call {
            let obs_str = res.observation.as_deref().unwrap_or("");
            memory.push_tool_turn(&model, &vocab, input, call, obs_str, &res.reply, max_history_tokens);
        } else {
            memory.push_turn(&model, &vocab, input, &res.reply, max_history_tokens);
        }
    }

    Ok(())
}
