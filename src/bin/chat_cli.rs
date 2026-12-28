use std::io::{self, Write};
use std::path::Path;

use rawdogging_ai_model::aggregation::get_data_set::get_data_set_txt;
use rawdogging_ai_model::core::gpt::{import_gpt_weights, SerializedGptModel};
use rawdogging_ai_model::tools::{answer_with_tool, run_chat_with_history, ToolCall};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let weights_path = if Path::new("./out/gpt_chat_weights.json").exists() {
        "./out/gpt_chat_weights.json"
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
    println!("Commands: /search <query> | /calc <expr> | /time | /clear | /quit");

    let mut history_turns: Vec<String> = Vec::new();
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
            history_turns.clear();
            println!("Conversation history cleared.");
            continue;
        }

        if let Some(q) = input.strip_prefix("/search ") {
            let call = ToolCall {
                name: "search".to_string(),
                arg: q.to_string(),
                raw: format!("(search: {q})"),
            };
            let res = answer_with_tool(&model, &vocab, &format!("search {q}"), call, 140, 0.7, 0.9)?;
            if let Some(obs) = res.observation {
                println!("\x1b[90mTool[search: {q}]> {obs}\x1b[0m");
            }
            println!("GPT> {}", res.reply);
            continue;
        }

        if let Some(expr) = input.strip_prefix("/calc ") {
            let call = ToolCall {
                name: "calc".to_string(),
                arg: expr.to_string(),
                raw: format!("(calc: {expr})"),
            };
            let res = answer_with_tool(&model, &vocab, &format!("calculate {expr}"), call, 100, 0.7, 0.9)?;
            if let Some(obs) = res.observation {
                println!("Tool[calc]> {obs}");
            }
            println!("GPT> {}", res.reply);
            continue;
        }

        if input == "/time" {
            let call = ToolCall {
                name: "time".to_string(),
                arg: String::new(),
                raw: "(time)".to_string(),
            };
            let res = answer_with_tool(&model, &vocab, "what time is it?", call, 100, 0.7, 0.9)?;
            if let Some(obs) = res.observation {
                println!("Tool[time]> {obs}");
            }
            println!("GPT> {}", res.reply);
            continue;
        }

        let mut history = String::new();
        for turn in &history_turns {
            history.push_str(turn);
        }
        let res = run_chat_with_history(&model, &vocab, &history, input, 140, 0.7, 0.9)?;
        if let (Some(call), Some(obs)) = (res.tool_call, res.observation) {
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

        history_turns.push(format!(
            "q: {}\na: {}\n",
            input.to_lowercase(),
            res.reply.to_lowercase()
        ));
        while !history_turns.is_empty() {
            let joined: String = history_turns.iter().cloned().collect();
            if vocab.encode(&joined).len() <= max_history_tokens {
                break;
            }
            history_turns.remove(0);
        }
    }

    Ok(())
}
