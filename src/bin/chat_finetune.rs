use rawdogging_ai_model::aggregation::get_data_set::{get_data_set_txt, save_to_file};
use rawdogging_ai_model::core::gpt::{
    export_gpt_weights, import_gpt_weights, train_gpt_with_checkpoints, GptTrainConfig,
    SerializedGptModel,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Always fine-tune from the clean pretrained base so repeated runs don't compound drift.
    let base_weights = if std::path::Path::new("./out/natural_language/gpt_weights.json").exists() {
        "./out/natural_language/gpt_weights.json"
    } else {
        "./out/gpt_weights.json"
    };
    println!("Loading base weights from {base_weights}...");
    let weights_raw = get_data_set_txt(base_weights)?;
    let serialized: SerializedGptModel = serde_json::from_str(&weights_raw)?;
    let (mut model, vocab) = import_gpt_weights(&serialized)?;

    let chat_raw = get_data_set_txt("./data/text/chat_pairs.txt")?;
    let mut normalized = chat_raw.replace("\r\n", "\n").to_lowercase();

    // Gently interleave paraphrase/memory examples (~3% of tokens) across the middle
    // so the trailing 50k validation split stays representative of general chat_pairs.
    if std::path::Path::new("./data/text/chat_paraphrase_memory.txt").exists() {
        let extra_raw = get_data_set_txt("./data/text/chat_paraphrase_memory.txt")?;
        let extra_norm = extra_raw.replace("\r\n", "\n").to_lowercase();
        let chunks: Vec<&str> = normalized.split("\nq: ").collect();
        if chunks.len() > 20 {
            let insert_every = (chunks.len() / 20).max(1);
            let mut mixed = String::with_capacity(normalized.len() + extra_norm.len() * 20);
            for (i, chunk) in chunks.iter().enumerate() {
                if i > 0 {
                    mixed.push_str("\nq: ");
                }
                mixed.push_str(chunk);
                if i > 0 && i + 10 < chunks.len() && i % insert_every == 0 {
                    mixed.push('\n');
                    mixed.push_str(&extra_norm);
                }
            }
            normalized = mixed;
        }
    }

    let tokens = vocab.encode(&normalized);

    let train_cfg = GptTrainConfig {
        epochs: 10,
        steps_per_epoch: 80,
        batch_size: 16,
        lr_max: 6e-5,
        lr_min: 1e-5,
        use_gpu: true,
        eval_every: 5,
        checkpoint_every: 10,
        ..GptTrainConfig::default()
    };

    println!(
        "Fine-tuning GPT ({} layers, d_model={}, ctx={}, params={}) on {} chat chars...",
        model.num_layers(),
        model.d_model,
        model.context,
        model.parameter_count(),
        tokens.len()
    );

    train_gpt_with_checkpoints(&mut model, &tokens, &train_cfg, Some(&vocab))?;

    let exported = export_gpt_weights(&model, &vocab);
    let weights_json = serde_json::to_string_pretty(&exported)?;
    save_to_file("conversational/gpt_chat_weights", "json", &weights_json)?;

    println!("\nSample Q/A responses:");
    for q in [
        "hello, how are you?",
        "what are you doing today?",
        "where is the station?",
    ] {
        let prompt = format!("q: {}\na: ", q);
        println!(
            "  {}",
            model.generate_top_p(&vocab, &prompt, 120, 0.7, 0.9, true)?
        );
    }
    Ok(())
}
