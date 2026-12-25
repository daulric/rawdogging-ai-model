use rawdogging_ai_model::aggregation::get_data_set::{get_data_set_txt, save_to_file};
use rawdogging_ai_model::core::gpt::{
    export_gpt_weights, import_gpt_weights, train_gpt_with_checkpoints, GptTrainConfig,
    SerializedGptModel,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let weights_raw = get_data_set_txt("./out/gpt_weights.json")?;
    let serialized: SerializedGptModel = serde_json::from_str(&weights_raw)?;
    let (mut model, vocab) = import_gpt_weights(&serialized)?;

    let chat_raw = get_data_set_txt("./data/text/chat_pairs.txt")?;
    let normalized = chat_raw.replace("\r\n", "\n").to_lowercase();
    let tokens = vocab.encode(&normalized);

    let train_cfg = GptTrainConfig {
        epochs: 40,
        steps_per_epoch: 100,
        batch_size: 16,
        lr_max: 3e-4,
        lr_min: 3e-5,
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
    save_to_file("gpt_chat_weights", "json", &weights_json)?;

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
