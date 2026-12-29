use rawdogging_ai_model::aggregation::get_data_set::{get_data_set_txt, save_to_file};
use rawdogging_ai_model::core::gpt::{
    export_gpt_weights, import_gpt_weights, sample_corpus_for_vocab, train_gpt_streaming,
    GptTrainConfig, SerializedGptModel, StreamingTokenLoader,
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

    let stream_paths = vec![
        "./data/text/conversational/chat_pairs.txt".to_string(),
        "./data/text/conversational/hf_conversational.txt".to_string(),
        "./data/text/conversational/chat_paraphrase_memory.txt".to_string(),
    ];

    // Bounded validation sample (256 KB) + bounded-RAM chunked streaming (262,144 tokens/chunk).
    let val_text = sample_corpus_for_vocab(
        &["./data/text/conversational/chat_pairs.txt".to_string()],
        256 * 1024,
    )?;
    let val_tokens = vocab.encode(&val_text);
    drop(val_text);

    let mut loader = StreamingTokenLoader::new(stream_paths, 262_144, model.context, true)?;

    let train_cfg = GptTrainConfig {
        epochs: 20,
        steps_per_epoch: 120,
        batch_size: 16,
        lr_max: 6e-5,
        lr_min: 1e-5,
        use_gpu: true,
        eval_every: 5,
        checkpoint_every: 10,
        ..GptTrainConfig::default()
    };

    println!(
        "Streaming fine-tune GPT ({} layers, d_model={}, ctx={}, params={}, chunk_tokens=262144)...",
        model.num_layers(),
        model.d_model,
        model.context,
        model.parameter_count()
    );

    train_gpt_streaming(
        &mut model,
        &mut loader,
        &vocab,
        Some(&val_tokens),
        &train_cfg,
        "conversational/gpt_chat_weights",
    )?;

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
