use rawdogging_ai_model::aggregation::get_data_set::{get_data_set_txt, save_to_file};
use rawdogging_ai_model::core::gpt::{
    export_gpt_weights, train_gpt_with_checkpoints, GptConfig, GptModel, GptTrainConfig, Vocab,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let raw = get_data_set_txt("./data/text/conversational_corpus.txt")?;
    let normalized = raw.replace("\r\n", "\n").to_lowercase();
    let vocab = Vocab::from_text(&normalized);
    let tokens = vocab.encode(&normalized);

    let model_cfg = GptConfig {
        vocab_size: vocab.len(),
        context: 1024,
        d_model: 128,
        n_heads: 8,
        n_layers: 4,
        d_ff: 512,
        eps: 1e-5,
    };

    let mut model = GptModel::new(&model_cfg)?;

    let train_cfg = GptTrainConfig {
        epochs: 100,
        steps_per_epoch: 80,
        batch_size: 8,
        lr_max: 1e-3,
        lr_min: 1e-4,
        use_gpu: true,
        eval_every: 10,
        checkpoint_every: 10,
        ..GptTrainConfig::default()
    };

    println!(
        "GPT: {} layers, d_model={}, n_heads={}, d_ff={}, context={}, vocab={}, params={}",
        model.num_layers(),
        model_cfg.d_model,
        model_cfg.n_heads,
        model_cfg.d_ff,
        model_cfg.context,
        vocab.len(),
        model.parameter_count()
    );

    train_gpt_with_checkpoints(&mut model, &tokens, &train_cfg, Some(&vocab))?;

    let exported = export_gpt_weights(&model, &vocab);
    let weights_json = serde_json::to_string_pretty(&exported)?;
    save_to_file("gpt_weights", "json", &weights_json)?;

    println!("\nSample completed sentences:");
    for seed in ["the ", "i think ", "she was ", "do you "] {
        println!(
            "  -> {}",
            model.generate_top_p(&vocab, seed, 140, 0.7, 0.9, true)?
        );
    }

    println!("\nSample conversational replies:");
    for q in ["hello, how are you?", "what are you doing today?"] {
        let prompt = format!("q: {}\na: ", q);
        println!(
            "  {}",
            model.generate_top_p(&vocab, &prompt, 140, 0.7, 0.9, true)?
        );
    }
    Ok(())
}
