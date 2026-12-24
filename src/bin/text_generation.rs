use rawdogging_ai_model::aggregation::get_data_set::{get_data_set_txt, save_to_file};
use rawdogging_ai_model::core::gpt::{
    export_gpt_weights, train_gpt, GptConfig, GptModel, GptTrainConfig, Vocab,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let raw = get_data_set_txt("./data/text/combined_sentences.txt")?;
    let normalized = raw.replace("\r\n", "\n").to_lowercase();
    let vocab = Vocab::from_text(&normalized);
    let tokens = vocab.encode(&normalized);

    let model_cfg = GptConfig {
        vocab_size: vocab.len(),
        context: 32,
        d_model: 32,
        n_heads: 4,
        n_layers: 4,
        d_ff: 128,
        eps: 1e-5,
    };

    let mut model = GptModel::new(&model_cfg)?;

    let train_cfg = GptTrainConfig {
        epochs: 100,
        steps_per_epoch: 40,
        use_gpu: true,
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

    train_gpt(&mut model, &tokens, &train_cfg)?;

    let exported = export_gpt_weights(&model, &vocab);
    let weights_json = serde_json::to_string_pretty(&exported)?;
    save_to_file("gpt_weights", "json", &weights_json)?;

    println!(
        "\nGenerated text:\n{}",
        model.generate(&vocab, "the ", 160, 0.8)?
    );
    Ok(())
}
