use std::env;
use std::path::Path;

use rawdogging_ai_model::aggregation::get_data_set::{get_data_set_txt, save_to_file};
use rawdogging_ai_model::core::gpt::{
    export_gpt_weights, import_gpt_weights, train_gpt_with_checkpoints, GptConfig, GptModel,
    GptTrainConfig, SerializedGptModel, Vocab,
};

struct CliArgs {
    data_paths: Vec<String>,
    epochs: usize,
    steps_per_epoch: usize,
    batch_size: usize,
    grad_accum_steps: usize,
    context: usize,
    lr_max: f64,
    lr_min: f64,
    use_gpu: bool,
    resume: bool,
    top_k: Option<usize>,
    bpe_vocab: Option<usize>,
    d_model: usize,
    n_heads: usize,
    n_layers: usize,
    d_ff: usize,
    out_name: String,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            data_paths: vec![
                "./data/text/conversational_corpus.txt".to_string(),
                "./data/text/gutenberg_sentences.txt".to_string(),
                "./data/text/chat_pairs.txt".to_string(),
            ],
            epochs: 100,
            steps_per_epoch: 40,
            batch_size: 8,
            grad_accum_steps: 1,
            context: 1024,
            lr_max: 1e-3,
            lr_min: 1e-4,
            use_gpu: true,
            resume: false,
            top_k: Some(40),
            bpe_vocab: None,
            d_model: 128,
            n_heads: 8,
            n_layers: 4,
            d_ff: 512,
            out_name: "natural_language/gpt_weights".to_string(),
        }
    }
}

fn parse_args() -> Result<CliArgs, Box<dyn std::error::Error>> {
    let mut cfg = CliArgs::default();
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--data" => {
                i += 1;
                let val = args.get(i).ok_or("missing value for --data")?;
                cfg.data_paths = val
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--epochs" => {
                i += 1;
                cfg.epochs = args.get(i).ok_or("missing value for --epochs")?.parse()?;
            }
            "--steps" => {
                i += 1;
                cfg.steps_per_epoch = args.get(i).ok_or("missing value for --steps")?.parse()?;
            }
            "--batch-size" => {
                i += 1;
                cfg.batch_size = args.get(i).ok_or("missing value for --batch-size")?.parse()?;
            }
            "--grad-accum" => {
                i += 1;
                cfg.grad_accum_steps = args.get(i).ok_or("missing value for --grad-accum")?.parse()?;
            }
            "--context" => {
                i += 1;
                cfg.context = args.get(i).ok_or("missing value for --context")?.parse()?;
            }
            "--lr-max" => {
                i += 1;
                cfg.lr_max = args.get(i).ok_or("missing value for --lr-max")?.parse()?;
            }
            "--lr-min" => {
                i += 1;
                cfg.lr_min = args.get(i).ok_or("missing value for --lr-min")?.parse()?;
            }
            "--top-k" => {
                i += 1;
                let k: usize = args.get(i).ok_or("missing value for --top-k")?.parse()?;
                cfg.top_k = (k > 0).then_some(k);
            }
            "--bpe" => {
                i += 1;
                let v: usize = args.get(i).ok_or("missing value for --bpe")?.parse()?;
                cfg.bpe_vocab = (v > 0).then_some(v);
            }
            "--d-model" => {
                i += 1;
                cfg.d_model = args.get(i).ok_or("missing value for --d-model")?.parse()?;
            }
            "--n-heads" => {
                i += 1;
                cfg.n_heads = args.get(i).ok_or("missing value for --n-heads")?.parse()?;
            }
            "--n-layers" => {
                i += 1;
                cfg.n_layers = args.get(i).ok_or("missing value for --n-layers")?.parse()?;
            }
            "--d-ff" => {
                i += 1;
                cfg.d_ff = args.get(i).ok_or("missing value for --d-ff")?.parse()?;
            }
            "--out" => {
                i += 1;
                cfg.out_name = args.get(i).ok_or("missing value for --out")?.to_string();
            }
            "--resume" => cfg.resume = true,
            "--cpu" => cfg.use_gpu = false,
            other => {
                return Err(format!("unknown argument: {other}").into());
            }
        }
        i += 1;
    }

    Ok(cfg)
}

fn load_combined_corpus(paths: &[String]) -> Result<String, Box<dyn std::error::Error>> {
    let mut combined = String::new();
    for path in paths {
        if !Path::new(path).exists() {
            eprintln!("Skipping missing corpus file: {}", path);
            continue;
        }
        let raw = get_data_set_txt(path)?;
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&raw);
    }

    if combined.is_empty() {
        return Err("no valid corpus files found".into());
    }

    Ok(combined.replace("\r\n", "\n").to_lowercase())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_args()?;
    let normalized = load_combined_corpus(&cli.data_paths)?;

    let resume_path = if Path::new("./out/natural_language/gpt_weights.json").exists() {
        Some("./out/natural_language/gpt_weights.json")
    } else if Path::new("./out/gpt_weights.json").exists() {
        Some("./out/gpt_weights.json")
    } else {
        None
    };
    let (mut model, vocab) = if cli.resume && resume_path.is_some() {
        let p = resume_path.unwrap();
        println!("Resuming from {p}...");
        let weights_raw = get_data_set_txt(p)?;
        let serialized: SerializedGptModel = serde_json::from_str(&weights_raw)?;
        import_gpt_weights(&serialized)?
    } else {
        let vocab = if let Some(bpe_size) = cli.bpe_vocab {
            println!("Training BPE vocab (target={bpe_size})...");
            Vocab::train_bpe(&normalized, bpe_size)
        } else {
            Vocab::from_text(&normalized)
        };
        let model_cfg = GptConfig {
            vocab_size: vocab.len(),
            context: cli.context,
            d_model: cli.d_model,
            n_heads: cli.n_heads,
            n_layers: cli.n_layers,
            d_ff: cli.d_ff,
            eps: 1e-5,
        };
        (GptModel::new(&model_cfg)?, vocab)
    };

    let tokens = vocab.encode(&normalized);

    let train_cfg = GptTrainConfig {
        epochs: cli.epochs,
        steps_per_epoch: cli.steps_per_epoch,
        batch_size: cli.batch_size,
        grad_accum_steps: cli.grad_accum_steps,
        lr_max: cli.lr_max,
        lr_min: cli.lr_min,
        use_gpu: cli.use_gpu,
        eval_every: 10,
        checkpoint_every: 10,
        ..GptTrainConfig::default()
    };

    println!(
        "GPT: {} layers, d_model={}, context={}, vocab={}, params={}, corpus_tokens={}",
        model.num_layers(),
        model.d_model,
        model.context,
        vocab.len(),
        model.parameter_count(),
        tokens.len()
    );

    train_gpt_with_checkpoints(&mut model, &tokens, &train_cfg, Some(&vocab))?;

    let exported = export_gpt_weights(&model, &vocab);
    let weights_json = serde_json::to_string_pretty(&exported)?;
    save_to_file(&cli.out_name, "json", &weights_json)?;

    println!("\nSample completed sentences:");
    for seed in ["the ", "i think ", "she was ", "do you "] {
        println!(
            "  -> {}",
            model.generate_with_sampling(&vocab, seed, 140, 0.7, cli.top_k, 0.9, true)?
        );
    }

    println!("\nSample conversational replies:");
    for q in ["hello, how are you?", "what are you doing today?"] {
        let prompt = format!("q: {}\na: ", q);
        println!(
            "  {}",
            model.generate_with_sampling(&vocab, &prompt, 140, 0.7, cli.top_k, 0.9, true)?
        );
    }
    Ok(())
}
