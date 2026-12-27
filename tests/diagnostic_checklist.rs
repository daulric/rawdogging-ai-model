use rawdogging_ai_model::core::gpu::GpuGptTrainer;
use rawdogging_ai_model::core::gpt::{
    sample_top_k_top_p, GptConfig, GptModel, GptOptimizer, Vocab,
};

fn argmax(slice: &[f64]) -> usize {
    slice
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
fn section_1_loss_and_data_pipeline_sanity() {
    let text = "the quick brown fox jumps over the lazy dog.";
    let vocab = Vocab::from_text(text);
    let tokens = vocab.encode(text);

    // 1. Tokenizer Round-Trip
    let decoded = vocab.decode(&tokens);
    assert_eq!(decoded, text, "Tokenizer round-trip failed");

    // 2. Target Shift Check & Vocab Bounds
    let inputs = &tokens[0..tokens.len() - 1];
    let targets = &tokens[1..tokens.len()];
    assert_eq!(inputs.len(), targets.len());
    for i in 0..inputs.len() {
        assert_eq!(inputs[i], tokens[i]);
        assert_eq!(targets[i], tokens[i + 1]);
        assert!(inputs[i] < vocab.len());
        assert!(targets[i] < vocab.len());
    }

    // 3. Initial Loss Baseline ~ ln(vocab_size)
    let cfg = GptConfig {
        vocab_size: vocab.len(),
        context: 64,
        d_model: 64,
        n_heads: 4,
        n_layers: 2,
        d_ff: 256,
        eps: 1e-5,
    };
    let model = GptModel::new(&cfg).unwrap();
    let init_loss = model.sequence_loss(inputs, targets).unwrap();
    let expected = (vocab.len() as f64).ln();
    println!(
        "[Section 1] vocab_size={}, ln(vocab_size)={:.4}, init_loss={:.4}",
        vocab.len(),
        expected,
        init_loss
    );
    assert!(init_loss.is_finite());
    assert!(
        (init_loss - expected).abs() < 1.0,
        "Initial loss {init_loss} too far from ln(vocab_size)={expected}"
    );
}

#[test]
fn section_2_single_sequence_overfit_cpu_and_greedy_recall() {
    let text = "the quick brown fox jumps."; // 26 chars
    let vocab = Vocab::from_text(text);
    let tokens = vocab.encode(text);
    let inputs = &tokens[0..tokens.len() - 1];
    let targets = &tokens[1..tokens.len()];

    let cfg = GptConfig {
        vocab_size: vocab.len(),
        context: 32,
        d_model: 48,
        n_heads: 4,
        n_layers: 2,
        d_ff: 192,
        eps: 1e-5,
    };
    let mut model = GptModel::new(&cfg).unwrap();
    let mut opt = GptOptimizer::new(&model, 1e-2, 0.0);

    let mut loss = model.sequence_loss(inputs, targets).unwrap();
    for step in 0..300 {
        model.zero_grad();
        loss = model.accumulate_sequence_grad(inputs, targets).unwrap();
        model.scale_and_clip_grads(1.0, 1.0);
        opt.step(&mut model).unwrap();
        if loss < 0.005 {
            println!("[Section 2 CPU] converged at step {step}, loss={loss:.6}");
            break;
        }
    }
    assert!(loss < 0.05, "CPU overfit loss did not drop near zero: {loss}");

    // Greedy decoding from first 4 tokens ("the ")
    let mut gen_ids = tokens[..4].to_vec();
    for _ in 4..tokens.len() {
        let logits = model.next_logits(&gen_ids).unwrap();
        gen_ids.push(argmax(&logits));
    }
    let recalled = vocab.decode(&gen_ids);
    println!("[Section 2 CPU] greedy recall: {:?}", recalled);
    assert_eq!(recalled, text, "CPU greedy recall failed");
}

#[test]
fn section_2_single_sequence_overfit_gpu_and_greedy_recall() {
    let text = "the quick brown fox jumps."; // 26 chars
    let vocab = Vocab::from_text(text);
    let tokens = vocab.encode(text);
    let seq_len = tokens.len() - 1;
    let inputs_u32: Vec<u32> = tokens[0..seq_len].iter().map(|&x| x as u32).collect();
    let targets_u32: Vec<u32> = tokens[1..tokens.len()].iter().map(|&x| x as u32).collect();

    let cfg = GptConfig {
        vocab_size: vocab.len(),
        context: seq_len,
        d_model: 48,
        n_heads: 4,
        n_layers: 2,
        d_ff: 192,
        eps: 1e-5,
    };
    let mut model = GptModel::new(&cfg).unwrap();
    let Some(mut gpu) = GpuGptTrainer::try_new(&model, 1, 1e-2, 0.0, 1.0) else {
        println!("[Section 2 GPU] No GPU available, skipping GPU test");
        return;
    };

    let mut loss = 0.0;
    for step in 0..300 {
        loss = gpu.train_step(&inputs_u32, &targets_u32, 1e-2).unwrap();
        if loss < 0.005 {
            println!("[Section 2 GPU] converged at step {step}, loss={loss:.6}");
            break;
        }
    }
    gpu.sync_weights_to_model(&mut model);
    assert!(loss < 0.05, "GPU overfit loss did not drop near zero: {loss}");

    let mut gen_ids = tokens[..4].to_vec();
    for _ in 4..tokens.len() {
        let logits = model.next_logits(&gen_ids).unwrap();
        gen_ids.push(argmax(&logits));
    }
    let recalled = vocab.decode(&gen_ids);
    println!("[Section 2 GPU] greedy recall: {:?}", recalled);
    assert_eq!(recalled, text, "GPU greedy recall failed");
}

#[test]
fn section_3_backward_pass_and_finite_diff_audit() {
    let cfg = GptConfig {
        vocab_size: 8,
        context: 6,
        d_model: 8,
        n_heads: 2,
        n_layers: 1,
        d_ff: 16,
        eps: 1e-5,
    };
    let mut model = GptModel::new(&cfg).unwrap();

    // Non-zero initialization check
    assert!(model.token_embedding.iter().any(|&w| w != 0.0));
    assert!(model.pos_embedding.iter().any(|&w| w != 0.0));
    assert!(model.lm_head.weights.iter().any(|&w| w != 0.0));
    assert!(model.transformer.blocks[0].attn.q_proj.weights.iter().any(|&w| w != 0.0));
    assert!(model.transformer.blocks[0].ffn.fc1.weights.iter().any(|&w| w != 0.0));

    let inputs = [0usize, 2, 5, 1, 4];
    let targets = [2usize, 5, 1, 4, 7];

    model.zero_grad();
    let _loss = model.accumulate_sequence_grad(&inputs, &targets).unwrap();

    // Embedding gradients non-zero
    let tok_grad_norm: f64 = model.grad_token_embedding.iter().map(|g| g * g).sum();
    let pos_grad_norm: f64 = model.grad_pos_embedding.iter().map(|g| g * g).sum();
    assert!(tok_grad_norm > 0.0, "token_embedding grad is zero");
    assert!(pos_grad_norm > 0.0, "pos_embedding grad is zero");

    let eps = 1e-6;

    // Helper to check finite diff on any scalar parameter
    let check_fd = |name: &str, analytic: f64, get_set: &mut dyn FnMut(&mut GptModel, Option<f64>) -> f64, m: &mut GptModel| {
        let orig = get_set(m, None);
        get_set(m, Some(orig + eps));
        let lp = m.sequence_loss(&inputs, &targets).unwrap();
        get_set(m, Some(orig - eps));
        let lm = m.sequence_loss(&inputs, &targets).unwrap();
        get_set(m, Some(orig));
        let num = (lp - lm) / (2.0 * eps);
        let diff = (num - analytic).abs();
        println!("[Section 3 FD] {name}: analytic={analytic:.8}, numeric={num:.8}, diff={diff:.2e}");
        assert!(diff < 1e-5, "{name} FD mismatch: analytic={analytic}, numeric={num}");
    };

    let tok_idx = inputs[0] * cfg.d_model + 1;
    let a_tok = model.grad_token_embedding[tok_idx];
    check_fd(
        "token_embedding",
        a_tok,
        &mut |m, v| {
            if let Some(val) = v { m.token_embedding[tok_idx] = val; }
            m.token_embedding[tok_idx]
        },
        &mut model,
    );

    let pos_idx = 2 * cfg.d_model + 3;
    let a_pos = model.grad_pos_embedding[pos_idx];
    check_fd(
        "pos_embedding",
        a_pos,
        &mut |m, v| {
            if let Some(val) = v { m.pos_embedding[pos_idx] = val; }
            m.pos_embedding[pos_idx]
        },
        &mut model,
    );

    let a_q = model.transformer.blocks[0].attn.q_proj.grad_weights[3];
    check_fd(
        "q_proj",
        a_q,
        &mut |m, v| {
            if let Some(val) = v { m.transformer.blocks[0].attn.q_proj.weights[3] = val; }
            m.transformer.blocks[0].attn.q_proj.weights[3]
        },
        &mut model,
    );

    let a_norm1 = model.transformer.blocks[0].norm1.grad_scale[2];
    check_fd(
        "norm1.scale",
        a_norm1,
        &mut |m, v| {
            if let Some(val) = v { m.transformer.blocks[0].norm1.scale[2] = val; }
            m.transformer.blocks[0].norm1.scale[2]
        },
        &mut model,
    );

    let a_fnorm = model.transformer.final_norm.grad_scale[4];
    check_fd(
        "final_norm.scale",
        a_fnorm,
        &mut |m, v| {
            if let Some(val) = v { m.transformer.final_norm.scale[4] = val; }
            m.transformer.final_norm.scale[4]
        },
        &mut model,
    );

    let a_lm = model.lm_head.grad_weights[5];
    check_fd(
        "lm_head.weights",
        a_lm,
        &mut |m, v| {
            if let Some(val) = v { m.lm_head.weights[5] = val; }
            m.lm_head.weights[5]
        },
        &mut model,
    );
}

#[test]
fn section_4_causal_masking_and_architecture_check() {
    let cfg = GptConfig {
        vocab_size: 16,
        context: 8,
        d_model: 16,
        n_heads: 4,
        n_layers: 2,
        d_ff: 32,
        eps: 1e-5,
    };
    let model = GptModel::new(&cfg).unwrap();

    let seq1 = [1usize, 3, 5, 7, 9];
    let seq2 = [1usize, 3, 5, 7, 12]; // Changed last token

    let x1 = model.embed_context(&seq1);
    let h1 = model.transformer.forward(&x1, seq1.len()).unwrap();
    let logits1 = model.lm_head.forward(&h1, seq1.len()).unwrap();

    let x2 = model.embed_context(&seq2);
    let h2 = model.transformer.forward(&x2, seq2.len()).unwrap();
    let logits2 = model.lm_head.forward(&h2, seq2.len()).unwrap();

    // Positions 0..n-2 must be identical
    let earlier_len = (seq1.len() - 1) * cfg.vocab_size;
    let mut max_diff = 0.0f64;
    for i in 0..earlier_len {
        let d = (logits1[i] - logits2[i]).abs();
        if d > max_diff {
            max_diff = d;
        }
        assert!(d == 0.0, "Future-token leak at index {i}: diff={d}");
    }
    println!("[Section 4] Future-token invariance max_diff={max_diff:.2e}");

    // Position encoding check: swapping order changes logits
    let seq_a = [2usize, 6];
    let seq_b = [6usize, 2];
    let la = model.next_logits(&seq_a).unwrap();
    let lb = model.next_logits(&seq_b).unwrap();
    let order_diff: f64 = la.iter().zip(&lb).map(|(a, b)| (a - b).abs()).sum();
    assert!(order_diff > 1e-6, "Position encoding had no effect");
}

#[test]
fn section_5_generation_and_decoding_check() {
    let cfg = GptConfig {
        vocab_size: 16,
        context: 4,
        d_model: 8,
        n_heads: 2,
        n_layers: 1,
        d_ff: 16,
        eps: 1e-5,
    };
    let model = GptModel::new(&cfg).unwrap();

    // Context window slicing when seq.len() > max_seq_len
    let long_seq = [1usize, 2, 3, 4, 5, 6, 7];
    let tail_seq = &long_seq[long_seq.len() - cfg.context..];
    let l_long = model.next_logits(&long_seq).unwrap();
    let l_tail = model.next_logits(tail_seq).unwrap();
    assert_eq!(l_long, l_tail, "Context window slicing mismatch");

    // Top-k / Top-p sorting preserves original token IDs
    let logits = [-5.0, -5.0, -5.0, 10.0, -5.0, 9.9, -5.0];
    for _ in 0..20 {
        let id = sample_top_k_top_p(&logits, 1e-6, Some(2), 0.9);
        assert_eq!(id, 3, "Greedy / low-temp argmax did not pick token 3");
    }
}
