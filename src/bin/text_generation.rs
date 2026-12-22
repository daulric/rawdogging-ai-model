use rawdogging_ai_model::aggregation::get_data_set::{get_data_set_txt, get_text_to_arr, save_to_file};
use rawdogging_ai_model::core::activation::{relu, softmax};
use rawdogging_ai_model::core::layers::dense_layer::Layer;
use rawdogging_ai_model::core::run::{
    build_text_samples, generate_self_text, split, train, SplitDataset, TrainOptions, VOCAB,
    WINDOW_SIZE,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Text generation dataset
    let content = get_data_set_txt("./data/Random English Sentences.txt")?;
    let seperated_txt = get_text_to_arr(&content);

    let text_samples = build_text_samples(&seperated_txt, WINDOW_SIZE);

    let input_size = WINDOW_SIZE * VOCAB.len();

    let mut layer_1 = Layer::new(128, input_size, Some(relu))?;
    let w1 = layer_1.generate_random_weights(Some(0.5));
    let b1 = layer_1.generate_random_biases(0.5);
    layer_1.set_weights(w1)?;
    layer_1.set_biases(b1)?;

    let mut layer_2 = Layer::new(64, 128, Some(relu))?;
    let w2 = layer_2.generate_random_weights(Some(0.5));
    let b2 = layer_2.generate_random_biases(0.5);
    layer_2.set_weights(w2)?;
    layer_2.set_biases(b2)?;

    // Final Layer (one output neuron per character in VOCAB, softmax for next-char probabilities)
    let mut final_layer = Layer::new(VOCAB.len(), 64, Some(softmax))?;
    let wf = final_layer.generate_random_weights(Some(0.5));
    let bf = final_layer.generate_random_biases(0.5);
    final_layer.set_weights(wf)?;
    final_layer.set_biases(bf)?;

    let mut layers = vec![layer_1, layer_2, final_layer];
    let SplitDataset { train_set, .. } = split(&text_samples, 0.9);

    let model = train(
        &mut layers,
        &train_set,
        TrainOptions {
            epochs: 100,
            learning_rate: 0.01,
            log_every: Some(1),
        },
    )?;

    let generated_txt = generate_self_text(&mut layers, "the ", 80, 0.7);
    println!("generated text: {}", generated_txt);
    println!("params: {:?}", model.params);

    let weights_json = format!("{:#?}", model.exported_weights);
    save_to_file("weights", "json", &weights_json)?;

    Ok(())
}
