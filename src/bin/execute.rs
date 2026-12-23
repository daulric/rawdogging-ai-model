use rawdogging_ai_model::core::activation::{relu, sigmoid};
use rawdogging_ai_model::core::layers::dense_layer::Layer;
use rawdogging_ai_model::core::matrix::Matrix;
use rawdogging_ai_model::core::run::{dense, split, test, SplitDataset, TrainingSample};

fn main() -> Result<(), String> {
    let size: usize = 3; // Number of inputs to the neuron

    // Create a sample input matrix (e.g., 3 inputs)
    let inputs: Matrix = vec![
        vec![0.5],
        vec![0.2],
        vec![0.8],
    ];

    // Note: if `Layer::new` requires an activation function, pass `relu` for hidden layers
    let mut layer_1 = Layer::new(inputs.len(), size, Some(relu))?;
    let w1 = layer_1.generate_random_weights(Some(0.5));
    let b1 = layer_1.generate_random_biases(0.5);
    layer_1.set_weights(w1)?;
    layer_1.set_biases(b1)?;

    let mut layer_2 = Layer::new(inputs.len(), size, Some(relu))?;
    let w2 = layer_2.generate_random_weights(Some(0.5));
    let b2 = layer_2.generate_random_biases(0.5);
    layer_2.set_weights(w2)?;
    layer_2.set_biases(b2)?;

    // Final Layer
    let mut final_layer = Layer::new(1, size, Some(sigmoid))?;
    let wf = final_layer.generate_random_weights(Some(0.5));
    let bf = final_layer.generate_random_biases(0.5);
    final_layer.set_weights(wf)?;
    final_layer.set_biases(bf)?;

    let training_data: Vec<TrainingSample> = vec![
        TrainingSample { input: vec![vec![0.95], vec![0.90], vec![0.92]], target: vec![vec![1.0]] },
        TrainingSample { input: vec![vec![0.85], vec![0.78], vec![0.80]], target: vec![vec![1.0]] },
        TrainingSample { input: vec![vec![0.72], vec![0.75], vec![0.70]], target: vec![vec![1.0]] },
        TrainingSample { input: vec![vec![0.88], vec![0.68], vec![0.74]], target: vec![vec![1.0]] },
        TrainingSample { input: vec![vec![0.40], vec![0.45], vec![0.38]], target: vec![vec![0.0]] },
        TrainingSample { input: vec![vec![0.55], vec![0.35], vec![0.42]], target: vec![vec![0.0]] },
        TrainingSample { input: vec![vec![0.30], vec![0.25], vec![0.33]], target: vec![vec![0.0]] },
        TrainingSample { input: vec![vec![0.62], vec![0.40], vec![0.45]], target: vec![vec![0.0]] },
    ];

    let mut layers = vec![layer_1, layer_2, final_layer];
    let SplitDataset { train_set, test_set } = split(&training_data, 0.8);
    
    //let optimizer = Sdg::new(0.001);

    let trained_model = dense::train(
        &mut layers,
        &train_set,
        100,
        0.001,
        Some(4),
        Some(1),
        Some(true),
        None,
    )?;

    println!("Output: {:?}", trained_model.value);
    println!("Shape: {} {}", trained_model.shape.rows, trained_model.shape.cols);
    println!("Params: {:?}", trained_model.params);
    println!(
        "Trained Model Weights: {:?}",
        trained_model.exported_weights
    );

    let test_final = test(&mut layers, &test_set, 0.5);
    println!("Test Result: {:?}", test_final);

    Ok(())
}
