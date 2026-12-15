import { type Matrix } from './matrix';
import { Layer } from './layer';
import { reluDerivative, sigmoidDerivative, ReLU, sigmoid } from "./activation"

const VOCAB = "abcdefghijklmnopqrstuvwxyz ";
export const WINDOW_SIZE = 3;

export interface TrainingSample {
  input: Matrix;
  target: Matrix;
}

export interface TrainOptions {
  epochs: number;
  learningRate: number;
  logEvery?: number;
}

function shuffleArray<T>(items: T[]): T[] {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function forward_pass(layers: Layer[], input: Matrix) {
  let current = input;
  for (const layer of layers) {
    current = layer.activate(current);
  }
  return current;
}

function char_to_norm(char: string) {
  const idx = Math.max(0, VOCAB.indexOf(char));
  return VOCAB.length > 1 ? idx / (VOCAB.length - 1) : 0;
}

function norm_to_char(val: number) {
  if (!Number.isFinite(val)) return " ";
  const clamped = Math.min(Math.max(val, 0), 1);
  const rawIdx = Math.round(clamped * (VOCAB.length - 1));
  const safeIdx = Math.min(Math.max(rawIdx, 0), VOCAB.length - 1);

  return VOCAB[safeIdx] ?? " ";
}

export function train(layers: Layer[], trainingData: TrainingSample[], options: TrainOptions) {
  const { epochs, learningRate, logEvery = 1 } = options;

  if (learningRate === Infinity || learningRate > 1) {
    throw "Learning Rate cant be these value; recommend to keep between 0.01 to 1";
  }

  const output_layer = layers[layers.length - 1];
  let last_output: Matrix = [[0]];

  for (let epoch = 0; epoch < epochs; epoch++) {
    let totalLoss = 0;
    const epochSamples = shuffleArray(trainingData);

    for (const sample of epochSamples) {
      const { input, target } = sample;

      // Forward pass
      const activations: Matrix[] = [input];
      for (const layer of layers) {
        const activatedOutput = layer.activate(activations[activations.length - 1]);
        activations.push(activatedOutput);
      }

      // Compute loss: L = (a - y)^2
      const output = activations[activations.length - 1];
      last_output = output;

      const loss =
        output.reduce(
          (sum, row, i) =>
            sum + row.reduce((rowSum, val, j) => rowSum + Math.pow(val - target[i][j], 2), 0),
          0
        ) / output.length;
      totalLoss += loss;

      // Backward pass
      let error = output.map((row, i) => row.map((val, j) => val - target[i][j]));

      for (let layerIndex = layers.length - 1; layerIndex >= 0; layerIndex--) {
        const layer = layers[layerIndex];
        const prevActivation = activations[layerIndex];

        const deltas: number[] = layer.neurons.map((neuron, neuronIdx) => {
          const errVal = error[neuronIdx]?.[0] ?? 0;
          const zVal = neuron.last_z[0]?.[0] ?? 0;
          const aVal = neuron.last_output[0]?.[0] ?? 0;

          let deriv = 1;
          
          if (neuron.activationFn === ReLU) {
            deriv = reluDerivative([[zVal]])[0][0];
          } else if (neuron.activationFn === sigmoid) {
            deriv = sigmoidDerivative([[aVal]])[0][0];
          }

          return errVal * deriv;
        });

        // Propagate deltas to previous layer BEFORE mutating weights
        let nextError: Matrix | null = null;
        if (layerIndex > 0) {
          nextError = prevActivation.map((_, prevNeuronIdx) => {
            const sumForPrev = layer.neurons.reduce((acc, neuron, neuronIdx) => {
              const w = neuron.weights[0][prevNeuronIdx] ?? 0;
              return acc + w * deltas[neuronIdx];
            }, 0);
            return [sumForPrev];
          });
        }

        // Update weights and biases using deltas
        for (let neuronIndex = 0; neuronIndex < layer.neurons.length; neuronIndex++) {
          const neuron = layer.neurons[neuronIndex];
          const delta = deltas[neuronIndex];

          for (let weightIndex = 0; weightIndex < neuron.weights[0].length; weightIndex++) {
            const inputVal = prevActivation[weightIndex]?.[0] ?? 0;
            neuron.weights[0][weightIndex] -= learningRate * delta * inputVal;
          }

          neuron.bias -= learningRate * delta;
        }

        if (nextError) {
          error = nextError;
        }
      }
    }

    if (epoch % logEvery === 0) {
      console.log(`Epoch ${epoch + 1}/${epochs}, Loss: ${totalLoss / trainingData.length}`);
    }
  }

  return {
    weights: output_layer.get_weights(),
    value: last_output,
    shape: {
      rows: last_output.length,
      cols: last_output[0].length ?? 0
    }
  };
}

export function test(layers: Layer[], test_set: TrainingSample[], threshold: number = 0.5) {
  if (test_set.length === 0) {
    return { accuracy: 0, correct: 0, total: 0, loss: 0 };
  }

  let correct = 0;
  let totalLoss = 0;

  for (const sample of test_set) {
    const output = forward_pass(layers, sample.input);
    const score = output[0][0];
    const predicted = score >= threshold ? 1 : 0;
    const expected = sample.target[0][0];

    if (predicted === expected) {
      correct++;
    }

    const diff = score - expected;
    totalLoss += diff * diff;
  }

  return {
    accuracy: correct / test_set.length,
    correct,
    total: test_set.length,
    loss: totalLoss / test_set.length,
  };
}

export function split(samples: TrainingSample[], ratio: number = 0.8) {
  if (samples.length === 0) {
    return { trainSet: [], testSet: [] };
  }

  if (samples.length === 1) {
    return { trainSet: [...samples], testSet: [] };
  }

  const clampedRatio = Math.min(Math.max(ratio, 0.1), 0.9);
  const shuffled = shuffleArray(samples);
  const rawSplit = Math.floor(shuffled.length * clampedRatio);
  const splitIndex = Math.min(Math.max(rawSplit, 1), samples.length - 1);

  return {
    trainSet: shuffled.slice(0, splitIndex),
    testSet: shuffled.slice(splitIndex),
  };
}

export function generate_self_text(layers: Layer[], seed: string, steps: number = 25) {
  let generated = seed.toLowerCase();

  for (let i = 0; i < steps; i++) {
    const context = generated
      .slice(-WINDOW_SIZE)
      .padStart(WINDOW_SIZE, " ");

    const input: Matrix = context.split("").map((ch) => [char_to_norm(ch)]);
    const output = forward_pass(layers, input);
    const nextChar = norm_to_char(output[0][0]);

    generated += nextChar;
  }

  return generated;
}

export function build_text_samples(texts: string[]): TrainingSample[] {
  const samples: TrainingSample[] = [];

  for (const raw of texts) {
    const text = raw.toLowerCase();

    for (let i = 0; i + WINDOW_SIZE < text.length; i++) {
      const windowSlice = text.slice(i, i + WINDOW_SIZE);
      const nextChar = text[i + WINDOW_SIZE];

      const input: Matrix = windowSlice
        .split("")
        .map((ch) => [char_to_norm(ch)]);
      const target: Matrix = [[char_to_norm(nextChar)]];

      samples.push({ input, target });
    }
  }

  return samples;
}