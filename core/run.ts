import { type Matrix } from './matrix';
import { Layer } from './layer';
import { ReLU, sigmoid, softmax } from "./activation"

export const VOCAB = "abcdefghijklmnopqrstuvwxyz .";
export const WINDOW_SIZE = 12;

export interface SerializedLayer {
  layerIndex: number;
  neurons: {
    weights: number[];
    bias: number;
  }[];
}

export interface Parameters {
  totalParams: number;
  totalWeights: number;
  totalBiases: number;
  perLayer: { layer: number; inputs: number; neurons: number; params: number }[];
}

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

export function export_model_weights(layers: Layer[]): SerializedLayer[] {
  return layers.map((layer, layerIndex) => ({
    layerIndex,
    neurons: layer.neurons.map((neuron) => ({
      weights: [...neuron.weights[0]],
      bias: neuron.bias,
    })),
  }));
}

function window_to_one_hot(windowStr: string): Matrix {
  const input: Matrix = [];
  for (const ch of windowStr) {
    input.push(...char_to_one_hot(ch, VOCAB.length));
  }
  return input;
}

function char_to_one_hot(char: string, vocabLength: number): Matrix {
  const idx = VOCAB.indexOf(char);
  return Array.from({ length: vocabLength }, (_, i) => [i === idx ? 1 : 0]);
}

function count_parameters(layers: Layer[]): Parameters {
  let totalWeights = 0;
  let totalBiases = 0;

  const perLayer = layers.map((layer, index) => {
    const neurons = layer.neurons.length;
    const inputs = layer.neurons[0]?.weights[0]?.length ?? 0;
    const weights = neurons * inputs;
    const biases = neurons;

    totalWeights += weights;
    totalBiases += biases;

    return {
      layer: index + 1,
      inputs,
      neurons,
      params: weights + biases,
    };
  });

  return {
    totalParams: totalWeights + totalBiases,
    totalWeights,
    totalBiases,
    perLayer,
  };
}

function argmax_index(output: Matrix): number {
  let bestIdx = 0;
  let bestVal = -Infinity;

  for (let i = 0; i < output.length; i++) {
    const val = output[i]?.[0] ?? -Infinity;
    if (val > bestVal) {
      bestVal = val;
      bestIdx = i;
    }
  }

  return bestIdx;
}

function sample_with_temperature(output: Matrix, temperature: number = 0.7): number {
  if (temperature <= 0) {
    return argmax_index(output);
  }

  const logits = output.map((row) => Math.log(Math.max(row?.[0] ?? 1e-12, 1e-12)) / temperature);
  const maxLogit = Math.max(...logits);
  const weights = logits.map((l) => Math.exp(l - maxLogit));
  const sum = weights.reduce((a, b) => a + b, 0);

  let r = Math.random() * sum;
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i];
    if (r <= 0) {
      return i;
    }
  }
  return weights.length - 1;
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

      if (output.length !== target.length || (output[0]?.length ?? 0) !== (target[0]?.length ?? 0)) {
        throw new Error(
          `Output shape [${output.length}, ${output[0]?.length ?? 0}] does not match target shape [${target.length}, ${target[0]?.length ?? 0}].`
        );
      }

      const useSoftmaxCE = output_layer.activationFn === softmax;
      const loss = useSoftmaxCE
        ? -output.reduce(
            (sum, row, i) =>
              sum + row.reduce((rowSum, val, j) => rowSum + target[i][j] * Math.log(Math.max(val, 1e-12)), 0),
            0
          )
        : output.reduce(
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

          // For softmax + cross-entropy at the output layer, error is already dL/dz = (p - y)
          if (neuron.activationFn === softmax && layerIndex === layers.length - 1) {
            deriv = 1;
          } else if (neuron.activationFn === ReLU) {
            deriv = zVal > 0 ? 1 : 0;
          } else if (neuron.activationFn === sigmoid) {
            deriv = aVal * (1 - aVal);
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
    },
    params: () => count_parameters(layers),
    get_exported_weights: () => export_model_weights(layers),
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

export function generate_self_text(layers: Layer[], seed: string, steps: number = 60, temperature: number = 0.7): string {
  const cleanSeed = seed.toLowerCase();
  let generated = cleanSeed.length < WINDOW_SIZE
    ? cleanSeed.padStart(WINDOW_SIZE, " ")
    : cleanSeed;

  for (let step = 0; step < steps; step++) {
    const windowStr = generated.slice(-WINDOW_SIZE);
    const input: Matrix = window_to_one_hot(windowStr);

    let current: Matrix = input;
    for (const layer of layers) {
      current = layer.activate(current);
    }

    const nextIdx = sample_with_temperature(current, temperature);
    const nextChar = VOCAB[nextIdx] ?? " ";
    generated += nextChar;
  }

  return generated.trimStart();
}

export function build_text_samples(texts: string[], windowSize: number = WINDOW_SIZE): TrainingSample[] {
  const samples: TrainingSample[] = [];
  const pad = " ".repeat(windowSize);

  for (const rawText of texts) {
    const text = pad + rawText.toLowerCase().trim();
    for (let i = 0; i <= text.length - windowSize - 1; i++) {
      const windowStr = text.slice(i, i + windowSize);
      const nextChar = text[i + windowSize];

      // Skip characters outside VOCAB
      if (!VOCAB.includes(nextChar)) continue;
      if ([...windowStr].some((ch) => !VOCAB.includes(ch))) continue;

      const input: Matrix = window_to_one_hot(windowStr);
      const target: Matrix = char_to_one_hot(nextChar, VOCAB.length);

      samples.push({ input, target });
    }
  }

  return samples;
}