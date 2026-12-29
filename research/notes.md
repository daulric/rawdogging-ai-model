##### foundations

the foundations of a neural network is just simple math, in which for a equation for one value and output us `y = mx + b` where `m` is the weights of the model, `x` is the input, and `b` is bias, which is like a shift. the final output whill be a activation function which is relu, which is saying `max(0, y)`, if the value of `y` is less than 0, then it will return 0 else it will return the `y` value .

This is just the math for one input and output value. these equations are done in a matrix like format, which makes it available to produce multiple inputs and output.

In a matrix format, the equation is `relu(wx + b)`. where each inputs have its own weights and its own bias per neuron

all of these are the foundations of a neural network.


##### talking about the types of layers; this was about convolutional layers for process image data.
- we need to make a Convolutional and Pooling layers which processes the data into width, height and color. what it does is it just glides over the images, picking up 3x3 grid which is color, width and height and it feeds it into the neural network.

##### research on optimizers and fine tuning gpts and text generation models.

asl traning data from: https://data.mendeley.com/datasets/j4y5w2c8w9/1

we have to create optimizers

we created the optimizers that improved models weights and their accuracy.
we now have to create a transformer for text generation and stuff like that.


we used https://data.mendeley.com/datasets/jnb2xp9m4r/2 to get sentences for text generation and more
https://wortschatz.uni-leipzig.de/en/download/English is used as well.
https://www.gutenberg.org/cache/epub
https://norvig.com/big.txt

code to extract the text dataset

```
mkdir -p ~/Downloads/corpus_txt && cd ~/Downloads/corpus_txt && \
curl -fsSL "https://norvig.com/big.txt" -o big.txt && \
for id in 84 1342 1661 2701 11 1952 98 2542 174 345; do
  curl -fsSL "https://www.gutenberg.org/cache/epub/${id}/pg${id}.txt" -o "pg${id}.txt" || true
  sleep 1
done && \
{ for f in *.txt; do [ "$f" = "merged_english.txt" ] && continue; cat "$f"; printf '\n'; done; } > merged_english.txt && \
ls -lh merged_english.txt && wc -l merged_english.txt
```

to train the model we need to run `cargo run --release --bin text_generation` and to fine-tune the model to have a more 1 on 1 dialog, we should have to run `cargo run --release --bin chat_finetune`

sources used to fetch the texts
- https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2
- https://huggingface.co/datasets/sh0416/ag_news/resolve/main/train.jsonl
- https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
- https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/train.zip
- https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json


##### explaining gpu
btw what gpu does is its using thousands of small cores to break large tasks into millions of tiny tasks that works simultenously

while cpu execute tasks one after the other in a fast loop.

the difference is that its better to use the gpu to train ai model because it doesnt have to wait for the proccessing unit to finish a task to start another one. (i may be wrong but whatever)

##### math logic

ive realized that the loss of a model is initially set to y = ln(x), which means whatever is the total amount of neurons in the output layer, for example there are 36 neurons in the output layer;

ln(36) = 3.583

the initial loss produced is 3.583 before back propagation works and back propagration will adjust the weights using the optimizers, which will lead to a gradient decent, which decrease or increase the loss rate. (i may be wrong but im still learning)

##### transformers
transformers in ai are just a mini neural network. so imagine connecting transformers, you are just connecting one neural network to another. thats just it


###### activation functions
relu is just max(0, x) where any value less than 0, will return 0 else the x value. This is makes a sharp turn which can cause the model to loose essential data during processing

gelu takes that number and slightly adjusts it to make the negative values as close to 0 as possible.


nb: using gelu most likely reduced the number of inactivity in the neurons


###### streaming
we added the ability to stream data from the dataset into the model without overwhelming the ram. this process takes longer but it ensures that ram is being used efficiently

###### during training
using activity monitor on macos, we see that it takes 2hrs 30mins while the training is on 30/100 epoch. This is largely caused by large data, streaming, training steps. At the end, this will hopefully improve the natural language model and later on the conversational model

##### next plan
the next plan is to create a bank fraud detection model that detects suspicious transactions over 10k, look for patterns in transactions and money laundering detection. i ent getting my hopes high but we will be learning this after im satisfy with the natural language and conversational model.