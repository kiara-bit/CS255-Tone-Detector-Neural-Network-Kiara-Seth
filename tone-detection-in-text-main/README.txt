What's the Tone: Multi-Class Tone Classification Using a Pre-Trained DistilBERT Model

A Jupyter notebook that reads a sentence and predicts its tone out of 20 options, 
such as angry, happy, sarcastic, formal, and casual. It fine-tunes a pre-trained DistilBERT model 
in PyTorch and evaluates it with cross validation, a held-out test set, and charts.

Tones

angry, apologetic, casual, complaining, confused, disappointed, encouraging, excited, formal, 
grateful, happy, humorous, polite, questioning, requesting, sad, sarcastic, surprised, urgent, 
worried.

Project Overview

1. Data: load the training and test CSVs, remove duplicates, and clean the labels.
2. Labels: turn the tone names into numbers.
3. Cross validation: split the training data into 3 stratified folds.
4. Tokenization: convert each sentence into token IDs and attention masks.
5. Model: load DistilBERT with a 20-output classification layer.
6. Training: train a fresh model on each fold and save the best one.
7. Results: score the best model on the test set and plot a confusion matrix, F1 by tone, 
and misclassified sentences.
8. Prediction: predict the tone of new sentences, with a probability chart and a live input cell.

Data

The starting dataset came from an existing GitHub repository (credited at the end). 
It covered only four tones and used repetitive sentence patterns. 
To fix this, I used AI to generate 1,000 additional training rows and 500 additional test rows. 
The new rows expand the dataset to 20 tones and use a wider range of topics, sentence lengths, 
and writing styles, including formal, casual, and texting-style language. 
This reduces the chance that the model learns sentence patterns instead of tone.

- `train_dataset.csv`: about 1,170 rows after cleaning
- `test_dataset.csv`: 500 rows, 25 per tone
- Both files have two columns: `text` and `label`
- No sentence appears in both the training and test sets
Results

Average validation accuracy (3 folds): 0.57 
Average validation F1 (3 folds): 0.53 
Test accuracy: 0.58 
Test F1 (weighted): 0.57 

Random guessing across 20 tones would score about 5%.

Strongest tones: casual, grateful, apologetic
Weakest tones: confused, happy, surprised
The model over-predicts broad tones like angry, polite, questioning, requesting, and worried, 
so other tones are often mislabeled as one of these.

Requirements

- Python 3.9 or newer
- `torch`
- `transformers`
- `datasets`
- `scikit-learn`
- `numpy`
- `matplotlib`

Install everything with:

```
pip install torch transformers datasets scikit-learn numpy matplotlib
```

How to Run

1. Put `train_dataset.csv` and `test_dataset.csv` in the same folder as the notebook.
2. Open the notebook and run the cells from top to bottom.
3. Training runs 3 folds of 3 epochs each. On a CPU this takes a while, and on a GPU (for example, Google Colab with a T4) it is much faster.
4. The best model is saved as `best_model.pt`. To skip retraining later, rebuild the model with `load_model()` and load the saved weights with 
`model.load_state_dict(torch.load('best_model.pt', map_location=device))`.
5. Use the live demo cell at the end to type your own sentences.

Files

- `text_tone_detector.ipynb`: the full project
- `train_dataset.csv`: training data
- `test_dataset.csv`: test data
- `best_model.pt`: saved weights of the best model (created when you run the notebook)

Limitations

- The extra rows were generated with AI, so they may not match how real people write.
- Each tone has only about 50 to 60 training sentences.
- Tone often depends on context, so sarcasm and humor are hard to detect from one sentence.
- Many tones overlap in meaning, such as polite and grateful, or angry and complaining.
- The model always predicts one of the 20 tones, even when none fits.

Future Work

- Train and test on real text from reviews, emails, or messages.
- Add more examples for the weakest tones.
- Merge tones that are too similar to tell apart.
- Train for more epochs, since the loss was still dropping after 3.
- Try the full BERT model on a GPU.

Credits

- Original dataset and starting code: https://github.com/mujtaba-io/tone-detection-in-text/blob/main/train_dataset.csv
- Course and instructor: CS 255 AI, Mark Leblanc
- Model: DistilBERT (`distilbert-base-uncased`) from Hugging Face Transformers
- Additional data: generated with AI and reviewed by me

Author

Kiara Seth, 12/2026