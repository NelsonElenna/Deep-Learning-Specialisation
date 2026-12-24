# Course 5 · Sequence Models

My own recurrent and attention layers in NumPy (forward and backward through time, checked against finite differences), then the course topics on real text and a real ECG.

**Files**
- `seq_layers.py`: embedding, linear, RNN, LSTM (optionally reversed, with padding masks), softmax cross-entropy, Adam, gradient clipping and a gradient checker.
- `transformer.py`: positional encoding, layer norm, multi-head self-attention and the Transformer block, all with hand-written backward passes.
- `nlp_data.py`: loaders for the public data (downloaded on first use).
- `data/dinos.txt`, `data/shakespeare.txt`: the two small text files from the course (a list of dinosaur names, and Shakespeare's sonnets, which are public domain).

| Notebook | What it covers | Real data |
|---|---|---|
| [01_rnn_and_lstm_from_scratch](01_rnn_and_lstm_from_scratch.ipynb) | RNN and LSTM cells with backprop through time (gradient checks 1e-7 to 4e-5), gradient size over 200 steps (the LSTM was *not* better at initialisation), one-step ECG prediction | ECG recording |
| [02_character_language_model](02_character_language_model.ipynb) | Character models for dinosaur names and sonnets, held-out perplexity against counting models (5.3 vs 8.8 for names), temperature, how many generated names are copies | Dinosaur names, sonnets |
| [03_word_vectors_glove](03_word_vectors_glove.ipynb) | Cosine similarity, analogies scored on the Google test set (48.7%), gender bias with neutralize and equalize | GloVe 50-d |
| [04_sentiment_movie_reviews](04_sentiment_movie_reviews.ipynb) | Bag of words 86.3% > GloVe average 79.0% > LSTM 68.2%: pretrained vectors and word order did not help here, and the notebook says why | 2,000 movie reviews |
| [05_ecg_beat_tagging_bilstm](05_ecg_beat_tagging_bilstm.ipynb) | **Medical:** BiLSTM tags every time step as beat or not (the trigger-word pattern); more robust to noise than the rule-based detector it learns from (F1 0.88 vs 0.58). Labels are derived, not clinical | ECG recording |
| [06_translation_with_attention](06_translation_with_attention.ipynb) | English to French encoder-decoder with attention written by hand, BLEU 21.8 with and 19.8 without attention, attention maps | Europarl sentences |
| [07_transformer_pos_tagging](07_transformer_pos_tagging.ipynb) | Transformer encoder from scratch for part-of-speech tagging; 88.0% (BiLSTM got 91.9%), positional encoding worth about 3 points | Penn Treebank sample |
| [08_application_clinical_notes](08_application_clinical_notes.ipynb) | **Medical application:** COVID-19 vs other pneumonia from the radiology notes of the chest X-ray collection, patient-level CV, virus names masked; AUC 0.92 for bag of words, but much of it reflects the source and style of the note | Clinical notes of the X-ray collection |

Each notebook runs in about 1 to 10 minutes on a laptop CPU. Course 3 of the specialization (Structuring Machine Learning Projects) has no programming exercises.
