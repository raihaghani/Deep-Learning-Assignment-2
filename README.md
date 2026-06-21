# ClauseMatch-NLP: Legal Clause Similarity Detection using Siamese BiLSTM and Self-Attention
A deep learning project for detecting semantic similarity between legal clauses using NLP-based neural architectures. The project compares a Siamese BiLSTM model and a Self-Attention Encoder to classify whether two legal clauses are semantically similar or different.

## Project Overview:
This project focuses on legal text similarity classification, where pairs of legal clauses are analyzed to determine whether they belong to the same semantic category. The system was designed as a binary classification model, identifying similar and dissimilar clause pairs from multiple legal clause categories such as affirmative covenants, compliance with law, governing law, and background clauses.

The project evaluates two neural network architectures:
* **Siamese BiLSTM Encoder**
* **Self-Attention Encoder**

Both models were implemented using Keras and trained without pretrained transformer models, making the project a strong baseline for legal NLP similarity detection.

## Dataset:
The dataset consisted of multiple CSV files, each representing a legal clause category. Clause pairs were generated from these categories to create a binary similarity dataset:

* **Positive pairs:** Clauses from the same legal category
* **Negative pairs:** Clauses from different legal categories

The dataset was split into:
* **Training set:** 70%
* **Validation set:** 15%
* **Test set:** 15%

All clauses were lowercased, punctuation-stripped, tokenized, vectorized using Keras `TextVectorization`, and padded to a maximum sequence length of 128 tokens.

## Methodology:
The first model used a **Siamese BiLSTM architecture**, where both clauses passed through a shared encoder. The encoder used an embedding layer, bidirectional LSTM layers, and dense projection layers to generate sentence-level clause embeddings. Cosine similarity between the embeddings was combined with the clause representations and passed through dense layers for binary classification.

The second model used a **Self-Attention Encoder**, designed to capture important token relationships across longer legal clauses. It used an embedding layer, a scaled dot-product self-attention block, global average pooling, dense projection, cosine similarity, and a final sigmoid classifier.

Both models were trained using:
* **Optimizer:** Adam
* **Loss function:** Binary Cross-Entropy
* **Batch size:** 128
* **Epochs:** 6
* **Runtime:** Google Colab T4 GPU

## Results:
The Siamese BiLSTM achieved the strongest overall performance, reaching:
* **Accuracy:** 99.89%
* **Precision:** 99.88%
* **Recall:** 99.90%
* **F1-score:** 99.93%
* **ROC-AUC:** 99.91%
* **PR-AUC:** 99.97%

The Self-Attention Encoder also performed strongly, achieving:
* **Accuracy:** 97.72%
* **Precision:** 98.15%
* **Recall:** 99.15%
* **F1-score:** 98.65%
* **ROC-AUC:** 98.83%
* **PR-AUC:** 99.69%

## Key Findings:
* The Siamese BiLSTM performed best overall, especially in precision and F1-score.
* The BiLSTM was stronger at capturing phrase-level and structural patterns in legal clauses.
* The Self-Attention Encoder was faster per epoch and better suited for capturing long-range token dependencies.
* Both models achieved over 97% accuracy, showing strong semantic separability in the dataset.
* Precision and F1-score were the most important metrics for this task because false positives in legal similarity detection can lead to incorrect interpretation of contract equivalence.

## Technologies Used:
* Python
* TensorFlow / Keras
* NLP
* Deep Learning
* Siamese Networks
* Bidirectional LSTM
* Self-Attention
* TextVectorization
* Binary Classification
* Legal Text Analytics

## Conclusion:
This project demonstrates how deep learning can be used to detect semantic similarity between legal clauses. The Siamese BiLSTM model achieved the best performance, making it the preferred baseline for clause-level legal similarity detection. The Self-Attention Encoder provided a faster and scalable alternative, showing strong potential for longer legal documents and future transformer-based improvements.
