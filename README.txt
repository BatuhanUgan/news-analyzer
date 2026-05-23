# News Analyzer: NLP Pipeline & Sentiment Engine 

## Project Overview
An advanced Natural Language Processing (NLP) pipeline designed to autonomously analyze, categorize, and summarize unstructured English news texts. By combining machine learning classifiers with linguistic analysis tools, this system transforms raw news articles into structured intelligence, providing instant insights into media sentiment and key actors.

## Core Features & Architecture
* **Category Classification:** Utilizes **TF-IDF Vectorization** coupled with machine learning models (e.g., LinearSVC, Logistic Regression) to accurately predict the news category.
* **Sentiment Analysis:** Integrates **NLTK VADER** to evaluate the tone of the article, calculating compound scores to classify the sentiment as Positive, Negative, or Neutral.
* **Named Entity Recognition (NER):** Employs **spaCy** to extract critical actors from the text, isolating Persons, Organizations, and Locations.
* **Extractive Summarization:** Uses **Sumy (LSA Summarizer)** to condense long articles into a concise 3-sentence summary, accompanied by automated Turkish translation.
* **Modular Design:** The architecture is strictly separated into a backend NLP engine (`backend.py`) and an interactive frontend UI (`frontend.py`).

## Target-Specific Performance & Metrics
* **News Analyzer**
  * Accuracy: 0.79 | Recall: 0.79 | F1 Score: 0.79

## Visualizations
The repository includes visual analysis of the text data and model performance:
* `heatmap.jpeg`: Confusion matrix and category relationship analysis.
* `feature_importance.jpeg`: Top influential words (features) driving the model's predictions.
* `mekansal_dagilim.jpeg`: Spatial and categorical distribution of the news dataset.

## Tech Stack
* **Language:** Python
* **NLP & ML:** Scikit-Learn, NLTK, spaCy, Sumy
* **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
* **UI Framework:** Streamlit

## Documentation
For a comprehensive breakdown of the hypothesis testing, model selection (MultinomialNB vs. LinearSVC), and architecture, refer to the full [NLP Project Report](./Doğal%20Dil%20İşleme%20Rapor.pdf).

## How to Run
1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt

3. streamlit run frontend.py

## Demo
![Application Demo](./Demo.gif)