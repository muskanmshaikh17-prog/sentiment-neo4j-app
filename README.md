## Sentiment Review & Clustering App (Streamlit + Neo4j)

This project is a small demo app that:

- **Takes user input**: name, free-text view/opinion, and one or more categories (travel, food, cafe, kdrama, movies, music, meme, life, mood, routine, restaurant, car, fashion, outfit, etc.).
- **Analyzes sentiment** of the text (positive / negative / neutral score).
- **Generates a structured review** based on the sentiment and selected categories.
- **Builds 3D vectors** from the text using sentence embeddings and dimensionality reduction.
- **Stores everything in Neo4j** and **clusters all users' reviews** to visualize them in a 3D scatter plot.

### 1. Prerequisites

- Python 3.9+ installed
- A running **Neo4j** instance (Desktop, Aura, or Docker)
- Recommended: a virtual environment (`venv` or `conda`)

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

On first run, NLTK may download some resources automatically; if it fails, you can manually run:

```bash
python -m nltk.downloader vader_lexicon
```

### 3. Configure Neo4j

Create a `.env` file in the project folder:

```bash
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here
```

Adjust the values according to your Neo4j setup.

### 4. Run the Streamlit app

From the project directory:

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`) in your browser.

### 5. What the app does

- **Input form**:
  - Name
  - Categories (multi-select)
  - Free-text view/opinion
- **Analysis**:
  - Sentiment score using VADER
  - Overall label (Positive / Negative / Neutral)
  - Generated review sentence based on your input & categories
  - Sentence embedding for the text, reduced to a **3D vector**
- **Storage in Neo4j**:
  - `User` node, `Review` node, relationships, sentiment, categories, and 3D vector
- **Visualization & clustering**:
  - Loads all reviews from Neo4j
  - Clusters vectors (K-Means) and shows them in a **3D scatter plot** with colors by cluster and tooltips for user, category, and sentiment.

### 6. Notes

- You can tune the number of clusters directly in the UI.
- For simplicity, sentiment and embeddings are fully local and do **not** call any external paid APIs.
- The analysis functions are written so they can also be reused as an internal API layer in other Python services if you later want to expose them via FastAPI or Flask.


