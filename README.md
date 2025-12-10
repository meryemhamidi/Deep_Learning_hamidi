# Deep Learning Labs – EMSI

Projet pédagogique regroupant plusieurs laboratoires autour du deep learning : classification d’images, séries temporelles, détection de pneumonie via trois frameworks web, et un chatbot RAG basé sur Ollama.

## Objectif et cas d’usage
- **Lab1 :** entraîner et tester des modèles Keras (ANN, CNN, LSTM) sur des jeux de données simples (Fashion-MNIST, fruits, séries temporelles).  
- **Lab2 :** exposer un classifieur de radiographies pulmonaires via **Streamlit**, **Flask** ou **FastAPI**.  
- **Lab3 :** proposer un chatbot EMSI utilisant RAG (retrieval-augmented generation) avec Ollama, et des variantes d’expérimentation (tuning RAG, fine-tuning LoRA).

## Structure du projet
- `Lab1/` – Scripts et notebooks Keras :  
  - `Lab_ANN.py` / `.ipynb` (Fashion-MNIST, réseau fully-connected)  
  - `Lab_cnn.py` / `.ipynb` (CNN fruits, export TFLite)  
  - `Lab_lstm.py` (prévision de cours boursiers avec LSTM)
- `Lab2/lab_pneumonia/` – Application de classification pneumonie avec trois interfaces :  
  - `streamlit/` : app simple de démonstration.  
  - `flask/` : interface HTML basique.  
  - `fastAPI/` : API + UI Jinja2.  
  Chaque sous-dossier contient `main.py`, `util.py`, un dossier `model/` (fichier `pneumonia_classifier.h5` + `labels.txt` requis), et éventuellement `templates/`/`static/`.
- `Lab3/` – Chatbots EMSI (Streamlit + LangChain + Ollama) :  
  - `Chatbot_emsi_PE.py` : chat basique paramétrable.  
  - `Chatbot_emsi_RAG.py` : RAG sur `emsi_docs/Brochure_EMSI.pdf` avec base Chroma.  
  - `Chatbot_emsi_RAG_FT.py` : prototype RAG avec réglage chunking/sources.  
  - `Chatbot_emsi_RAG_Finetune.py` : variante RAG + fine-tuning LoRA (optionnel).  
  - `chroma_db/` : base vectorielle générée (peut être régénérée).  
  - `emsi_docs/` : contient `Brochure_EMSI.pdf` (knowledge base).
- `requirements.txt` – dépendances globales (mélange base + options finetune).

## Description des principaux composants
- **Lab1**
  - `Lab_ANN.py` : normalisation Fashion-MNIST, réseau Dense, entraînement/évaluation rapide.  
  - `Lab_cnn.py` : data loader depuis `dataset/fruits/*`, CNN 3 classes, évaluation, export TFLite.  
  - `Lab_lstm.py` : prétraitement MinMaxScaler, séquences glissantes sur `dataset/train_dataset.csv`, LSTM empilées, prédiction sur `dataset/test_dataset.csv`, sauvegarde `tata_model.h5`.
- **Lab2**
  - `util.py` (dupliqué dans chaque sous-app) : resize 224×224, normalisation, prédiction binaire, fonction `set_background` (utile surtout pour Streamlit).  
  - `streamlit/main.py` : upload d’image, affichage, prédiction immédiate.  
  - `flask/main.py` : upload via formulaire, rendu HTML avec résultat.  
  - `fastAPI/main.py` : endpoint `/predict` JSON + page Jinja2.
- **Lab3**
  - `Chatbot_emsi_PE.py` : chat Ollama configurable (température, top-k/p, max tokens).  
  - `Chatbot_emsi_RAG.py` : pipeline RAG complet (PDF → chunks → Chroma → retrieval → réponse).  
  - `Chatbot_emsi_RAG_FT.py` : tuning chunking/top-k, affichage sources (prototype expérimental).  
  - `Chatbot_emsi_RAG_Finetune.py` : ajoute un volet LoRA SFT (dépendances HF/TRL/PEFT requises si activées).

## Installation
1. **Python** 3.10+ recommandé.  
2. Créer un environnement virtuel.  
3. Installer les dépendances de base :  
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   - Si vous ne faites **pas** de fine-tuning LoRA (Lab3 Finetune), vous pouvez omettre `transformers`, `peft`, `trl`, `datasets`, `accelerate` pour alléger.  
   - Pour les notebooks, installez aussi `jupyter`, `notebook`, `jupyterlab` si besoin.

## Utilisation
### Lab1 – scripts Keras
```bash
python Lab1/Lab_ANN.py       # Fashion-MNIST
python Lab1/Lab_cnn.py       # CNN fruits (prévoir dataset/fruits/…)
python Lab1/Lab_lstm.py      # LSTM boursier (prévoir dataset/train_dataset.csv et test_dataset.csv)
```

### Lab2 – classification pneumonie
Prérequis : `Lab2/lab_pneumonia/**/model/pneumonia_classifier.h5` et `labels.txt`.

- Streamlit :  
  ```bash
  streamlit run Lab2/lab_pneumonia/streamlit/main.py
  ```
- Flask :  
  ```bash
  python Lab2/lab_pneumonia/flask/main.py
  ```
- FastAPI :  
  ```bash
  uvicorn Lab2.lab_pneumonia.fastAPI.main:app --reload --port 8000
  ```

### Lab3 – chatbots Ollama
Prérequis : Ollama installé + modèles `llama3.2` et `nomic-embed-text` disponibles localement, fichier `emsi_docs/Brochure_EMSI.pdf`.

- Chat basique :  
  ```bash
  streamlit run Lab3/Chatbot_emsi_PE.py
  ```
- RAG principal :  
  ```bash
  streamlit run Lab3/Chatbot_emsi_RAG.py
  ```
- RAG tuner (expérimental) :  
  ```bash
  streamlit run Lab3/Chatbot_emsi_RAG_FT.py
  ```
- RAG + LoRA fine-tuning (optionnel, dépendances HF/TRL/PEFT) :  
  ```bash
  streamlit run Lab3/Chatbot_emsi_RAG_Finetune.py
  ```

## Technologies utilisées
- **Deep Learning** : TensorFlow/Keras; TFLite export (Lab1).  
- **Web / API** : Streamlit, Flask, FastAPI, Uvicorn.  
- **LLM / RAG** : LangChain, Ollama, ChromaDB, PyPDF loader.  
- **Data & utilitaires** : NumPy, Pandas, Matplotlib, PIL, scikit-learn.

## Prérequis système
- Python 3.10+, Git (optionnel).  
- Pour Lab3 : Ollama installé avec support CPU/GPU selon votre machine; espace disque pour modèles.  
- Pour Lab1/Lab2 : jeux de données locaux (fruits, CSV boursiers, images rayons X).  
- Pour fine-tuning LoRA : GPU conseillé, dépendances `transformers`, `peft`, `trl`, `datasets`, `accelerate`.

## Recommandations de nettoyage
- Supprimer les dossiers générés : `Lab3/chroma_db/`, `__pycache__/`, fichiers temporaires/outputs modèles si régénérables.  
- Consolider `Lab2/lab_pneumonia/*/util.py` en un seul module partagé pour éviter la duplication.  
- Retirer du `requirements.txt` les dépendances non utilisées par vos cas cibles (ex. PyTorch/Ultralytics si seuls TensorFlow/Ollama sont utilisés) ou les déplacer dans une section “optionnel”.  
- Choisir et documenter une seule variante RAG stable (ex. `Chatbot_emsi_RAG.py`) et archiver/supprimer les prototypes (`Chatbot_emsi_RAG_FT.py`, `Chatbot_emsi_RAG_Finetune.py`) si non maintenus.
