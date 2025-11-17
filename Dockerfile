# Image de base Python 3.11 slim
FROM python:3.11-slim

# Définir le répertoire de travail
WORKDIR /app

# Copier le fichier requirements.txt
COPY requirements.txt .

# Installer les dépendances
RUN pip install --no-cache-dir -r requirements.txt

# Copier tous les fichiers nécessaires
COPY app.py .
COPY train_model.py .
COPY models/ ./models/

# Créer le dossier plots
RUN mkdir -p plots

# Exposer le port 7860
EXPOSE 7860

# Variables d'environnement Gradio
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# Commande de démarrage
CMD ["python", "app.py"]