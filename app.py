import gradio as gr
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Charger le modèle et les objets
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

def plot_feature_importance():
    """Visualisation de l'importance des features"""
    plt.figure(figsize=(10, 6))
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), 
               [feature_names[i] for i in indices], 
               rotation=45, ha='right')
    plt.title("Importance des Features")
    plt.xlabel("Features")
    plt.ylabel("Importance")
    plt.tight_layout()
    
    filepath = 'plots/feature_importance.png'
    plt.savefig(filepath, dpi=100, bbox_inches='tight')
    plt.close()
    return filepath

def plot_input_summary(inputs):
    """Résumé visuel des inputs"""
    plt.figure(figsize=(10, 6))
    plt.barh(feature_names, inputs, color='steelblue')
    plt.xlabel("Valeur")
    plt.title("Résumé des Caractéristiques de la Maison")
    plt.tight_layout()
    
    filepath = 'plots/input_summary.png'
    plt.savefig(filepath, dpi=100, bbox_inches='tight')
    plt.close()
    return filepath

def plot_prediction_confidence(prediction, lower, upper):
    """Visualisation de la prédiction avec intervalle de confiance"""
    plt.figure(figsize=(10, 6))
    
    plt.barh(['Prix prédit'], [prediction], color='green', alpha=0.6)
    plt.errorbar([prediction], ['Prix prédit'], 
                 xerr=[[prediction - lower], [upper - prediction]],
                 fmt='o', color='darkgreen', capsize=10, capthick=2)
    
    plt.xlabel("Prix ($)")
    plt.title("Prédiction avec Intervalle de Confiance à 95%")
    plt.xlim(0, max(upper * 1.1, prediction * 1.2))
    plt.tight_layout()
    
    filepath = 'plots/prediction_confidence.png'
    plt.savefig(filepath, dpi=100, bbox_inches='tight')
    plt.close()
    return filepath

def predict_price(square_feet, bedrooms, bathrooms, age_years, 
                  lot_size, garage_spaces, neighborhood_score):
    """Fonction de prédiction principale"""
    
    # Préparer les données
    inputs = np.array([[square_feet, bedrooms, bathrooms, age_years, 
                        lot_size, garage_spaces, neighborhood_score]])
    
    # Normaliser
    inputs_scaled = scaler.transform(inputs)
    
    # Prédiction
    prediction = model.predict(inputs_scaled)[0]
    
    # Calcul de l'intervalle de confiance (95%)
    # Utiliser les prédictions de tous les arbres
    tree_predictions = np.array([tree.predict(inputs_scaled)[0] 
                                 for tree in model.estimators_])
    std = np.std(tree_predictions)
    lower_bound = prediction - 1.96 * std
    upper_bound = prediction + 1.96 * std
    
    # Générer les visualisations
    plot1 = plot_feature_importance()
    plot2 = plot_input_summary(inputs[0])
    plot3 = plot_prediction_confidence(prediction, lower_bound, upper_bound)
    
    # Texte de résultat
    result_text = f"""
    ### 🏠 Prédiction du Prix
    
    **Prix estimé:** ${prediction:,.2f}
    
    **Intervalle de confiance à 95%:**
    - Minimum: ${lower_bound:,.2f}
    - Maximum: ${upper_bound:,.2f}
    """
    
    return result_text, plot1, plot2, plot3

# Interface Gradio
with gr.Blocks(title="Prédicteur de Prix Immobiliers") as demo:
    gr.Markdown("# 🏡 Prédicteur de Prix Immobiliers")
    gr.Markdown("Application ML complète avec Docker et déploiement Cloud")
    
    with gr.Row():
        with gr.Column():
            square_feet = gr.Slider(800, 4000, value=2000, step=50, 
                                   label="Surface (pieds carrés)")
            bedrooms = gr.Slider(1, 5, value=3, step=1, 
                                label="Nombre de chambres")
            bathrooms = gr.Slider(1, 4, value=2, step=1, 
                                 label="Nombre de salles de bain")
            age_years = gr.Slider(0, 50, value=10, step=1, 
                                 label="Âge de la maison (années)")
            
        with gr.Column():
            lot_size = gr.Slider(1000, 10000, value=5000, step=100, 
                                label="Taille du terrain (pieds carrés)")
            garage_spaces = gr.Slider(0, 3, value=2, step=1, 
                                     label="Places de garage")
            neighborhood_score = gr.Slider(1, 10, value=7, step=0.5, 
                                          label="Score du quartier")
            
            predict_btn = gr.Button("🔮 Prédire le Prix", variant="primary")
    
    result = gr.Markdown()
    
    with gr.Row():
        plot1 = gr.Image(label="Importance des Features")
        plot2 = gr.Image(label="Résumé des Inputs")
    
    plot3 = gr.Image(label="Prédiction avec Intervalle de Confiance")
    
    predict_btn.click(
        fn=predict_price,
        inputs=[square_feet, bedrooms, bathrooms, age_years, 
                lot_size, garage_spaces, neighborhood_score],
        outputs=[result, plot1, plot2, plot3]
    )

if __name__ == "__main__":
    demo.launch()