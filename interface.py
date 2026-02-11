import gradio as gr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from app import PastureAIApp

def create_unified_interface():
    """Crée l'interface Gradio unifiée avec entraînement et prédiction"""
    
    app = PastureAIApp()
    
    with gr.Blocks(title="🌿 PastureAI - Système Complet", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🌿 PastureAI - Système Complet de Prédiction de Biomasse")
        gr.Markdown("### Entraînez des modèles et faites des prédictions en temps réel")
        
        with gr.Tabs():
            with gr.Tab("🎓 Entraînement du Modèle"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 📁 Configuration des données")
                        config_path = gr.Textbox(
                            label="Chemin de configuration",
                            value="../config",
                            placeholder="Chemin vers le dossier de configuration"
                        )
                        config_name = gr.Textbox(
                            label="Nom du fichier de config",
                            value="config",
                            placeholder="Nom du fichier de configuration"
                        )
                        
                        train_file = gr.File(
                            label="Fichier d'entraînement (CSV)",
                            file_types=[".csv"]
                        )
                        test_file = gr.File(
                            label="Fichier de test (CSV)",
                            file_types=[".csv"]
                        )
                    
                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ Hyperparamètres")
                        epochs = gr.Slider(
                            minimum=1, maximum=100, value=30, step=1,
                            label="Nombre d'epochs"
                        )
                        learning_rate = gr.Slider(
                            minimum=1e-5, maximum=1e-2, value=1e-3, step=1e-5,
                            label="Taux d'apprentissage"
                        )
                        batch_size = gr.Slider(
                            minimum=8, maximum=128, value=32, step=8,
                            label="Taille du batch"
                        )
                
                with gr.Row():
                    prepare_btn = gr.Button("⚙️ Préparer l'entraînement", variant="primary")
                    train_btn = gr.Button("▶️ Démarrer l'entraînement", variant="primary")
                
                prep_output = gr.Markdown("En attente de préparation...")
                training_output = gr.Markdown("Prêt pour l'entraînement...")
                
                with gr.Row():
                    with gr.Column():
                        plot_output = gr.Plot(label="Courbes d'apprentissage")
                    with gr.Column():
                        model_summary = gr.Textbox(
                            label="Résumé du modèle",
                            lines=15,
                            max_lines=20,
                            interactive=False
                        )
                        model_summary_btn = gr.Button("📋 Afficher le résumé")
                
                prepare_btn.click(
                    fn=app.prepare_training,
                    inputs=[config_path, config_name, train_file, test_file, 
                           epochs, learning_rate, batch_size],
                    outputs=[gr.Textbox(visible=False), prep_output, gr.Textbox(visible=False)]
                )
                
                train_btn.click(
                    fn=app.start_training,
                    inputs=[],
                    outputs=[gr.Textbox(visible=False), training_output, gr.Textbox(visible=False)]
                ).then(
                    fn=app.plot_training_history,
                    inputs=gr.Textbox(visible=False),
                    outputs=plot_output
                )
                
                model_summary_btn.click(
                    fn=app.get_model_summary,
                    inputs=[],
                    outputs=model_summary
                )
            
            with gr.Tab("🔍 Prédiction en Temps Réel"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 📸 Image du pâturage")
                        image_input = gr.File(
                            label="Télécharger une image",
                            file_types=["image"],
                            type="filepath"
                        )
                        
                        image_preview = gr.Image(
                            label="Aperçu de l'image",
                            height=200
                        )
                        
                        def update_preview(image):
                            if image:
                                return image.name
                            return None
                        
                        image_input.change(
                            fn=update_preview,
                            inputs=image_input,
                            outputs=image_preview
                        )
                    
                    with gr.Column(scale=1):
                        gr.Markdown("### 📋 Informations du pâturage")
                        sampling_date = gr.Textbox(
                            label="Date d'échantillonnage",
                            placeholder="AAAA/MM/JJ",
                            value="2023/05/15"
                        )
                        
                        state_dropdown = gr.Dropdown(
                            label="État/Province",
                            choices=[],
                            value="",
                            interactive=True
                        )
                        
                        species_dropdown = gr.Dropdown(
                            label="Espèce végétale",
                            choices=[],
                            value="",
                            interactive=True
                        )
                        
                        ndvi_input = gr.Slider(
                            label="Indice NDVI",
                            minimum=0.0,
                            maximum=1.0,
                            value=0.7,
                            step=0.01
                        )
                        
                        height_input = gr.Slider(
                            label="Hauteur moyenne (cm)",
                            minimum=0.0,
                            maximum=200.0,
                            value=15.0,
                            step=0.1
                        )
                
                predict_btn = gr.Button("🎯 Prédire la biomasse", variant="primary", scale=1)
                
                with gr.Row():
                    with gr.Column():
                        prediction_output = gr.JSON(
                            label="Résultats de prédiction",
                            value={}
                        )
                    
                    with gr.Column():
                        results_plot = gr.Plot(label="Répartition de la biomasse")
                
                def create_results_plot(results):
                    if isinstance(results, dict) and "error" not in results:
                        biomass_keys = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]
                        biomass_values = [results.get(k, 0) for k in biomass_keys]
                        
                        fig, ax = plt.subplots(figsize=(8, 5))
                        
                        bars = ax.bar(biomass_keys, biomass_values, color=['green', 'brown', 'lightgreen', 'blue', 'orange'])
                        ax.set_ylabel('Biomasse (g)')
                        ax.set_title('Répartition de la biomasse prédite')
                        ax.set_xticklabels(biomass_keys, rotation=45, ha='right')
                        
                        for bar, val in zip(bars, biomass_values):
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                   f'{val:.1f}', ha='center', va='bottom', fontsize=9)
                        
                        plt.tight_layout()
                        return fig
                    return None
                
                predict_btn.click(
                    fn=app.predict_biomass,
                    inputs=[image_input, sampling_date, state_dropdown, 
                           species_dropdown, ndvi_input, height_input],
                    outputs=prediction_output
                ).then(
                    fn=create_results_plot,
                    inputs=prediction_output,
                    outputs=results_plot
                )
                
                def update_dropdowns(train_file):
                    if train_file:
                        try:
                            df = pd.read_csv(train_file.name)
                            states = sorted(df['State'].unique().tolist()) if 'State' in df.columns else []
                            species = sorted(df['Species'].unique().tolist()) if 'Species' in df.columns else []
                            
                            return (
                                gr.Dropdown(choices=states, value=states[0] if states else ""),
                                gr.Dropdown(choices=species, value=species[0] if species else "")
                            )
                        except:
                            pass
                    return gr.Dropdown(choices=[], value=""), gr.Dropdown(choices=[], value="")
                
                train_file.change(
                    fn=update_dropdowns,
                    inputs=train_file,
                    outputs=[state_dropdown, species_dropdown]
                )
            
            with gr.Tab("📊 Analyse des Résultats"):
                gr.Markdown("### Historique d'entraînement")
                
                with gr.Row():
                    history_display = gr.Dataframe(
                        label="Métriques par epoch",
                        headers=["Epoch", "Loss", "Val Loss", "MAE", "Val MAE"],
                        interactive=False
                    )
                    
                    stats_display = gr.JSON(
                        label="Statistiques finales",
                        value={}
                    )
                
                def update_results_tab(history):
                    if history:
                        epochs_list = list(range(1, len(history.history['loss']) + 1))
                        data = list(zip(
                            epochs_list,
                            history.history['loss'],
                            history.history['val_loss'],
                            history.history['mae'],
                            history.history['val_mae']
                        ))
                        
                        stats = {
                            "final_loss": float(history.history['loss'][-1]),
                            "final_val_loss": float(history.history['val_loss'][-1]),
                            "final_mae": float(history.history['mae'][-1]),
                            "final_val_mae": float(history.history['val_mae'][-1]),
                            "best_epoch": int(np.argmin(history.history['val_loss']) + 1),
                            "best_val_loss": float(np.min(history.history['val_loss'])),
                            "training_time_epochs": len(history.history['loss'])
                        }
                        
                        return data, stats
                    
                    return [], {}
                
                train_btn.click(
                    fn=update_results_tab,
                    inputs=gr.Textbox(visible=False),
                    outputs=[history_display, stats_display]
                )
            
            with gr.Tab("ℹ️ À propos & Aide"):
                gr.Markdown("""
                ## 🌿 PastureAI - Guide d'utilisation
                
                ### 🎓 **Entraînement du modèle**
                1. **Charger les données**: Téléchargez vos fichiers CSV d'entraînement et de test
                2. **Configurer les hyperparamètres**: Ajustez epochs, learning rate, batch size
                3. **Préparer**: Initialisez le pipeline avec vos paramètres
                4. **Entraîner**: Lancez l'entraînement du modèle
                
                ### 🔍 **Prédiction en temps réel**
                1. **Charger une image**: Téléchargez une image de pâturage
                2. **Renseigner les informations**: Date, état, espèce, NDVI, hauteur
                3. **Prédire**: Obtenez les estimations de biomasse en temps réel
                
                ### 📊 **Analyse des résultats**
                - Visualisez les courbes d'apprentissage
                - Consultez l'historique détaillé
                - Analysez les performances du modèle
                
                ### 📁 **Structure des données**
                Les fichiers CSV doivent contenir:
                - `image_path`: Chemin vers l'image
                - `Sampling_Date`: Date d'échantillonnage
                - `State`: État/Province
                - `Species`: Espèce végétale
                - `Height_Ave_cm`: Hauteur moyenne
                - `Pre_GSHH_NDVI`: Indice NDVI
                - `target_name`: Nom de la cible
                - `target`: Valeur de la cible
                
                ### 🛠 **Support technique**
                Pour toute question ou problème:
                - Vérifiez que tous les modules sont installés
                - Assurez-vous que les chemins de configuration sont corrects
                - Consultez la documentation de vos modules personnalisés
                """)
        
        gr.Markdown("---")
        gr.Markdown("*🌿 PastureAI v1.0 - Système de prédiction de biomasse pastorale*")
    
    return demo
