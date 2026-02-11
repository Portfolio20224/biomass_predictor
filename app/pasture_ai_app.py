import gradio as gr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow import keras
from data import  DataPreprocessor
from train import  PastureTrainingPipeline
import hydra
from hydra import compose, initialize

class PastureAIApp:
    """Application complète avec entraînement et prédiction"""
    
    def __init__(self):
        self.pipeline = None
        self.config = None
        self.model = None
        self.preprocessor = None
        self.training_history = None
        
        self.state_options = []
        self.species_options = []
        
    def initialize_preprocessor(self):
        """Initialise le préprocesseur pour les prédictions"""
        try:
            # Vous devez adapter ceci selon votre implémentation DataPreprocessor
            self.preprocessor = DataPreprocessor()
            return True, "✅ Préprocesseur initialisé"
        except Exception as e:
            return False, f"❌ Erreur d'initialisation: {str(e)}"
    
    def load_config(self, config_path: str = "../config", config_name: str = "config"):
        """Charge la configuration Hydra"""
        try:
            with initialize(version_base=None, config_path=config_path):
                cfg = compose(config_name=config_name)
            self.config = hydra.utils.instantiate(cfg.config)
            return True, "✅ Configuration chargée avec succès"
        except Exception as e:
            return False, f"❌ Erreur lors du chargement de la configuration: {str(e)}"
    
    def load_training_data(self, train_file, test_file):
        """Charge les données d'entraînement et de test"""
        try:
            if train_file is None or test_file is None:
                return False, "Veuillez sélectionner les deux fichiers CSV"
            
            df_train = pd.read_csv(train_file.name)
            df_test = pd.read_csv(test_file.name)
            
            if 'State' in df_train.columns:
                self.state_options = sorted(df_train['State'].unique().tolist())
            if 'Species' in df_train.columns:
                self.species_options = sorted(df_train['Species'].unique().tolist())
            
            train_wide_df = df_train.pivot(
                index=['image_path','Sampling_Date', 'State', 'Species', 'Height_Ave_cm', 'Pre_GSHH_NDVI'],
                columns='target_name',
                values='target'
            ).reset_index()
            
            train_df, test_df = train_test_split(
                train_wide_df,
                test_size=0.2,
                random_state=42,
                stratify=train_wide_df["State"]
            )
            
            return True, (train_df, test_df, df_train.shape, df_test.shape)
            
        except Exception as e:
            return False, f"❌ Erreur lors du chargement des données: {str(e)}"
    
    def prepare_training(self, config_path, config_name, train_file, test_file, 
                        epochs, learning_rate, batch_size):
        """Prépare l'entraînement avec les paramètres spécifiés"""
        try:
            success, message = self.load_config(config_path, config_name)
            if not success:
                return False, message, None
            
            self.config.epochs = epochs
            self.config.learning_rate = learning_rate
            self.config.batch_size = batch_size
            
            success, data_result = self.load_training_data(train_file, test_file)
            if not success:
                return False, data_result, None
            
            train_df, test_df, train_shape, test_shape = data_result
            
            self.pipeline = PastureTrainingPipeline(self.config)
            
            self.pipeline.prepare_data(train_df, test_df)
            
            self.pipeline.setup_model()
            
            summary_info = f"""
            ✅ Préparation terminée !
            
            📊 Données:
            - Train: {train_shape[0]} échantillons, {train_shape[1]} features
            - Test: {test_shape[0]} échantillons, {test_shape[1]} features
            
            ⚙️ Configuration:
            - Epochs: {epochs}
            - Taux d'apprentissage: {learning_rate}
            - Batch size: {batch_size}
            - Taille image: {self.config.img_size}x{self.config.img_size}
            
            🎯 Prêt pour l'entraînement !
            """
            
            return True, summary_info, self.pipeline
            
        except Exception as e:
            return False, f"❌ Erreur lors de la préparation: {str(e)}", None
    
    def start_training(self, progress=gr.Progress()):
        """Démarre l'entraînement du modèle"""
        if self.pipeline is None:
            return False, "❌ Pipeline non initialisé. Veuillez d'abord préparer l'entraînement."
        
        try:
            self.pipeline.setup_callbacks()
            
            train_ds, val_ds = self.pipeline.dataset_builder.get_datasets()
            
            progress(0, desc="Initialisation de l'entraînement...")
            
            history = self.pipeline.model_trainer.train(
                train_ds,
                val_ds,
                callbacks=self.pipeline.callback_manager.get_callbacks(),
                verbose=0
            )
            
            self.training_history = history
            self.model = self.pipeline.get_model()
            
            model_path = "trained_model.keras"
            self.model.save(model_path)
            
            final_loss = history.history['loss'][-1]
            final_val_loss = history.history['val_loss'][-1]
            final_mae = history.history['mae'][-1]
            final_val_mae = history.history['val_mae'][-1]
            
            results_summary = f"""
            ✅ Entraînement terminé !
            
            📈 Résultats:
            - Loss finale: {final_loss:.4f}
            - Validation loss: {final_val_loss:.4f}
            - MAE finale: {final_mae:.4f}
            - Validation MAE: {final_val_mae:.4f}
            
            🔄 Nombre d'epochs effectués: {len(history.history['loss'])}
            
            💾 Modèle sauvegardé: {model_path}
            """
            
            return True, results_summary, history
            
        except Exception as e:
            return False, f"❌ Erreur lors de l'entraînement: {str(e)}", None
    
    def plot_training_history(self, history):
        """Crée des graphiques de l'historique d'entraînement"""
        if history is None:
            return None
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot loss
        axes[0].plot(history.history['loss'], label='Train Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Évolution de la Loss')
        axes[0].set_xlabel('Epochs')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot MAE
        axes[1].plot(history.history['mae'], label='Train MAE')
        axes[1].plot(history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Évolution du MAE')
        axes[1].set_xlabel('Epochs')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def predict_biomass(self, image, sampling_date, state, species, ndvi, height):
        """Fonction de prédiction pour l'interface"""
        if self.model is None:
            try:
                self.model = keras.models.load_model("best_model.keras")
            except:
                return {"error": "Aucun modèle disponible. Veuillez d'abord entraîner un modèle."}
        
        if self.preprocessor is None:
            success, message = self.initialize_preprocessor()
            if not success:
                return {"error": f"Préprocesseur non initialisé: {message}"}
        
        try:
            row_data = {
                "Sampling_Date": sampling_date,
                "State": state,
                "Species": species,
                "Pre_GSHH_NDVI": ndvi,
                "Height_Ave_cm": height
            }
            

            from data.processing import load_image
            img_array = load_image(image.name, img_size=self.config.img_size if self.config else 512)
            
            numerical_features = self.preprocessor.extract_numerical(row_data)
            
            inputs = {
                "image": img_array[np.newaxis, ...],
                "numerical": numerical_features[np.newaxis, ...],
                "state_idx": np.array([self.preprocessor.STATE_TO_IDX.get(state, 0)]),
                "species_idx": np.array([self.preprocessor.SPECIES_TO_IDX.get(species, 14)])
            }
            
            preds = self.model.predict(inputs, verbose=0)[0]
            
            target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]
            results = {col: float(preds[i]) for i, col in enumerate(target_cols)}
            
            results["Date"] = sampling_date
            results["État"] = state
            results["Espèce"] = species
            results["NDVI"] = ndvi
            results["Hauteur (cm)"] = height
            
            return results
            
        except Exception as e:
            return {"error": f"Erreur de prédiction: {str(e)}"}
    
    def get_model_summary(self):
        """Retourne un résumé du modèle"""
        if self.model is None:
            return "❌ Modèle non disponible"
        
        import io
        import sys
        
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        
        try:
            self.model.summary()
            summary = buffer.getvalue()
        finally:
            sys.stdout = old_stdout
        
        return summary