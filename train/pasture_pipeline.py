from data import DatasetBuilder
from model import  ModelConfig
from typing import List, Optional
from .model_trainer import ModelTrainer
from .callback_manager import CallbackManager

class PastureTrainingPipeline:
    """Pipeline complet d'entraînement"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.dataset_builder = DatasetBuilder(config)
        self.model_trainer = ModelTrainer(config)
        self.callback_manager = CallbackManager()
    
    def prepare_data(self, train_df, test_df):
        """Prépare les datasets"""
        self.dataset_builder.build_datasets(train_df, test_df)
        return self
    
    def setup_model(self):
        """Configure le modèle"""
        self.model_trainer.load_encoder().build_model().compile_model()
        return self
    
    def setup_callbacks(self, custom_callbacks: Optional[List] = None):
        """Configure les callbacks"""
        if custom_callbacks:
            self.callback_manager.callbacks = custom_callbacks
        else:
            self.callback_manager.build_default_callbacks()
        return self
    
    def run(self, train_df, test_df, show_summary: bool = True):
        """Exécute le pipeline complet"""
        self.prepare_data(train_df, test_df)
        train_ds, val_ds = self.dataset_builder.get_datasets()
        
        self.setup_model()
        
        if show_summary:
            self.model_trainer.show_summary()
        
        self.setup_callbacks()
        
        history = self.model_trainer.train(
            train_ds,
            val_ds,
            callbacks=self.callback_manager.get_callbacks()
        )
        
        return history
    
    def get_model(self):
        """Retourne le modèle entraîné"""
        return self.model_trainer.get_model()
    
    def get_history(self):
        """Retourne l'historique d'entraînement"""
        return self.model_trainer.get_history()
