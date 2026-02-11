import tensorflow as tf
from model import load_image_encoder, PastureModel, ModelConfig
from typing import List, Optional

class ModelTrainer:
    """Gestionnaire d'entraînement du modèle"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self.history = None
        self.image_encoder = None
    
    def load_encoder(self):
        """Charge l'encodeur d'images pré-entraîné"""
        self.image_encoder = load_image_encoder(self.config.model_path)
        return self
    
    def build_model(self):
        """Construit le modèle"""
        if self.image_encoder is None:
            raise ValueError("Encodeur non chargé. Appelez load_encoder() d'abord.")
        
        self.model = PastureModel(
            self.image_encoder,
            self.config.num_states,
            self.config.num_species
        )
        
        self.model.build({
            "image": (None, self.config.img_size, self.config.img_size, 3),
            "numerical": (None, 6),
            "state_idx": (None,),
            "species_idx": (None,)
        })
        
        return self
    
    def compile_model(self, jit_compile: bool = False):
        """Compile le modèle avec l'optimiseur"""
        if self.model is None:
            raise ValueError("Modèle non construit. Appelez build_model() d'abord.")
        
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        self.model.compile(
            optimizer=optimizer,
            loss="mse",
            metrics=["mae"],
            jit_compile=jit_compile
        )
        
        return self
    
    def show_summary(self):
        """Affiche le résumé du modèle"""
        if self.model is None:
            raise ValueError("Modèle non construit.")
        self.model.summary()
        return self
    
    def train(
        self,
        train_ds,
        val_ds,
        callbacks: Optional[List] = None,
        verbose: int = 1
    ):
        """Entraîne le modèle"""
        if self.model is None:
            raise ValueError("Modèle non compilé. Appelez compile_model() d'abord.")
        
        self.history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.epochs,
            callbacks=callbacks or [],
            verbose=verbose
        )
        
        return self.history
    
    def get_model(self):
        """Retourne le modèle entraîné"""
        return self.model
    
    def get_history(self):
        """Retourne l'historique d'entraînement"""
        return self.history