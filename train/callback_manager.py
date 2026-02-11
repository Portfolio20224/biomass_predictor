from tensorflow import keras
from typing import List

class CallbackManager:
    """Gestionnaire des callbacks d'entraînement"""
    
    def __init__(self, checkpoint_path: str = "best_model.keras"):
        self.checkpoint_path = checkpoint_path
        self.callbacks = []
    
    def add_model_checkpoint(
        self,
        save_best_only: bool = True,
        monitor: str = 'val_loss',
        mode: str = 'min'
    ):
        """Ajoute un callback de sauvegarde du modèle"""
        callback = keras.callbacks.ModelCheckpoint(
            self.checkpoint_path,
            save_best_only=save_best_only,
            monitor=monitor,
            mode=mode
        )
        self.callbacks.append(callback)
        return self
    
    def add_reduce_lr(
        self,
        monitor: str = 'val_loss',
        patience: int = 7,
        factor: float = 0.3,
        verbose: int = 1
    ):
        """Ajoute un callback de réduction du learning rate"""
        callback = keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            patience=patience,
            factor=factor,
            verbose=verbose
        )
        self.callbacks.append(callback)
        return self
    
    def add_early_stopping(
        self,
        monitor: str = 'val_loss',
        patience: int = 12,
        restore_best_weights: bool = True,
        verbose: int = 1
    ):
        """Ajoute un callback d'arrêt précoce"""
        callback = keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=restore_best_weights,
            verbose=verbose
        )
        self.callbacks.append(callback)
        return self
    
    def add_csv_logger(self, filename: str = "training_history.csv"):
        """Ajoute un callback de log CSV"""
        callback = keras.callbacks.CSVLogger(filename)
        self.callbacks.append(callback)
        return self
    
    def get_callbacks(self) -> List:
        """Retourne la liste des callbacks"""
        return self.callbacks
    
    def build_default_callbacks(self):
        """Configure les callbacks par défaut"""
        return (self
                .add_model_checkpoint()
                .add_reduce_lr()
                .add_early_stopping()
                .add_csv_logger())

