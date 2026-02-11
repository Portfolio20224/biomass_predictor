class ModelConfig:
    """Configuration du modèle et de l'entraînement"""
    
    def __init__(
        self,
        base_path: str,
        model_path: str,
        img_size: int = 224,
        batch_size: int = 32,
        num_states: int = 10,
        num_species: int = 5,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 100
    ):
        self.base_path = base_path
        self.model_path = model_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.num_states = num_states
        self.num_species = num_species
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs