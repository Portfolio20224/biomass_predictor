from typing import Tuple
import tensorflow as tf
import os
from model import ModelConfig
from .processing import DataPreprocessor, load_image
def build_dataset(df, preprocessor, BASE_PATH, img_size, training, batch_size):
    def gen():
        for _, row in df.iterrows():
            yield {
                "image": load_image(os.path.join(BASE_PATH, row["image_path"]), img_size),
                "numerical": preprocessor.extract_numerical(row),
                "state_idx": preprocessor.STATE_TO_IDX.get(row["State"], 0),
                "species_idx": preprocessor.SPECIES_TO_IDX.get(row["Species"], 0),
            }, [
                float(row.get(k, 0.0) or 0.0)
                for k in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]
            ]

    output_signature = (
        {
            "image": tf.TensorSpec((img_size, img_size, 3), tf.float32),
            "numerical": tf.TensorSpec((6,), tf.float32),
            "state_idx": tf.TensorSpec((), tf.int32),
            "species_idx": tf.TensorSpec((), tf.int32),
        },
        tf.TensorSpec((5,), tf.float32),
    )

    ds = tf.data.Dataset.from_generator(gen, output_signature=output_signature)

    if training:
        ds = ds.shuffle(512)

    return (
        ds
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

class DatasetBuilder:
    """Gestionnaire de construction des datasets"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.preprocessor = DataPreprocessor()
        self.train_ds = None
        self.val_ds = None
    
    def build_datasets(self, train_df, test_df):
        """Construit les datasets d'entraînement et de validation"""
        self.train_ds = build_dataset(
            train_df,
            self.preprocessor,
            self.config.base_path,
            self.config.img_size,
            shuffle=True,
            batch_size=self.config.batch_size
        )
        
        self.val_ds = build_dataset(
            test_df,
            self.preprocessor,
            self.config.base_path,
            self.config.img_size,
            shuffle=False,
            batch_size=self.config.batch_size
        )
        
        return self.train_ds, self.val_ds
    
    def get_datasets(self) -> Tuple:
        """Retourne les datasets construits"""
        if self.train_ds is None or self.val_ds is None:
            raise ValueError("Datasets non construits. Appelez build_datasets() d'abord.")
        return self.train_ds, self.val_ds