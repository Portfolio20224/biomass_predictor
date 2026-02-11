from tensorflow import keras
from keras import layers
import tensorflow as tf
import numpy as np

class PastureModel(keras.Model):
    def __init__(self, image_encoder, num_states, num_species):
        super().__init__()
        
        self.image_encoder = image_encoder
        self.num_states = num_states
        self.num_species = num_species
        self.img_feature_dim = 1280 
        
    def build(self, input_shape):
        """Construit le modèle avec les bonnes dimensions"""
        super().build(input_shape)
        
        self.state_emb = layers.Embedding(self.num_states, 4)
        self.species_emb = layers.Embedding(self.num_species, 10)
        
        self.num_encoder = keras.Sequential([
            layers.Dense(32, activation="relu"),
            layers.BatchNormalization(),
            layers.Dense(16, activation="relu"),
        ], name="numerical_encoder")
        
        self.tab_fusion = layers.Dense(32, activation="relu", name="tabular_fusion")
        
        self.img_proj = layers.Dense(256, activation="relu", name="image_projection")
        
        self.attn = layers.MultiHeadAttention(num_heads=4, key_dim=32, name="attention")
        
        self.head = keras.Sequential([
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(5, dtype="float32"),
        ], name="regression_head")
        
        dummy_state = tf.constant([0], dtype=tf.int32)
        _ = self.state_emb(dummy_state)
        
        dummy_species = tf.constant([0], dtype=tf.int32)
        _ = self.species_emb(dummy_species)
        
        dummy_numerical = tf.constant(np.zeros((1, 6)), dtype=tf.float32)
        _ = self.num_encoder(dummy_numerical)
        
        dummy_img = tf.constant(np.zeros((1, self.img_feature_dim)), dtype=tf.float32)
        _ = self.img_proj(dummy_img)
        
        dummy_tab = tf.constant(np.zeros((1, 30)), dtype=tf.float32)
        _ = self.tab_fusion(dummy_tab)
        
        dummy_query = tf.constant(np.zeros((1, 1, 256)), dtype=tf.float32)
        dummy_value = tf.constant(np.zeros((1, 1, 32)), dtype=tf.float32)
        _ = self.attn(dummy_query, dummy_value, dummy_value)
        
        dummy_head = tf.constant(np.zeros((1, 512)), dtype=tf.float32)
        _ = self.head(dummy_head)
        
        print(f"Model built with image feature dim: {self.img_feature_dim}")
    
    def call(self, inputs, training=False):
        img_features = self.image_encoder(inputs["image"], training=False)  
        img_projected = self.img_proj(img_features)  
        
        numerical_features = self.num_encoder(inputs["numerical"], training=training)  
        state_emb = self.state_emb(inputs["state_idx"]) 
        species_emb = self.species_emb(inputs["species_idx"])  
        
        tab_features = tf.concat([numerical_features, state_emb, species_emb], axis=1)  
        tab_fused = self.tab_fusion(tab_features) 
        
        img_query = tf.expand_dims(img_projected, axis=1)  
        tab_key_value = tf.expand_dims(tab_fused, axis=1) 
        
        attended = self.attn(
            query=img_query,
            value=tab_key_value,
            key=tab_key_value,
            training=training
        )
        
        attended = tf.squeeze(attended, axis=1)
        
        combined = tf.concat([img_projected, attended], axis=1)  
        
        output = self.head(combined, training=training) 
        
        return output