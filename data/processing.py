import tensorflow as tf
import numpy as np
import pandas as pd

class DataPreprocessor:
    STATE_TO_IDX = {'Tas': 0, 'NSW': 1, 'WA': 2, 'Vic': 3}

    SPECIES_TO_IDX = {
        'Ryegrass_Clover': 0, 'Lucerne': 1, 'SubcloverDalkeith': 2,
        'Ryegrass': 3, 'Phalaris_Clover': 4, 'SubcloverLosa': 5,
        'Clover': 6, 'Fescue_CrumbWeed': 7, 'Phalaris_Ryegrass_Clover': 8,
        'Phalaris': 9, 'WhiteClover': 10, 'Fescue': 11,
        'Phalaris_BarleyGrass_SilverGrass_SpearGrass_Clover_Capeweed': 12,
        'Phalaris_Clover_Ryegrass_Barleygrass_Bromegrass': 13,
        'Mixed': 14,
    }

    def extract_numerical(self, row) -> np.ndarray:
        ndvi = row.get("Pre_GSHH_NDVI", 0.0)
        height = row.get("Height_Ave_cm", 0.0)

        try:
            date = pd.to_datetime(row["Sampling_Date"])
            doy = date.dayofyear
            month = date.month
            days = 366 if date.is_leap_year else 365
        except Exception:
            doy, month, days = 1, 1, 365

        features = [
            float(ndvi) if pd.notna(ndvi) else 0.0,
            float(height) if pd.notna(height) else 0.0,
            np.sin(2 * np.pi * doy / days),
            np.cos(2 * np.pi * doy / days),
            np.sin(2 * np.pi * month / 12),
            np.cos(2 * np.pi * month / 12),
        ]
        return np.array(features, dtype=np.float32)

def load_image(path, img_size):

    img = tf.keras.preprocessing.image.load_img(
        path,
        target_size=(img_size, img_size),
    )

    img = tf.keras.preprocessing.image.img_to_array(img)
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    return img