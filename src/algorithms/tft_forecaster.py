"""
Temporal Fusion Transformer implementation using pytorch-forecasting.
Leverages deep learning to establish multivariate time-series predictions.
"""
import pandas as pd
import pytorch_lightning as pl
import torch

try:
    from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
    from pytorch_forecasting.metrics import QuantileLoss
    FORECASTING_AVAILABLE = True
except ImportError:
    FORECASTING_AVAILABLE = False

class TFTNASCARForecaster:
    def __init__(self):
        self.model = None
        self.trainer = None
        
    def prepare_data(self, df):
        """
        Maps a standard NASCAR chronological dataframe strictly into PyTorch time-series tensors.
        Extremely sensitive to data consistency per driver sequence block.
        """
        if not FORECASTING_AVAILABLE:
            raise ImportError("pytorch-forecasting is missing.")
            
        # TimeSeriesDataSet requires strict positive integers for time indexes tracking temporal history
        df['time_idx'] = df.groupby('driver_name').cumcount()
        df['finish_position'] = pd.to_numeric(df['finish_position'], errors='coerce').fillna(20.0)
        df['average_running_position'] = pd.to_numeric(df['average_running_position'], errors='coerce').fillna(20.0)
        df['start_position'] = pd.to_numeric(df['start_position'], errors='coerce').fillna(20.0)
        
        # Purge missing categorical labels
        for cat in ["make", "team", "track_type"]:
            df[cat] = df[cat].fillna("Unknown").astype(str)
            
        return df

    def train(self, df_train, max_encoder_length=5, max_prediction_length=1):
        """
        Trains the TFT model mapping static grouping categoricals vs unspooling temporal momentum elements.
        """
        df_train = self.prepare_data(df_train)
        
        training_dataset = TimeSeriesDataSet(
            df_train,
            time_idx="time_idx",
            target="finish_position",
            group_ids=["driver_name"],
            min_encoder_length=1,
            max_encoder_length=max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=max_prediction_length,
            static_categoricals=["make", "team"],
            static_reals=[],
            time_varying_known_categoricals=["track_type"],
            time_varying_known_reals=["time_idx", "start_position"],
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=["finish_position", "average_running_position"],
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True
        )

        train_dataloader = training_dataset.to_dataloader(train=True, batch_size=32, num_workers=0)
        
        # Define model Architecture
        self.model = TemporalFusionTransformer.from_dataset(
            training_dataset,
            learning_rate=0.03,
            hidden_size=16,
            attention_head_size=1,
            dropout=0.1,
            hidden_continuous_size=8,
            output_size=7,  # Default quantiles 
            loss=QuantileLoss(),
            reduce_on_plateau_patience=2,
        )

        # Train model locally
        self.trainer = pl.Trainer(
            max_epochs=2,
            accelerator="cpu",
            gradient_clip_val=0.1,
            logger=False,
            enable_checkpointing=False
        )
        
        print("Training Temporal Fusion Transformer (Deep Learning)...")
        self.trainer.fit(
            self.model,
            train_dataloaders=train_dataloader,
        )
        return training_dataset
        
    def predict(self, df_test, dataset_parameters):
        if not self.model:
            raise ValueError("Model must be trained first.")
            
        df_test = self.prepare_data(df_test)
        predict_dataset = TimeSeriesDataSet.from_parameters(dataset_parameters, df_test, predict=True, stop_randomization=True)
        predict_dataloader = predict_dataset.to_dataloader(train=False, batch_size=32, num_workers=0)
        
        predictions = self.trainer.predict(self.model, dataloaders=predict_dataloader)
        return predictions
