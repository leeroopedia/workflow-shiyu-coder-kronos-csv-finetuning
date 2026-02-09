#!/usr/bin/env python3
"""Validate finetuned Kronos models by running predictions on held-out test data.

Loads the finetuned tokenizer and predictor, generates predictions on the test
portion of the CSV data, and optionally visualizes the results.

Usage:
    python scripts/validate.py --config config/default.yaml
    python scripts/validate.py --config config/default.yaml --pred-len 48 --save-plot results.png
"""

import argparse
import logging

import numpy as np
import pandas as pd
import torch

from src.model import KronosTokenizer, Kronos, KronosPredictor
from src.utils.config import CustomFinetuneConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Validate finetuned Kronos models on test data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--pred-len', type=int, default=None, help='Prediction length (default: from config)')
    parser.add_argument('--lookback', type=int, default=None, help='Lookback window (default: from config)')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--top-p', type=float, default=0.9, help='Nucleus sampling threshold')
    parser.add_argument('--sample-count', type=int, default=5, help='Number of samples to average')
    parser.add_argument('--save-plot', type=str, default=None, help='Path to save prediction plot')
    args = parser.parse_args()

    config = CustomFinetuneConfig(args.config)
    pred_len = args.pred_len or config.predict_window
    lookback = args.lookback or config.lookback_window

    logger.info("Loading finetuned models...")
    tokenizer = KronosTokenizer.from_pretrained(config.tokenizer_best_model_path)
    model = Kronos.from_pretrained(config.basemodel_best_model_path)
    predictor = KronosPredictor(model, tokenizer, max_context=config.max_context)
    logger.info(f"Models loaded. Device: {predictor.device}")

    logger.info(f"Loading test data from: {config.data_path}")
    df = pd.read_csv(config.data_path)
    df['timestamps'] = pd.to_datetime(df['timestamps'])
    df = df.sort_values('timestamps').reset_index(drop=True)

    # Use the test portion of data
    total_len = len(df)
    test_start = int(total_len * (config.train_ratio + config.val_ratio))
    test_df = df.iloc[test_start:].reset_index(drop=True)

    if len(test_df) < lookback + pred_len:
        logger.warning(
            f"Test data ({len(test_df)} rows) is smaller than lookback + pred_len ({lookback + pred_len}). "
            f"Using the last {lookback + pred_len} rows of the full dataset instead."
        )
        test_df = df.iloc[-(lookback + pred_len):].reset_index(drop=True)

    # Extract historical and future portions
    hist_df = test_df.iloc[:lookback]
    future_df = test_df.iloc[lookback:lookback + pred_len]

    x_timestamp = hist_df['timestamps']
    y_timestamp = future_df['timestamps']

    feature_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
    input_df = hist_df[feature_cols].copy()

    logger.info(f"Running prediction: lookback={lookback}, pred_len={pred_len}, samples={args.sample_count}")
    pred_df = predictor.predict(
        input_df, x_timestamp, y_timestamp, pred_len,
        T=args.temperature, top_p=args.top_p, sample_count=args.sample_count,
    )

    # Compare with ground truth
    gt_df = future_df[feature_cols].copy()
    gt_df.index = y_timestamp

    logger.info("\n--- Prediction vs Ground Truth (close price) ---")
    comparison = pd.DataFrame({
        'predicted_close': pred_df['close'].values,
        'actual_close': gt_df['close'].values,
    }, index=y_timestamp)
    comparison['error'] = comparison['predicted_close'] - comparison['actual_close']
    comparison['pct_error'] = comparison['error'] / comparison['actual_close'] * 100

    mae = np.mean(np.abs(comparison['error']))
    rmse = np.sqrt(np.mean(comparison['error'] ** 2))
    mape = np.mean(np.abs(comparison['pct_error']))

    logger.info(f"MAE (close):  {mae:.4f}")
    logger.info(f"RMSE (close): {rmse:.4f}")
    logger.info(f"MAPE (close): {mape:.2f}%")

    if args.save_plot:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

            # Close price
            axes[0].plot(hist_df['timestamps'].values, hist_df['close'].values, label='Historical', color='blue')
            axes[0].plot(y_timestamp.values, gt_df['close'].values, label='Ground Truth', color='green')
            axes[0].plot(y_timestamp.values, pred_df['close'].values, label='Predicted', color='red', linestyle='--')
            axes[0].set_ylabel('Close Price')
            axes[0].legend()
            axes[0].set_title('Close Price: Prediction vs Ground Truth')

            # Volume
            axes[1].bar(hist_df['timestamps'].values, hist_df['volume'].values, label='Historical', color='blue', alpha=0.5, width=0.8)
            axes[1].bar(y_timestamp.values, gt_df['volume'].values, label='Ground Truth', color='green', alpha=0.5, width=0.8)
            axes[1].bar(y_timestamp.values, pred_df['volume'].values, label='Predicted', color='red', alpha=0.5, width=0.8)
            axes[1].set_ylabel('Volume')
            axes[1].legend()
            axes[1].set_title('Volume: Prediction vs Ground Truth')

            plt.tight_layout()
            plt.savefig(args.save_plot, dpi=150)
            logger.info(f"Plot saved to: {args.save_plot}")
        except ImportError:
            logger.warning("matplotlib not available, skipping plot generation")

    logger.info("Validation completed.")


if __name__ == "__main__":
    main()
