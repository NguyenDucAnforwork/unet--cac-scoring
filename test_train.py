#!/usr/bin/env python3
"""Test script for training without interactive prompts"""

import os
import pathlib
import sys
from datetime import datetime

# Add current directory to path
sys.path.append(str(pathlib.Path.cwd()))

# Set environment variables
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Import training modules
from src.models.train_model import train_model, prompt_parser
from src.models.lib.config import UNetPPConfig
from src.models.lib.loss import categorical_focal_loss

def test_train():
    """Test training with minimal config"""
    
    # Create mock answer (similar to interactive prompt result)
    mock_answer = {
        'model_name': 'test-model',
        'model_mode': 'mobile',
        'use_default_config': True,
        'batch_size': '2',  # Very small for testing
        'shuffle_size': '8',
        'epochs': '1',  # Just 1 epoch for test
        'loss_func': 'Focal',
        'alpha': '0.25',
        'gamma': '2',
        'use_lr_scheduler': False,
        'learning_rate': '0.001',
        'learning_rate_decay': '0.95',
        'learning_rate_step': '10',
        'weight': '0.5',
        'delta': '0.6',
        'depth': '5',
        'input_dim': '512,512,1',
        'batch_norm': True,
        'deep_supervision': True,
        'filter_list': '16,32,64,128,256',
        'downsample_iteration': '4,3,2,2,1',
        'upsample_mode': 'transpose'
    }
    
    # Parse the mock answer
    parsed_answer = prompt_parser(mock_answer)
    
    print(f"Testing with model name: {parsed_answer['model_name']}")
    
    # Create test config
    config = UNetPPConfig(
        model_name=parsed_answer.get("model_name"),
        upsample_mode="transpose",
        depth=3,  # Reduced for faster testing
        input_dim=[512, 512, 1],
        batch_norm=True,
        model_mode="mobile",
        n_class={"bin": 1},
        deep_supervision=True,
        filter_list=[16, 32, 64],  # Reduced filters
        downsample_iteration=[2, 2, 1],  # Reduced iterations
    )
    
    # Test loss function
    loss_func = [categorical_focal_loss(alpha=0.25, gamma=2.0)]
    
    project_root_path = pathlib.Path.cwd()
    
    try:
        print("Starting test training...")
        train_model(
            project_root_path,
            parsed_answer,
            config,
            custom=True,
            batch_size=2,
            shuffle_size=8,
            epochs=1,
            loss_function_list=loss_func,
            learning_rate=0.001,
        )
        print("Test training completed successfully!")
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_train()