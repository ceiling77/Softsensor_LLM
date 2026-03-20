#!/bin/bash

# SE-LLM C5 Soft Sensor Training Script

echo "Starting SE-LLM C5 Soft Sensor Training..."

python run.py \
    --is_training 1 \
    --model_id C5_SoftSensor \
    --root_path ./dataset/C5 \
    --data_path C5.csv \
    --seq_len 96 \
    --label_len 48 \
    --token_len 48 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --weight_decay 1e-4 \
    --train_epochs 100 \
    --patience 10 \
    --mlp_hidden_dim 512 \
    --mlp_hidden_layers 3 \
    --dropout 0.1 \
    --gpu 0

echo "Training completed!"
