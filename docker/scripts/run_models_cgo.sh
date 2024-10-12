#!/bin/bash

# Execute restart_queue script to make TRAINING models as PENDING
ASSET="CGO"
python -m app.ml_models.restart_queue "$ASSET"

# Function to create a tmux pane, name it, and run a command
create_pane() {
    local pane_number=$1
    local pane_name=$2
    local python_command=$3

    tmux select-pane -t $pane_number
    tmux send-keys "tmux select-pane -T '$pane_name'" C-m
    tmux send-keys "$python_command" C-m
}

# Create a new tmux session with 4 panes in a 2x2 layout
tmux new-session -d -s "ml_cgo_models" -n "cgo_models"

tmux split-window -h
tmux split-window -v
tmux select-pane -t 0
tmux split-window -v

# Run CGO models in each pane with descriptive names
create_pane 0 "CGO_1M" "python -m app.ml_models.prod.10_cgo_1m_from_cgo_8h_multi"
create_pane 1 "CGO_2M" "python -m app.ml_models.prod.11_cgo_2m_from_cgo_8h_multi"
create_pane 2 "CGO_3M" "python -m app.ml_models.prod.12_cgo_3m_from_cgo_7d_multi"
create_pane 3 "CGO_6M" "python -m app.ml_models.prod.13_cgo_6m_from_cgo_7d_multi"

# Prevent the container from exiting
tail -f /dev/null