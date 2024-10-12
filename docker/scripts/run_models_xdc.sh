#!/bin/bash

# Execute restart_queue script to make TRAINING models as PENDING
ASSET="XDC"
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
tmux new-session -d -s "ml_xdc_models" -n "xdc_models"

tmux split-window -h
tmux split-window -v
tmux select-pane -t 0
tmux split-window -v

# Run XDC models in each pane with descriptive names
create_pane 0 "XDC_1M" "python -m app.ml_models.prod.06_xdc_1m_from_xdc_8h_multi"
create_pane 1 "XDC_2M" "python -m app.ml_models.prod.07_xdc_2m_from_xdc_8h_multi"
create_pane 2 "XDC_3M" "python -m app.ml_models.prod.08_xdc_3m_from_xdc_8h_multi"
create_pane 3 "XDC_6M" "python -m app.ml_models.prod.09_xdc_6m_from_xdc_7d_multi"

# Prevent the container from exiting
tail -f /dev/null