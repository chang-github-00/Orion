#!/bin/bash
# launch_napari_loop.sh - Automatically restart napari service when it exits

# Configuration
NAPARI_SCRIPT="napari_mp.py"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAPARI_PATH="$SCRIPT_DIR/$NAPARI_SCRIPT"
LOG_FILE="$SCRIPT_DIR/napari_service.log"
MAX_RESTARTS=0  # 0 means unlimited restarts
RESTART_DELAY=2  # Wait 2 seconds before restarting

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Counter for restarts
restart_count=0

# Function to log messages
log_message() {
    echo -e "${1}" | tee -a "$LOG_FILE"
}

# Function to check if script exists
if [ ! -f "$NAPARI_PATH" ]; then
    log_message "${RED}Error: $NAPARI_SCRIPT not found at $NAPARI_PATH${NC}"
    exit 1
fi

# Trap Ctrl+C to exit cleanly
trap 'log_message "${YELLOW}Received interrupt signal. Stopping napari service...${NC}"; exit 0' INT TERM

log_message "${GREEN}=== Napari Service Auto-Restart Script ===${NC}"
log_message "Script path: $NAPARI_PATH"
log_message "Log file: $LOG_FILE"
log_message "Press Ctrl+C to stop"
log_message ""

# Main loop
while true; do
    # Increment restart counter
    if [ $restart_count -gt 0 ]; then
        log_message "${YELLOW}Restarting napari service (attempt #$restart_count)...${NC}"
    else
        log_message "${GREEN}Starting napari service...${NC}"
    fi

    # Record start time
    start_time=$(date '+%Y-%m-%d %H:%M:%S')
    log_message "Started at: $start_time"

    # Launch napari service
    python3 "$NAPARI_PATH" 2>&1 | tee -a "$LOG_FILE"
    exit_code=$?

    # Record end time
    end_time=$(date '+%Y-%m-%d %H:%M:%S')
    log_message "Exited at: $end_time with code: $exit_code"

    # Increment restart counter
    restart_count=$((restart_count + 1))

    # Check if we've exceeded max restarts
    if [ $MAX_RESTARTS -gt 0 ] && [ $restart_count -gt $MAX_RESTARTS ]; then
        log_message "${RED}Maximum restart limit ($MAX_RESTARTS) reached. Exiting.${NC}"
        exit 1
    fi

    # Wait before restarting
    log_message "${YELLOW}Waiting ${RESTART_DELAY} seconds before restart...${NC}"
    log_message ""
    sleep $RESTART_DELAY
done
