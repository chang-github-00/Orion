#!/bin/bash

# Create log directory (optional but recommended)
LOG_DIR="logs"
mkdir -p ${LOG_DIR}

echo "===== Starting runs at $(date) =====" >> ${LOG_DIR}/run_history.log

# ---------------------------
# MicroVQA Baselines
# ---------------------------

echo "Running MicroVQA - gpt-5" | tee -a ${LOG_DIR}/microvqa_gpt5.log
python run_microvqa_llm_baselines.py --model gpt-5 \
>> ${LOG_DIR}/microvqa_gpt5.log 2>&1

echo "Running MicroVQA - claude-sonnet-4-5-20250929" | tee -a ${LOG_DIR}/microvqa_claude.log
python run_microvqa_llm_baselines.py --model claude-sonnet-4-5-20250929 \
>> ${LOG_DIR}/microvqa_claude.log 2>&1


# ---------------------------
# Search Baselines
# ---------------------------

echo "Running Search - gpt-5 (all benchmark)" | tee -a ${LOG_DIR}/search_gpt5.log
python run_search_baselines.py --model gpt-5 --benchmark all \
>> ${LOG_DIR}/search_gpt5.log 2>&1

echo "Running Search - claude-sonnet-4-5-20250929 (all benchmark)" | tee -a ${LOG_DIR}/search_claude.log
python run_search_baselines.py --model claude-sonnet-4-5-20250929 --benchmark all \
>> ${LOG_DIR}/search_claude.log 2>&1


echo "===== Finished runs at $(date) =====" >> ${LOG_DIR}/run_history.log