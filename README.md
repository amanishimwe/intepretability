# Interpretability
This project focused on interpreting r1-1.5b(only SFT trained), and DeepScaler(RL trained) to explore performance and reasoning of the two small models.

## Overview

- **r1-1.5b**: A 1.5 billion parameter model trained using Supervised Fine-Tuning (SFT) only
- **DeepScaler**: A model trained using Reinforcement Learning (RL) techniques

The goal is to explore and compare the performance, reasoning capabilities, and internal mechanisms of these models to understand how different the training approaches affect model behavior and interpretability, given these models have the same architecture.

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch
- Transformers library
- Required dependencies (see `requirements_minimal.txt` for core packages)

### Model Access

**DeepScaleR-1.5B-Preview** is publicly available on Hugging Face:
- **Model URL**: [https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview)
- **License**: MIT (free to use)
- **Size**: 1.78B parameters
- **Training**: RL-trained from DeepSeek-R1-Distill-Qwen-1.5B

**r1-1.5b** (SFT-trained) - access details to be determined

## Usage

### Quick Start

1. **Test Model Access**:
```bash
python test_model_access.py
```

2. **Load DeepScaleR Model**:
```bash
python load_deepscaler.py
```

### Model Analysis

This project provides tools to analyze:

- **Performance comparison** between SFT-trained (r1-1.5b) and RL-trained (DeepScaler) models
- **Reasoning patterns** and decision-making processes
- **Internal representations** and attention mechanisms
- **Behavioral differences** across various tasks and domains

### Key Features

- Model performance evaluation on benchmark tasks
- Attention visualization and analysis
- Feature attribution and importance scoring
- Behavioral analysis across different input types
- Comparative analysis between training approaches

## Research Goals

- Understand how SFT vs RL training affects model interpretability
- Identify strengths and weaknesses of each training approach
- Develop better tools for analyzing small language models
- Contribute to the field of AI interpretability research 