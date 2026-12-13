Offline Q&A AI (Qwen 2.5 1.5B + LoRA)

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Base Model](https://img.shields.io/badge/Model-Qwen2.5--1.5B--Instruct-green.svg)

A local question-answering assistant built by fine-tuning **Qwen/Qwen2.5-1.5B-Instruct** with **LoRA (`PEFT`)** on a custom Q&A dataset (`train_qa.json`), designed to run offline on a local PC using Python without requiring external wrappers.

## Overview

- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Fine-Tuning Technique:** LoRA (Low-Rank Adaptation) via `peft`
- **Dataset:** Custom question-and-answer pairs (`train_qa.json`)
- **Training Environment:** Google Colab
- **Local Inference:** Offline Python CLI (`torch`, `transformers`, `peft`)

## Project Structure

```text
.
├── README.md
├── LICENSE
├── train_qa.json          # Custom Q&A dataset used for fine-tuning
├── run_adapter.py         # Local Python CLI script to load base model + LoRA adapter
└── my_qa_adapter/         # Saved LoRA adapter & tokenizer files
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── tokenizer files```
```

### Clone the Repository
```bash
git clone [https://github.com/bt17butt10-cloud/Offline-ai-.git](https://github.com/bt17butt10-cloud/Offline-ai-.git)
cd Offline-ai- 
```
Quick Start
Prerequisites
Python 3.10+

8GB+ RAM recommended for CPU inference

1. Install Dependencies
pip install torch transformers peft accelerate

```Offline Note: The first run requires an internet connection to download and cache the Qwen/Qwen2.5-1.5B-Instruct base weights locally. Once cached, the assistant runs completely offline.```
Example Output:
Question: What is SpaceX?
Answer: SpaceX is a private American aerospace manufacturer and space transportation services company headquartered in Hawthorne, California. It was founded by Elon Musk in 2002, with the goal of reducing space transportation costs and enabling the colonization of Mars.
Hardware & Performance Notes
```Running a 1.5B parameter model on CPU-only hardware (such as a laptop with 8GB RAM and integrated graphics) works, though response generation takes longer and uses noticeable memory. Close heavy background applications and extra browser tabs while running inference, and lower max_new_tokens if faster replies are needed.```
License
```This project is licensed under the MIT License — see the LICENSE file for details.```





