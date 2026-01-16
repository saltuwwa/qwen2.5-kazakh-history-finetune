# Qwen2.5-7B Fine-tuning for Kazakhstan History

Fine-tuning Qwen2.5-7B-Instruct model for answering questions about Kazakhstan history using Supervised Fine-Tuning (SFT) with LoRA adapters.

## 📋 Overview

This project provides a complete pipeline for fine-tuning the Qwen2.5-7B-Instruct model on a question-answer dataset about Kazakhstan history (17th-18th centuries). The model is trained to answer questions in **three languages**: Kazakh, Russian, and English, with a focus on accurate historical facts, dates, and events.

### Key Features

- 🎯 **Multilingual Support**: Answers in Kazakh, Russian, and English
- 📚 **Balanced Dataset**: 237 examples (~79 per language)
- 🔬 **LoRA Fine-tuning**: Efficient parameter-efficient fine-tuning
- 🎓 **Educational Focus**: Teacher-style responses for students preparing for UNT (Unified National Testing)
- 📊 **Evaluation Metrics**: ROUGE, BLEU, and BERTScore
- ☁️ **Hugging Face Integration**: Easy deployment and sharing

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended: RTX 5090 or similar with 24GB VRAM)
- Hugging Face account and token

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd fine-tuning-test1
```

2. Install dependencies:
```bash
pip install datasets huggingface_hub transformers accelerate
pip install trl>=0.12.0 peft>=0.7.0
pip install bitsandbytes
pip install evaluate rouge_score nltk bert_score sentencepiece
```

3. Authenticate with Hugging Face:
```python
from huggingface_hub import login
login()  # Enter your HF token
```

## 📁 Project Structure

```
fine-tuning-test1/
├── datasets/                          # Dataset files
│   ├── 7synyp_teacher_sft.jsonl       # Original dataset (13 examples)
│   ├── 7synyp_teacher_sft_expanded.jsonl  # Expanded dataset (79 examples)
│   └── 7synyp_teacher_sft_balanced.jsonl  # Balanced multilingual (237 examples)
├── scripts/                           # Utility scripts
│   ├── expand_dataset.py              # Dataset expansion utilities
│   ├── create_balanced_quality.py     # Multilingual balancing
│   ├── check_dataset_stats.py         # Dataset statistics
│   └── ...
├── qazaqstan_tarihi_data/             # Source PDF textbooks (not included in git)
├── qwen2.5_tarih_finetune.ipynb      # Main training notebook
├── README.md                          # This file
└── .gitignore                         # Git ignore rules
```

## 📊 Dataset

The training dataset (`7synyp_teacher_sft_balanced.jsonl`) contains **237 question-answer pairs** based on Kazakhstan history textbooks (7th grade, pages 6-35, covering 17th-18th centuries).

### Dataset Format

Each example follows the chat template format:
```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an experienced assistant on Kazakhstan history..."
    },
    {
      "role": "user",
      "content": "When was the Dzungar Khanate founded?"
    },
    {
      "role": "assistant",
      "content": "The Dzungar Khanate was founded in 1635 by Batyr kontayshy."
    }
  ]
}
```

### Dataset Statistics

- **Total Examples**: 237
- **Languages**: Kazakh (~79), Russian (~79), English (~79)
- **Topics**: Dzungar conflicts, Russian Empire relations, Kazakh Khanate history
- **Time Period**: 17th-18th centuries
- **Source**: Scanned PDF textbooks (OCR processed)

## 🔧 Training

### Using Google Colab

1. Open `qwen2.5_tarih_finetune.ipynb` in Google Colab
2. Upload the dataset file (`7synyp_teacher_sft_balanced.jsonl`) using Files → Upload
3. Run all cells sequentially

### Training Configuration

```python
CONFIG = {
    "base_model": "Qwen/Qwen2.5-7B-Instruct",
    "num_epochs": 3,
    "batch_size": 2,
    "gradient_accumulation": 4,
    "learning_rate": 2e-4,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "use_4bit": True,  # 4-bit quantization for memory efficiency
}
```

### Optimizations

- **4-bit Quantization**: Reduces VRAM usage to ~4-5GB
- **LoRA Adapters**: Only ~0.1% of parameters are trainable
- **Gradient Checkpointing**: Further memory savings
- **BF16/FP16 Precision**: Automatic based on GPU capability

### GPU Requirements

- **Minimum**: 16GB VRAM (with 4-bit quantization)
- **Recommended**: 24GB VRAM (RTX 5090, A6000, etc.)
- **Without Quantization**: ~14GB VRAM required

## 📈 Results

The fine-tuned model shows improved performance on Kazakhstan history questions:

- **ROUGE-L**: Improved over base model
- **BLEU Score**: Improved accuracy
- **BERTScore**: Better semantic similarity
- **Multilingual**: Consistent quality across Kazakh, Russian, and English

### Example Responses

**Question (Kazakh)**: "Қашан жоңғарлар отты қару қолдана бастады?"  
**Answer**: "XVII ғасырдың соңында жоңғарлар отты қаруды, соның ішінде зеңбіректерді қолдана бастады."

**Question (Russian)**: "Когда было создано Джунгарское ханство?"  
**Answer**: "Джунгарское ханство было создано в 1635 году Батыром контайшы."

**Question (English)**: "Who taught the Dzungars to cast cannons?"  
**Answer**: "Swedish prisoner Johann Gustav Renat taught the Dzungars to cast cannons in the late 17th - early 18th century."

## 🛠️ Usage

### Loading the Fine-tuned Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Saltanaaaaaaat/qwen2p5-7b-kazakh-history"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Generate response
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "When was the Dzungar Khanate founded?"}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## 📝 Dataset Creation

The dataset was created from scanned PDF textbooks using:

1. **OCR**: Tesseract OCR with Kazakh and Russian language support
2. **Text Processing**: Cleaning and chunking historical text
3. **Question Generation**: Converting textbook content to Q&A format
4. **Translation**: Balancing across Kazakh, Russian, and English
5. **Quality Control**: Fixing transliteration errors (e.g., "джунгар" → "жоңғар" in Kazakh)

## 🔍 Evaluation

The notebook includes comprehensive evaluation with:

- **ROUGE** (Recall-Oriented Understudy for Gisting Evaluation)
- **BLEU** (Bilingual Evaluation Understudy)
- **BERTScore** (Contextual Embedding-based Metrics)

Results are compared against the base Qwen2.5-7B-Instruct model.

## 📚 Model Card

The fine-tuned model is available on Hugging Face:
- **Model**: [Saltanaaaaaaat/qwen2p5-7b-kazakh-history](https://huggingface.co/Saltanaaaaaaat/qwen2p5-7b-kazakh-history)
- **Dataset**: [Saltanaaaaaaat/kazakh-history-7synyp](https://huggingface.co/datasets/Saltanaaaaaaat/kazakh-history-7synyp)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project uses the Apache 2.0 License (same as Qwen2.5-7B-Instruct).

## 🙏 Acknowledgments

- **Base Model**: Qwen2.5-7B-Instruct by Alibaba Cloud
- **Training Framework**: Hugging Face Transformers, TRL, PEFT
- **Dataset Source**: Kazakhstan History Textbooks (Grades 5-11)

## ⚠️ Limitations

- **Narrow Focus**: Model specializes in 17th-18th century Kazakhstan history
- **Limited Scope**: May not perform well on other historical periods
- **Data Quality**: Depends on OCR quality from scanned PDFs
- **Language Quality**: Kazakh transliteration requires careful review

## 📞 Contact

For questions or issues, please open an issue on GitHub.

---

**Note**: The PDF source files (`qazaqstan_tarihi_data/`) are not included in the repository due to size and copyright considerations. Please refer to the original educational materials for source documents.

