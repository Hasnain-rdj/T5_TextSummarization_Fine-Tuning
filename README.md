# T5 Text Summarization Fine-Tuning

Fine-tuning T5-small model on the CNN/DailyMail dataset for abstractive text summarization using LoRA (Low-Rank Adaptation) and PyTorch.

## 📋 Project Overview

This project implements a complete pipeline for fine-tuning the T5-small model for text summarization tasks. It uses Parameter-Efficient Fine-Tuning (PEFT) with LoRA to reduce computational requirements while maintaining model performance.

### Key Features

- **Model**: T5-small (60M parameters)
- **Dataset**: CNN/DailyMail (5% sample for efficient training)
- **Technique**: LoRA (Low-Rank Adaptation)
- **Training**: Mixed precision (FP16) for faster training
- **Evaluation**: ROUGE metrics (ROUGE-1, ROUGE-2, ROUGE-L)
- **Output**: Trained model saved in both `.pkl` and HuggingFace format

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended: 2x T4 or better)
- 16GB+ GPU memory

### Installation

```bash
pip install transformers datasets peft evaluate rouge-score torch accelerate bitsandbytes
```

### Dataset

Download the CNN/DailyMail dataset from [Kaggle](https://www.kaggle.com/datasets/gowrishankarp/newspaper-text-summarization-cnn-dailymail) and place it in the `cnn_dailymail/` directory:

```
cnn_dailymail/
├── train.csv
├── validation.csv
└── test.csv
```

### Training

Open and run the Jupyter notebook:

```bash
jupyter notebook T5_Fine_Tuning.ipynb
```

**Run cells in order**: 2 → 6 → 12 → 14 → 16 → 18 → 20 → 22 → 24

## 📊 Model Configuration

### LoRA Configuration

```python
r = 8                    # Rank of LoRA matrices
lora_alpha = 32          # Scaling factor
lora_dropout = 0.1       # Dropout probability
target_modules = ["q", "v"]  # Target attention modules
```

### Training Configuration

```python
num_train_epochs = 2
per_device_train_batch_size = 4
gradient_accumulation_steps = 2
learning_rate = 5e-4
eval_strategy = "epoch"
fp16 = True  # Mixed precision training
```

## 📁 Project Structure

```
Task2/
├── T5_Fine_Tuning.ipynb          # Main training notebook
├── cnn_dailymail/                # Dataset directory (not included)
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── final_model/                  # Saved fine-tuned model
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── tokenizer files...
│   └── README.md
├── t5_finetuned_model.pkl       # Complete model package
├── README.md                     # This file
└── .gitignore                    # Git ignore rules
```

## 🎯 Usage

### Loading the Trained Model

**Option 1: Load from .pkl file**

```python
import pickle

with open('t5_finetuned_model.pkl', 'rb') as f:
    model_package = pickle.load(f)

model = model_package['model']
tokenizer = model_package['tokenizer']
```

**Option 2: Load from HuggingFace format**

```python
from transformers import T5Tokenizer, T5ForConditionalGeneration
from peft import PeftModel

tokenizer = T5Tokenizer.from_pretrained('./final_model')
base_model = T5ForConditionalGeneration.from_pretrained('t5-small')
model = PeftModel.from_pretrained(base_model, './final_model')
```

### Generate Summaries

```python
def generate_summary(article_text, max_length=128):
    input_text = f"summarize: {article_text}"
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
    
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        num_beams=4,
        length_penalty=2.0,
        early_stopping=True,
        no_repeat_ngram_size=2
    )
    
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return summary

# Example usage
article = "Your long article text here..."
summary = generate_summary(article)
print(summary)
```

## 📈 Results

The model is evaluated using ROUGE metrics:

- **ROUGE-1**: Measures unigram overlap
- **ROUGE-2**: Measures bigram overlap  
- **ROUGE-L**: Measures longest common subsequence

Evaluation is performed at the end of each epoch on the validation set.

## 🔧 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
- Reduce `per_device_train_batch_size` (try 2 or 1)
- Reduce `max_length` for inputs/outputs
- Use gradient checkpointing

**2. Tokenization Errors**
- The notebook includes robust text cleaning to handle Unicode issues
- All non-ASCII characters are removed before tokenization

**3. Slow Training**
- Ensure FP16 is enabled if you have a compatible GPU
- Increase `gradient_accumulation_steps` to reduce update frequency
- Use smaller dataset sample (reduce from 5%)

## 🛠️ Technical Details

### Data Preprocessing

The notebook implements aggressive text cleaning to ensure compatibility with T5's SentencePiece tokenizer:

1. Unicode normalization (NFD)
2. ASCII-only filtering
3. Control character removal
4. Whitespace normalization
5. Minimum length validation

### Training Pipeline

1. **Load Dataset**: CSV files from CNN/DailyMail
2. **Sample Data**: 5% random sampling for efficiency
3. **Clean Text**: Remove problematic characters
4. **Tokenize**: T5Tokenizer with max_length=512
5. **Apply LoRA**: Add trainable adapter layers
6. **Train**: 2 epochs with mixed precision
7. **Evaluate**: ROUGE scores on validation set
8. **Save**: Model in .pkl and HuggingFace format

## 📝 License

This project is for educational purposes. The CNN/DailyMail dataset and T5 model have their own respective licenses.

## 🙏 Acknowledgments

- **T5 Model**: [Google Research](https://github.com/google-research/text-to-text-transfer-transformer)
- **Dataset**: [CNN/DailyMail Summarization Dataset](https://huggingface.co/datasets/cnn_dailymail)
- **LoRA**: [Microsoft Research](https://github.com/microsoft/LoRA)
- **Hugging Face**: For transformers and PEFT libraries

## 📧 Contact

For questions or issues, please open an issue in the repository.

---

**Note**: This project requires the CNN/DailyMail dataset which is not included in the repository. Please download it separately from Kaggle or Hugging Face.
