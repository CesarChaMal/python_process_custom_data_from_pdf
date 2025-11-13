# CLAUDE.md - AI Assistant Guide for PDF to Q&A Dataset Generator

## Project Overview

This repository contains a comprehensive **Machine Learning Pipeline** that transforms PDF documents into intelligent question-answer datasets and trains custom conversational AI models. The project demonstrates end-to-end ML workflow from data extraction to model deployment.

**Core Capabilities:**
- PDF text extraction and preprocessing
- AI-powered Q&A dataset generation (Ollama/OpenAI)
- Dataset management with train/test splits
- Model fine-tuning (full or LoRA/PEFT)
- Interactive model testing with conversation memory
- Automated deployment to Hugging Face Hub

**Technology Stack:**
- Python 3.8+, PyTorch, Transformers (HuggingFace)
- PyMuPDF (PDF processing), Ollama/OpenAI (LLM APIs)
- Cross-platform support (Linux, macOS, Windows)

## Repository Structure

```
python_process_custom_data_from_pdf/
├── main.py                          # Main ML pipeline (PDF → Dataset → Training → Testing)
├── requirements.txt                 # Python dependencies
├── .env.example                     # Configuration template
├── .env                            # Local configuration (gitignored)
│
├── Core Utilities/
│   ├── model_utils.py              # Model recovery, download, validation
│   ├── training_utils.py           # Training error handling, memory management
│   ├── upload_dataset.py           # Dataset upload to HF Hub
│   ├── upload_model.py             # Model upload to HF Hub
│   ├── check_hf.py                 # HF Hub connection validation
│   ├── check_gpu.py                # GPU detection and info
│   ├── gpu_cleanup.py              # GPU memory cleanup utility
│   ├── create_model_card.py        # Model card generation
│   ├── training_health_monitor.py  # Training progress monitoring
│   └── inspect_dataset.py          # Dataset inspection tool
│
├── Testing/
│   ├── test_model.py               # Interactive model testing with memory
│   └── quick_test.py               # Batch testing with predefined questions
│
├── Launcher Scripts/
│   ├── run.sh                      # Cross-platform launcher (primary entry point)
│   ├── run.bat                     # Windows batch launcher
│   ├── setup-git-lfs.sh           # Git LFS setup for large files
│   └── setup-git-lfs.bat          # Windows Git LFS setup
│
├── Documentation/
│   ├── README.md                   # Comprehensive user documentation
│   ├── ML_CONCEPTS.md              # ML concepts explained
│   ├── PYTHON_CONCEPTS_EXPLAINED.md # Python programming concepts
│   ├── model_card_template.md      # Template for model cards
│   └── CLAUDE.md                   # This file
│
├── Data Directories/
│   ├── dataset/                    # Generated datasets (gitignored)
│   │   └── jvm_troubleshooting_guide/
│   ├── models/                     # Trained models (large files gitignored)
│   │   ├── jvm_troubleshooting_model/
│   │   └── jvm_troubleshooting_dialogpt-large_full/
│   └── jvm_troubleshooting_guide.pdf  # Source PDF (gitignored)
│
└── Configuration/
    └── .github/                    # GitHub workflows (if any)
```

## File Responsibilities

### Core Pipeline Files

**main.py** (109KB - Large monolithic file)
- **Purpose**: Main orchestration of entire ML pipeline
- **Key Functions**:
  - `extract_pdf_text()`: PDF text extraction using PyMuPDF
  - `generate_qa_pairs()`: AI-powered Q&A generation (Ollama/OpenAI)
  - `create_dataset()`: Dataset creation with train/test splits
  - `train_model()`: Model fine-tuning with error recovery
  - Interactive configuration menus for dataset size/epochs
- **Workflow**: PDF → Text → Q&A → Dataset → Training → Upload → Testing
- **Important**: Contains ~2700 lines with extensive error handling and interactive prompts

### Utility Scripts

**model_utils.py**
- Model recovery from checkpoints or HF Hub
- Model validation and integrity testing
- CLI: `python model_utils.py {recover|copy|download|test}`
- Use when: Model files missing after git operations

**training_utils.py**
- Eliminates code duplication in training workflows
- GPU memory optimization strategies
- Error handling menus for training failures
- Functions: `recreate_model_with_config()`, `handle_training_error_menu()`

**upload_dataset.py**
- Standalone dataset upload to HF Hub
- Validation, error handling, overwrite logic
- CLI: `python upload_dataset.py -d ./dataset/name -n dataset_name`

**upload_model.py**
- Standalone model upload to HF Hub
- Automatic model card generation
- CLI: `python upload_model.py --model-dir ./models/name --model-id user/model`

**check_hf.py**
- Validates HF Hub authentication token
- Tests connectivity and permissions
- Use: `python check_hf.py` before uploads

**check_gpu.py**
- GPU detection and memory information
- Provides hardware recommendations
- Automatically called during setup

**gpu_cleanup.py**
- Interactive GPU memory management
- Kill GPU processes, clear cache, reset GPU
- Use when: Training fails with CUDA OOM errors

**training_health_monitor.py**
- Real-time training progress tracking
- Loss monitoring and health checks
- Automatically used during training

### Testing Scripts

**test_model.py**
- Interactive chat interface with conversation memory
- Commands: `help`, `examples`, `defaults`, `history`, `clear`, `context`
- Use for: Comprehensive model validation with multi-turn conversations

**quick_test.py**
- Batch testing with 11 predefined JVM questions
- Non-interactive validation
- Use for: Quick smoke testing after training

### Launcher Scripts

**run.sh** (Primary entry point)
- Cross-platform Python detection
- Virtual environment management
- Interactive configuration wizards
- Ollama auto-start (Linux/Mac)
- Flags: `--noclean` (skip venv cleanup), `--noinstall` (skip pip install)
- **Usage**: `./run.sh` or `./run.sh --noclean --noinstall`

**run.bat**
- Windows equivalent of run.sh
- Command Prompt compatible
- Same configuration flow

## Configuration System

### Environment Variables (.env)

```bash
# AI Provider Configuration
AI_PROVIDER=ollama              # ollama (local) or openai (cloud)
AI_MODEL=                       # Optional: cesarchamal/qa-expert, gpt-4o-mini

# Dataset Configuration
OVERWRITE_DATASET=false         # true = skip overwrite prompt
MAX_EXAMPLES=200               # Skip interactive dataset size selection
NUM_EPOCHS=8                   # Skip interactive epochs selection

# Model Training
TRAIN_MODEL=false              # true = auto-train after dataset creation
FINETUNE_METHOD=full           # full or lora (PEFT)
BASE_MODEL=microsoft/DialoGPT-medium  # Base model for fine-tuning

# API Keys
OPENAI_API_KEY=sk-xxx          # Required for AI_PROVIDER=openai
HUGGING_FACE_HUB_TOKEN=hf_xxx  # Required for uploads

# Ollama Configuration
OLLAMA_API_BASE_URL=http://localhost:11434/api
OLLAMA_HOST=http://localhost:11434
```

### Configuration Priority

1. **Interactive Prompts** (highest priority - during execution)
2. **Environment Variables** (pre-configured in .env)
3. **Command Line Flags** (`--noclean`, `--noinstall`)
4. **Defaults** (fallback values in code)

### Non-Interactive Mode

To skip all prompts, pre-configure in .env:
```bash
MAX_EXAMPLES=200
NUM_EPOCHS=8
BASE_MODEL=microsoft/DialoGPT-medium
OVERWRITE_DATASET=true
TRAIN_MODEL=true
```

## Development Workflows

### Quick Start Development Cycle

```bash
# First run (full setup)
./run.sh

# Subsequent iterations (fast)
./run.sh --noclean --noinstall

# Clean restart when needed
./run.sh
```

### Typical Development Tasks

**1. Modify Dataset Generation**
- Edit: main.py:generate_qa_pairs() function
- Test: `./run.sh --noclean --noinstall` with OVERWRITE_DATASET=true
- Location: main.py ~lines 400-700

**2. Adjust Training Parameters**
- Edit: main.py:train_model() function
- Configure: BASE_MODEL, NUM_EPOCHS in .env
- Location: main.py ~lines 1200-2000

**3. Add Model Recovery Strategy**
- Edit: model_utils.py:recover_model() function
- Add new recovery method after HF download
- Location: model_utils.py:487-571

**4. Customize Testing Questions**
- Edit: test_model.py or quick_test.py
- Modify: DEFAULT_TEST_QUESTIONS list
- Location: test_model.py ~lines 200-250

**5. Change Model Upload Process**
- Edit: upload_model.py:upload_model_to_hf()
- Location: upload_model.py:24-79

### Git Workflow Conventions

**Branches:**
- Feature branches: `claude/claude-md-{session-id}`
- Must push to branches starting with `claude/` and ending with session ID
- Example: `claude/claude-md-mhxvg58umgxqavjz-01JHLEgjxqyuKB11xSE7hao9`

**Commit Messages:**
- Clear, descriptive (1-2 sentences)
- Focus on "why" not just "what"
- Examples: "Update dataset quality validation to detect fake JVM tools"

**Push Requirements:**
- Always use: `git push -u origin <branch-name>`
- Retry on network errors: up to 4 times with exponential backoff (2s, 4s, 8s, 16s)

**Gitignored Items:**
- Large model files (*.safetensors, pytorch_model.bin)
- Virtual environments (.venv/)
- PDF files (*.pdf)
- Environment configs (.env)
- Dataset cache (dataset/)

## Key Design Patterns

### 1. Interactive Configuration with Fallbacks

```python
# Pattern: Try environment variable → Interactive prompt → Default
max_examples = os.getenv('MAX_EXAMPLES')
if not max_examples:
    try:
        choice = input("Select dataset size (1-6) [3]: ").strip() or '3'
        max_examples = PRESETS[choice]
    except (EOFError, KeyboardInterrupt):
        max_examples = 200  # Non-interactive fallback
```

### 2. Error Recovery with Unlimited Retries

```python
# Pattern: Detect error → Analyze hardware → Suggest strategies → Retry
while True:
    try:
        trainer.train()
        break  # Success
    except RuntimeError as e:
        if "out of memory" in str(e):
            # Show GPU analysis and recovery options
            result = handle_training_error_menu(...)
            if result == False:  # User chose to exit
                break
            # Otherwise, retry with new strategy
```

### 3. Model Recovery Chain

```python
# Pattern: Try local checkpoint → Try HF Hub → Fail gracefully
def recover_model():
    if copy_from_checkpoint():
        if test_model_loading():
            return True  # Success!

    if download_from_huggingface():
        if test_model_loading():
            return True  # Success!

    # Provide clear instructions for manual recovery
    return False
```

### 4. Quality Validation Loop

```python
# Pattern: Generate → Validate → Retry if poor quality
def generate_qa_with_quality():
    max_retries = 3
    for attempt in range(max_retries):
        qa = generate_qa_pair()
        if validate_quality(qa):  # Check format, length, technical accuracy
            return qa
    return None  # Skip poor quality examples
```

## Common Modification Patterns

### Adding a New AI Provider

1. Update `.env.example` with new provider config
2. Add provider detection in main.py:main() function
3. Implement generation function following Ollama/OpenAI pattern
4. Add validation in check_connection section
5. Update README.md with usage examples

### Adding a New Base Model

1. Test model compatibility: `python -c "from transformers import AutoModel; AutoModel.from_pretrained('model-name')"`
2. Add to BASE_MODEL_OPTIONS in main.py
3. Test memory requirements: Update recommendations
4. Document in README.md model comparison table

### Modifying Dataset Quality Checks

Location: main.py:validate_qa_quality() function

```python
def validate_qa_quality(qa_text):
    """Add new validation rules here"""
    # Existing: Format check, length check, technical terms

    # Add new check:
    if not contains_code_examples(qa_text):
        return False, "Missing code examples"

    return True, "OK"
```

### Adding New Testing Commands

Location: test_model.py:test_jvm_model() function

```python
# Add command in main loop
elif user_input == "benchmark":
    print("Running benchmark tests...")
    run_benchmark_suite()
    continue
```

## Troubleshooting Guide for AI Assistants

### Issue: Model Files Missing

**Symptoms**: "Model directory not found" error
**Cause**: Large model files are gitignored
**Solution**:
```bash
python model_utils.py recover  # Try checkpoint → HF Hub
# Or manually download from HF Hub
```

### Issue: CUDA Out of Memory

**Symptoms**: RuntimeError during training
**Solution**: System provides interactive recovery menu:
1. Smart memory optimization (for high-VRAM GPUs)
2. Extreme memory efficiency (ultra-conservative)
3. CPU training fallback
4. GPU cleanup utility
5. Change model/config
6. Skip to testing

**Manual intervention**:
```bash
python gpu_cleanup.py  # Clear GPU memory
# Then reduce batch size or use smaller model
```

### Issue: Ollama Not Responding

**Symptoms**: Connection refused to localhost:11434
**Solution**:
```bash
# Linux/Mac (auto-started by run.sh)
ollama serve &

# Windows
# Start Ollama Desktop application

# Verify
curl http://localhost:11434/api/tags
```

### Issue: HF Upload Fails

**Symptoms**: 401/403 errors or "Repository exists"
**Diagnosis**:
```bash
python check_hf.py  # Validate token and connection
```

**Solutions**:
- Token missing: Add HUGGING_FACE_HUB_TOKEN to .env
- Token invalid: Get new token from https://huggingface.co/settings/tokens
- Repository exists: Set OVERWRITE_DATASET=true or respond 'y' to prompt
- Network issues: Retry with exponential backoff

### Issue: Virtual Environment Corruption

**Symptoms**: Import errors, version conflicts
**Solution**:
```bash
./run.sh  # Will clean and recreate .venv
# Or manually:
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Issue: PDF Not Processing

**Symptoms**: "PDF not found" or extraction errors
**Diagnosis**:
- Check file exists: `ls -lh jvm_troubleshooting_guide.pdf`
- Verify PDF format: `file jvm_troubleshooting_guide.pdf`

**Solution**:
- Ensure PDF is in root directory
- PDF must be readable (not password-protected)
- Filename must match: jvm_troubleshooting_guide.pdf (or update main.py)

### Issue: Training Takes Too Long

**Symptoms**: Training exceeds expected time
**Solutions**:
1. Reduce dataset size: Set MAX_EXAMPLES=100 in .env
2. Reduce epochs: Set NUM_EPOCHS=3 in .env
3. Use smaller model: BASE_MODEL=microsoft/DialoGPT-small
4. Use LoRA: FINETUNE_METHOD=lora
5. Check GPU usage: `python check_gpu.py`

## Performance Optimization Tips

### For Fast Iteration

```bash
# Skip environment setup
./run.sh --noclean --noinstall

# Pre-configure to skip menus
echo "MAX_EXAMPLES=50" >> .env
echo "NUM_EPOCHS=3" >> .env
```

### For Quality Training

```bash
# Use larger dataset and more epochs
echo "MAX_EXAMPLES=500" >> .env
echo "NUM_EPOCHS=10" >> .env
echo "BASE_MODEL=microsoft/DialoGPT-large" >> .env
```

### For Memory-Constrained Systems

```bash
# Use LoRA instead of full fine-tuning
echo "FINETUNE_METHOD=lora" >> .env
echo "BASE_MODEL=microsoft/DialoGPT-small" >> .env

# Or force CPU training
# Edit main.py: use_cpu = True in TrainingArguments
```

## Testing Checklist

Before committing changes, verify:

- [ ] `python main.py` runs without errors (or `./run.sh`)
- [ ] `python check_hf.py` validates HF connection
- [ ] `python test_model.py` loads model and responds
- [ ] `python quick_test.py` passes batch tests
- [ ] All new code has docstrings
- [ ] No hardcoded API keys or tokens
- [ ] Large files not committed (check .gitignore)
- [ ] README.md updated if user-facing changes

## Security Considerations

### API Keys and Tokens

- **NEVER commit**: .env file with actual keys
- **Use**: .env.example with placeholder values
- **Store**: Sensitive values in environment variables only
- **Check**: `git status` before committing to ensure .env is ignored

### Model Security

- **Validate inputs**: Sanitize user prompts before sending to AI
- **Rate limiting**: Consider adding rate limits for API calls
- **Access control**: HF tokens should have minimal necessary permissions

### Code Injection Risks

- **PDF processing**: PyMuPDF handles untrusted PDFs safely
- **User inputs**: All interactive prompts use safe input() function
- **Shell commands**: run.sh uses proper quoting and error handling

## Code Style Conventions

### Python Style

- PEP 8 compliant (mostly)
- Docstrings: Google-style for functions/classes
- Type hints: Used in function signatures where clear
- Imports: Organized (stdlib → third-party → local)
- Comments: Section markers with `# =========` for major blocks

### Documentation Standards

- **Function docstrings**: Include purpose, args, returns, notes
- **File headers**: Purpose, features, usage, author, license
- **Inline comments**: Explain "why" not "what"
- **Section markers**: Delineate major code blocks

### Naming Conventions

- **Functions**: `snake_case` (e.g., `generate_qa_pairs`)
- **Classes**: `PascalCase` (e.g., `TrainingHealthMonitor`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `MAX_EXAMPLES`)
- **Private**: `_leading_underscore` for internal functions
- **Files**: `snake_case.py` (e.g., `model_utils.py`)

## Important Gotchas

### 1. main.py is Large (109KB)

- Cannot read entire file at once in some tools
- Use offset/limit parameters: `Read(file_path, offset=0, limit=500)`
- Or search for specific functions: `grep -n "def function_name" main.py`

### 2. Interactive Prompts

- Scripts may hang if stdin is not a TTY
- Always provide non-interactive fallbacks
- Use: `if sys.stdin.isatty()` checks
- Set env vars to skip prompts in CI/CD

### 3. GPU Memory Fragmentation

- Training may fail even with "enough" VRAM
- Run `python gpu_cleanup.py` before training
- Restart Python process to fully clear memory

### 4. Dataset Regeneration

- By default, prompts before overwriting
- Set OVERWRITE_DATASET=true to force overwrite
- Useful for development iterations

### 5. Model Files Not in Git

- Intentionally gitignored (too large)
- Automatically uploaded to HF Hub
- Use `python model_utils.py recover` to restore
- Don't commit large binary files

### 6. Cross-Platform Python

- `run.sh` detects `python` vs `python3` vs `py`
- Virtual env activation differs: `.venv/bin/activate` (Unix) vs `.venv/Scripts/activate` (Windows)
- Path separators handled by os.path.join()

## External Integrations

### Hugging Face Hub

- **Datasets**: `https://huggingface.co/datasets/CesarChaMal/jvm_troubleshooting_guide`
- **Models**: `https://huggingface.co/CesarChaMal/jvm_troubleshooting_model`
- **Requirements**: Account, token with write permissions
- **API**: Uses `huggingface_hub` Python library

### Ollama (Local AI)

- **Port**: 11434
- **API**: `http://localhost:11434/api`
- **Auto-start**: run.sh starts Ollama on Linux/Mac
- **Models**: Auto-downloads on first use (e.g., llama3.2)

### OpenAI (Cloud AI)

- **API Key**: Required in .env as OPENAI_API_KEY
- **Models**: gpt-4o-mini (recommended), gpt-4, gpt-3.5-turbo
- **Costs**: Charged per token (check OpenAI pricing)

## Resources and References

### Documentation

- **README.md**: Comprehensive user guide
- **ML_CONCEPTS.md**: Machine learning concepts for beginners
- **PYTHON_CONCEPTS_EXPLAINED.md**: Python programming concepts
- **CLAUDE.md**: This file (AI assistant guide)

### Video Tutorials

1. [Part 1: Process PDF into LLM Format](https://www.youtube.com/watch?v=hr2kSC1evQM)
2. [Part 2: Fine-tune Llama2-7b LLM](https://www.youtube.com/watch?v=tDkY2gpvylE)
3. [Part 3: Deploy Inference Endpoint](https://www.youtube.com/watch?v=382yy-mCeCA)

### Source Repository

- **Original**: [WYNAssociates GitHub](https://github.com/CesarChaMal/WYNAssociates/tree/main)

### Dependencies

- **PyMuPDF**: PDF processing
- **Transformers**: Model loading and training
- **Datasets**: HuggingFace dataset management
- **PyTorch**: Deep learning framework
- **PEFT**: Parameter-efficient fine-tuning (LoRA)

## Quick Command Reference

### Essential Commands

```bash
# Setup and run pipeline
./run.sh

# Fast iteration (skip setup)
./run.sh --noclean --noinstall

# Test HF connection
python check_hf.py

# Check GPU info
python check_gpu.py

# Recover missing model
python model_utils.py recover

# Interactive model testing
python test_model.py

# Quick batch testing
python quick_test.py

# Upload dataset
python upload_dataset.py -d ./dataset/name -n dataset_name

# Upload model
python upload_model.py --model-id user/model

# Clean GPU memory
python gpu_cleanup.py

# Inspect dataset
python inspect_dataset.py ./dataset/jvm_troubleshooting_guide
```

### Git Commands

```bash
# Check status
git status

# Create feature branch
git checkout -b claude/feature-name-session-id

# Commit changes
git add .
git commit -m "Clear description of changes and why"

# Push to remote (with retries on network failure)
git push -u origin branch-name

# View recent commits
git log --oneline --max-count=10
```

### Python Virtual Environment

```bash
# Create venv
python3 -m venv .venv

# Activate (Linux/Mac)
source .venv/bin/activate

# Activate (Windows Git Bash)
source .venv/Scripts/activate

# Activate (Windows CMD)
.venv\Scripts\activate.bat

# Install dependencies
pip install -r requirements.txt

# Deactivate
deactivate
```

---

## For AI Assistants: Best Practices

### When Analyzing This Codebase

1. **Start with README.md** for user-facing overview
2. **Read this CLAUDE.md** for development context
3. **Check .env.example** for configuration options
4. **Examine main.py structure** (but read in chunks due to size)
5. **Review utility files** for reusable patterns

### When Making Changes

1. **Test locally first** with `./run.sh --noclean --noinstall`
2. **Update documentation** (README.md for users, CLAUDE.md for developers)
3. **Follow existing patterns** (error handling, interactive prompts, etc.)
4. **Validate before committing** (run testing checklist)
5. **Write clear commit messages** explaining the "why"

### When Troubleshooting

1. **Check recent git commits** for context: `git log --oneline`
2. **Review error messages** carefully (system provides detailed guidance)
3. **Use utility scripts** for diagnosis (check_hf.py, check_gpu.py, etc.)
4. **Follow interactive menus** when they appear (they're designed to help)
5. **Read docstrings** in relevant files for function-level details

### When Answering Questions

1. **Verify current state** before making assumptions
2. **Provide complete commands** (not just fragments)
3. **Explain the "why"** behind recommendations
4. **Reference file:line** numbers when pointing to code
5. **Consider cross-platform** implications (Windows/Linux/Mac)

---

**Last Updated**: 2025-11-13
**Repository**: python_process_custom_data_from_pdf
**Branch**: claude/claude-md-mhxvg58umgxqavjz-01JHLEgjxqyuKB11xSE7hao9
**Author**: CesarChaMal (with Claude AI assistance)
