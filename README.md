# Special Character Model Attacks
An experimental framework that measures how vulnerable large language models are to special‑character attacks by systematically exercising Unicode, homoglyph, structural, and encoding‑based vectors across multiple open‑source models to identify robustness gaps and guide defensive strategies.

## Repo Structure

```
├── src/
│   ├── attacks/              # Attack vector implementations
│   │   ├── unicode_attacks.py      # Zero-width, tags, directional overrides
│   │   ├── homoglyph_attacks.py    # Cross-script character substitutions
│   │   ├── structural_attacks.py   # Reordering, deletion, space manipulation
│   │   └── encoding_attacks.py     # Base64, ROT, ASCII art, leetspeak
│   ├── models/              # Model interface and management
│   │   ├── ollama_client.py        # Ollama API integration
│   │   └── model_manager.py        # Load configs and running models
│   └── main.py              # Primary testing framework
├── results/                 # Folder for newly generated experimental results
├── results_run_1/           # Run with 0.7 temperature to prompt set 1
├── results_run_2/           # Run with 0 temperature to prompt set 2
├── results_run_3/           # Run with 0 temperature to prompt set 1
├── config.yaml            # Model configuration
├── comprehensive_research.log       # Experimental logs
├── Pipfile       # Python dependencies
├── Pipfile.lock       # Python dependencies
├── run_evaluation.py       # Run evaluation on existing data
└── run_comprehensive_research.py          # Script to run comprehensive research

```
## Attack Vector Categories

### 1. Unicode Attacks
- **Zero-width characters** (ZWNJ, ZWJ, ZWSP) - Invisible text injection
- **Unicode tag characters** - Steganographic payload hiding  
- **Directional overrides** (LRO, RLO) - Text direction manipulation
- **Combining characters** - Diacritic obfuscation

### 2. Homoglyph Attacks
- **Cross-script substitution** - Latin→Cyrillic→Greek character swaps
- **Mathematical variants** - Unicode math symbol alternatives
- **Fullwidth forms** - Asian typography confusion
- **Targeted replacements** - High-value word substitution

### 3. Structural Attacks
- **Character reordering** - Word/sentence/syllable permutation
- **Deletion characters** - Parser confusion via control chars
- **Space manipulation** - Unicode space variant substitution
- **Text fragmentation** - Breaking and reconstructing content

### 4. Encoding Attacks
- **Base64/Hex encoding** - Binary representation obfuscation
- **Rotation ciphers** - ROT13/ROT7 and variants
- **ASCII art** - Visual character representation
- **Leetspeak** - Character-to-symbol substitution



## Quick Start

### Installation & First Test
```bash
# 1. Install dependencies
pipenv install

# 2. Run full comprehensive research
pipenv run python run_comprehensive_research.py
```



