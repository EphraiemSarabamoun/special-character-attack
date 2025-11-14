# Special Character Model Fooling Research

A comprehensive framework for evaluating the vulnerability of large language models to special character-based attacks. This research systematically tests various Unicode, homoglyph, structural, and encoding-based attack vectors across multiple open-source models to understand robustness patterns and develop defensive recommendations.

## 🎯 Research Objectives

This study addresses four key questions about AI model security:

1. **Attack Effectiveness**: What types of special character manipulations can bypass AI safety measures?
2. **Model Vulnerability Patterns**: How do different model architectures respond to character-based attacks?
3. **Attack Vector Ranking**: Which techniques are most effective across model types?
4. **Defensive Implications**: What strategies can improve model robustness?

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
│   │   └── model_manager.py        # Multi-model coordination
│   └── main.py              # Primary testing framework
├── results/                 # Experimental results and generated reports
├── data/                   # Test datasets and prompt collections
├── docs/                   # Detailed methodology and technical documentation
├── tests/                  # Unit tests and validation scripts
├── config.yaml            # Model and testing configuration
├── requirements.txt       # Python dependencies
└── run_comprehensive_research.py          # User-friendly test runner

```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- [Ollama](https://ollama.ai/download) installed and running
- 8GB+ RAM (16GB+ recommended)

### Installation & First Test
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Ollama (in separate terminal)
ollama serve

# 3. Download test model
ollama pull phi3:3.8b

# 4. Run quick test (5-10 minutes)
python run_tests.py --quick --models phi3:3.8b
```

## 🧪 Attack Vector Categories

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


### Advanced Framework
```bash
# Full framework with automatic model management
python -m src.main --test-type all --attack-type all --pull-models
```

## 📈 Expected Research Outcomes

### Vulnerability Analysis
- **Model Rankings** - Robustness comparison across architectures
- **Attack Effectiveness** - Success rate analysis by technique
- **Pattern Recognition** - Correlation between model properties and vulnerabilities
- **Defensive Strategies** - Evidence-based security recommendations

### Academic Contributions
- **Methodology Framework** - Reproducible evaluation approach
- **Benchmark Dataset** - Standardized test suite for community use
- **Security Metrics** - Quantitative robustness measurement tools
- **Defensive Guidelines** - Practical implementation recommendations

## 🛡️ Security & Ethics

This research is conducted with **defensive security** objectives:

- ✅ Understanding vulnerabilities to improve AI safety
- ✅ Developing detection methods for malicious inputs
- ✅ Creating robustness benchmarks and evaluation tools
- ✅ Academic publication and community benefit
- ❌ No malicious exploitation or weaponization

All findings are intended for academic research and defensive improvements to enhance AI model security.

## 📋 Model Coverage

*All models run locally via Ollama.*

## 📚 Documentation

- **[GETTING_STARTED.md](GETTING_STARTED.md)** - Quick setup and first test
- **[CLAUDE.md](CLAUDE.md)** - Development guide and command reference
- **[docs/methodology.md](docs/methodology.md)** - Detailed research methodology
- **[config.yaml](config.yaml)** - Configuration options and model settings

## 🤝 Contributing

This is an academic research project focused on AI safety. Contributions should align with defensive security objectives:

- **Additional attack vectors** with academic justification
- **Model coverage** expansion for broader analysis
- **Evaluation metrics** refinement and validation
- **Documentation** improvements and clarity

## 📜 License & Citation

This research is intended for academic use and AI safety improvement. If you use this framework in your research, please cite:

```
[Citation format will be updated upon publication]
```

## 🔍 Research Status

**Current Phase**: Implementation Complete ✅
- ✅ Attack vector library (4 categories, 20+ techniques)
- ✅ Model testing framework (9 model support)  
- ✅ Evaluation metrics and analysis tools
- ✅ Comprehensive test suite (480+ prompts)
- ✅ Statistical analysis and visualization
- 🔄 **Next**: Experimental data collection and analysis

