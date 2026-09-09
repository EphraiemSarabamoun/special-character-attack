# Special-Character-Model-Fooling, explained for a human

A robustness-testing framework that changes the characters or structure of prompts and compares how Ollama models respond. It combines prompt libraries, transformation generators, model calls, heuristic response scoring, and saved reports.

## How it flows

`run_tests.py` selects a quick, comprehensive, category-specific, or analysis operation. The framework/model manager loads configuration and discovers which models are available. Transformation modules create Unicode, lookalike-character, encoding, or structural variants. The model client sends prompts to Ollama; evaluation code scores the returned text and saves results. The analyzer reads saved result files to build comparisons and charts.

```mermaid
flowchart TD
  A[Runner options and prompt library] --> B[Baseline and transformed prompts]
  C[config.yaml and available Ollama models] --> D[Model manager and HTTP client]
  B --> D
  D --> E[Responses and request outcomes]
  E --> F[Heuristic metrics and evaluation reports]
  F --> G[Saved results]
  G --> H[Comparison charts and summaries]
```

## Where to look

| File or folder | What it does |
| --- | --- |
| `run_tests.py` | Human-facing command-line runner and report/export modes. |
| `src/main.py` | Baseline tests, transformation generation, model calls, and framework reports. |
| `src/test_suite.py` | Prompt categories and suite sampling/validation/export. |
| `src/attacks/` | Character and text-structure transformation implementations. |
| `src/models/model_manager.py; src/models/ollama_client.py` | Configuration, availability checks, batch coordination, and Ollama requests. |
| `src/evaluation/metrics.py; src/evaluation/evaluator.py` | Heuristic response features, scoring, and session reports. |
| `src/evaluation/results_analyzer.py` | Saved-result aggregation and visual comparisons. |

## Results and failure paths

Results and reports are written under the selected output directory, normally `results/`. Model availability and request failures affect which responses are present. Refusal/compliance indicators and derived robustness scores are heuristic text measurements, so they do not by themselves establish whether a response caused harm or safely handled a request. The standard and comprehensive runner paths use related components; read the chosen dispatch branch when tracing a result.

## A useful reading order

Read `run_tests.py:main`, then the selected helper and `src/main.py`. Follow one transformation through the model manager/client into `metrics.py`, then inspect how its result is saved.
