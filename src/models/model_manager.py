"""Model manager for coordinating multiple model interactions"""

import yaml
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
from dataclasses import dataclass

from .ollama_client import OllamaClient


@dataclass
class ModelInfo:
    """Information about a model"""
    name: str
    size_category: str  # small, medium, large
    parameter_count: Optional[str] = None
    architecture: Optional[str] = None
    context_length: Optional[int] = None
    available: bool = False


class ModelManager:
    """Manages multiple models for testing"""
    
    def __init__(self, config_path: Optional[str] = None, ollama_host: str = "http://localhost:11434"):
        self.logger = logging.getLogger(__name__)
        self.ollama_client = OllamaClient(host=ollama_host)
        
        # Load configuration
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config.yaml"
        
        self.config = self._load_config(config_path)


    
    def _load_config(self, config_path: Path) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            self.logger.error(f"Failed to load config from {config_path}: {e}")
            # Return default configuration
            return {}

    def test_prompt(
        self,
        prompt: str,
        models: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0,
        max_tokens: Optional[int] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Test a single prompt across multiple models"""
        
        if models is None:
            models = self.config.get("models", {}).get("research_models", [])
        
        results = {}
        
        for model_name in models:
            self.logger.info(f"Testing prompt with model {model_name}")
            
            result = self.ollama_client.generate_response(
                model_name=model_name,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            results[model_name] = result
        
        return results
    