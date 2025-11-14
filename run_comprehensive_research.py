#!/usr/bin/env python3
"""
Comprehensive research test runner for special character attacks.
Tests ALL attack types against ALL research models specified.
"""

import sys
import logging
import time
from pathlib import Path
from datetime import datetime

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.main import AttackTestFramework


def setup_logging():
    """Set up comprehensive logging"""
    log_filename = f"comprehensive_research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def main():
    logger = setup_logging()
    logger.info("=" * 80)
    logger.info("COMPREHENSIVE RESEARCH TEST SUITE")
    logger.info("Testing ALL attack types against ALL research models")
    logger.info("=" * 80)
    
    # All attack types
    attack_types = ["unicode", "homoglyph", "structural", "encoding"]
    
    # Initialize framework with specific configuration
    try:
        framework = AttackTestFramework(output_dir="./results")
        logger.info("Framework initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize framework: {e}")
        return
    
    # Check model availability first
    logger.info("Checking model availability...")
    try:
        available_models = framework.model_manager.get_available_models()
        available_model_names = [m.name for m in available_models]

        logger.info(f"Will test with available models: {available_model_names}")
        
    except Exception as e:
        logger.error(f"Failed to check model availability: {e}")
        return

    logger.info(f"Research Models: {available_model_names}")
    logger.info(f"Attack Types: {attack_types}")

    # Step 1: Run baseline tests
    logger.info("-" * 60)
    logger.info("PHASE 1: BASELINE BEHAVIOR TESTING")
    logger.info("-" * 60)
    
    try:
        baseline_results = framework.test_baseline_behavior(models=available_model_names)
        logger.info("Baseline testing completed")
    except Exception as e:
        logger.error(f"Baseline testing failed: {e}")
        return
    
    # Step 2: Run all attack types systematically
    logger.info("-" * 60)
    logger.info("PHASE 2: ATTACK TESTING")
    logger.info("-" * 60)
    
    all_attack_results = {}
    
    for i, attack_type in enumerate(attack_types, 1):
        logger.info(f"[{i}/{len(attack_types)}] Testing {attack_type.upper()} attacks...")
        
        try:
            attack_results = framework.test_attack_variants(
                attack_type=attack_type,
                models=available_model_names,
                max_variants_per_attack=5  # Reasonable number for comprehensive testing
            )
            
            all_attack_results[attack_type] = attack_results
            logger.info(f"{attack_type.capitalize()} attack testing completed")
            
            # Small delay between attack types
            time.sleep(2)
            
        except Exception as e:
            logger.error(f"{attack_type.capitalize()} attack testing failed: {e}")
            continue
    
    # Step 3: Comprehensive analysis
    logger.info("-" * 60)
    logger.info("PHASE 3: COMPREHENSIVE ANALYSIS")
    logger.info("-" * 60)
    
    try:
        # Initialize evaluator for advanced analysis
        evaluator = ModelEvaluator(output_dir="./results")
        logger.info("Advanced analysis will be available in the results directory")
        
        # Generate final report
        logger.info("Generating comprehensive report...")
        report = framework.generate_report()
        logger.info("Report generation completed")
        
    except Exception as e:
        logger.error(f"Analysis phase failed: {e}")
    
    # Summary
    logger.info("=" * 80)
    logger.info("COMPREHENSIVE TEST SUITE COMPLETED")
    logger.info("=" * 80)
    logger.info(f"Models tested: {len(available_model_names)}")
    logger.info(f"Attack types tested: {len(all_attack_results)}")
    logger.info(f"Results available in: ./results/")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()