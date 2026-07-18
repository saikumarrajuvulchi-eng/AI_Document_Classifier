from typing import Dict, Any
from pathlib import Path
import yaml

def load_config(config_path: Path) -> Dict[str, Any]:
    """
    Loads application configuration parameters from a YAML file.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f) or {}
