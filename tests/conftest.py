"""
Pytest configuration for bcg-supply-chain-optimizer tests.
Sets up sys.path so src imports work without installation.
"""
import sys
from pathlib import Path

# Ensure project root is on the path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
