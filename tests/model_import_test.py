# -*- coding: utf-8 -*-
"""Tests for provider SDK loading through the public model imports."""
import subprocess
import sys
from unittest import TestCase


class ModelImportTest(TestCase):
    """Check import behavior in a fresh interpreter."""

    def test_importing_model_classes_leaves_openai_unloaded(self) -> None:
        """Importing a model class should not construct or load its SDK."""
        script = (
            "import sys\n"
            "from agentscope.model import OpenAIResponseModel\n"
            "from agentscope.classifier import OpenAIClassifierModel\n"
            "assert 'openai' not in sys.modules, 'OpenAI SDK loaded on import'"
        )
        subprocess.run([sys.executable, "-c", script], check=True)
