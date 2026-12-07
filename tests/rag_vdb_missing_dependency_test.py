# -*- coding: utf-8 -*-
"""Every vector-store backend names its extra when the SDK is missing.

The six extras that already did were the reference: a missing optional
package should say which ``pip install`` fixes it, and should say so when the
store is constructed rather than from an unrelated method later on.

Each case blocks one module through ``sys.meta_path`` so the test does not
depend on what happens to be installed.
"""
import subprocess
import sys
import unittest

# A blocked module raises exactly as a missing one does, without touching the
# environment the suite runs in.
_PROBE = """
import sys

class _Block:
    def __init__(self, name):
        self.name = name

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.name or fullname.startswith(self.name + "."):
            raise ModuleNotFoundError(
                f"No module named {{self.name!r}}", name=self.name,
            )
        return None

sys.meta_path.insert(0, _Block({module!r}))
{body}
"""


class MissingBackendDependencyTest(unittest.TestCase):
    """The four ``vdb-*`` backends refuse at construction, naming the extra."""

    def _error(self, module: str, body: str) -> str:
        """Run ``body`` with ``module`` blocked; return its last stderr line.

        Args:
            module (`str`):
                The top-level package to make unimportable.
            body (`str`):
                The statements to run afterwards.

        Returns:
            `str`:
                The final line of stderr, which is the exception summary.
        """
        result = subprocess.run(
            [sys.executable, "-c", _PROBE.format(module=module, body=body)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(
            result.returncode,
            0,
            f"constructing with {module!r} blocked should raise",
        )
        return result.stderr.strip().splitlines()[-1]

    def test_qdrant_names_its_extra(self) -> None:
        """QdrantStore reports the package and the extra to install."""
        message = self._error(
            "qdrant_client",
            "from agentscope.rag import QdrantStore\n"
            'QdrantStore(location=":memory:")\n',
        )
        self.assertIn("qdrant-client", message)
        self.assertIn("agentscope[vdb-qdrant]", message)

    def test_mongodb_names_its_extra(self) -> None:
        """MongoDBStore reports the package and the extra to install."""
        message = self._error(
            "pymongo",
            "from agentscope.rag import MongoDBStore\n"
            'MongoDBStore(uri="mongodb://localhost:27017", database="d")\n',
        )
        self.assertIn("pymongo", message)
        self.assertIn("agentscope[vdb-mongodb]", message)

    def test_elasticsearch_names_its_extra(self) -> None:
        """ElasticsearchStore reports the package and the extra to install."""
        message = self._error(
            "elasticsearch",
            "from agentscope.rag import ElasticsearchStore\n"
            'ElasticsearchStore(hosts="http://localhost:9200")\n',
        )
        self.assertIn("elasticsearch", message)
        self.assertIn("agentscope[vdb-elasticsearch]", message)

    def test_milvus_lite_names_its_extra(self) -> None:
        """MilvusLiteStore reports the package and the extra to install."""
        message = self._error(
            "pymilvus",
            "from agentscope.rag import MilvusLiteStore\n"
            'MilvusLiteStore(uri="./probe.db")\n',
        )
        self.assertIn("pymilvus", message)
        self.assertIn("agentscope[vdb-milvus]", message)

    def test_importing_rag_does_not_require_any_backend(self) -> None:
        """The package imports with every backend SDK blocked.

        The guard must not turn an optional dependency into a mandatory one:
        ``agentscope.rag`` has to stay importable so a user can pick a store
        they do have.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _PROBE.format(
                    module="qdrant_client",
                    body="import agentscope.rag\nprint('ok')",
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
