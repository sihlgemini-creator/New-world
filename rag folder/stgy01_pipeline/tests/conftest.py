import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows console is cp1252
sys.stderr.reconfigure(encoding="utf-8")

import pytest

from stgy01 import runtime
from stgy01.config import Settings
from stgy01.llm import DeterministicRationale
from stgy01.rag.sections import CURATED_SECTIONS

sys.path.insert(0, str(__file__).rsplit("/", 2)[0])


class FakeRetriever:
    """Offline stand-in for the Chroma retriever backed by curated sections."""

    def retrieve_rules(self, query, k=3):
        return [s["text"] for s in CURATED_SECTIONS.values()][:k]

    def get_section(self, section_id):
        sec = CURATED_SECTIONS.get(section_id)
        return [sec["text"]] if sec else []


@pytest.fixture(autouse=True)
def runtime_env(tmp_path):
    settings = Settings(chroma_dir=str(tmp_path / "chroma"))
    runtime.configure(
        settings=settings,
        retriever=FakeRetriever(),
        rationale_fn=DeterministicRationale().invoke,
        ignore_market_hours=True,
    )
    yield
    runtime.reset_runtime()
