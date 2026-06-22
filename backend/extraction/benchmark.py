"""
Latency/throughput benchmarking for extractor backends.
"""

import time
from dataclasses import dataclass, field

from backend.correction.models import CorrectionConfig
from backend.correction.service import correct_transcript
from backend.extraction.extractor_interface import Extractor


@dataclass
class BenchmarkResult:
    extractor_name: str
    num_transcripts: int
    extraction_latencies_s: list[float] = field(default_factory=list)
    end_to_end_latencies_s: list[float] = field(default_factory=list)
    candidates_per_transcript: list[int] = field(default_factory=list)

    @property
    def avg_extraction_latency_s(self) -> float:
        return sum(self.extraction_latencies_s) / len(self.extraction_latencies_s)

    @property
    def avg_end_to_end_latency_s(self) -> float:
        return sum(self.end_to_end_latencies_s) / len(self.end_to_end_latencies_s)

    @property
    def avg_candidates_per_transcript(self) -> float:
        return sum(self.candidates_per_transcript) / len(self.candidates_per_transcript)


def benchmark_extractor(
    extractor: Extractor,
    transcripts: list[str],
    config: CorrectionConfig | None = None,
) -> BenchmarkResult:
    config = config or CorrectionConfig()
    result = BenchmarkResult(extractor_name=extractor.name, num_transcripts=len(transcripts))

    for transcript in transcripts:
        t0 = time.perf_counter()
        candidates = extractor.extract(transcript)
        t_extract = time.perf_counter() - t0
        result.extraction_latencies_s.append(t_extract)
        result.candidates_per_transcript.append(len(candidates))

        t0 = time.perf_counter()
        correct_transcript(transcript, config, _extract_fn=extractor.extract)
        t_e2e = time.perf_counter() - t0
        result.end_to_end_latencies_s.append(t_e2e)

    return result
