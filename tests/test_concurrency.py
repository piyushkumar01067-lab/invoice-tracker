"""A slow model (Ollama) lets a second submission start before the first is saved: ids must not collide."""
from core import llm, pipeline, samples


def test_second_submission_during_a_slow_extraction_does_not_collide(conn, truth, risk_model):
    results = []

    class SlowModel(llm.FakeLLM):
        def complete(self, system, user, max_tokens):
            if "<invoice_text>" in user and not results:  # while we are "thinking", another click arrives
                results.append(None)
                other = llm.LLMService(conn, llm.FakeLLM(truth))
                results[0] = pipeline.process_text(conn, other, samples.sample_text("DEMO-02"), risk_model)
            return super().complete(system, user, max_tokens)

    first = pipeline.process_text(conn, llm.LLMService(conn, SlowModel(truth)), samples.sample_text("DEMO-01"), risk_model)
    assert first.status == "decided" and results[0].status == "decided"
    assert first.invoice_id != results[0].invoice_id
