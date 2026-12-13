from core import pipeline, samples


def submit(conn, svc, demo_ids, name, model=None):
    """Run a demo sample through the text pipeline."""
    iid = demo_ids[name]
    return pipeline.process_text(conn, svc, samples.sample_text(iid), model)


def payments(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM payments")]


def codes(res):
    return [r.code for r in res.decision.reasons]
