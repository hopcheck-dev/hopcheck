def system(question: str) -> dict:
    """DEMO: replace with your GraphRAG adapter (see README)."""
    return {"answer": "The central finance team.",
            "cited_triples": [("acme_holdings", "owns", "acme_services"),
                              ("acme_services", "contracted_by", "dept_x"),
                              ("dept_x", "approvals_by", "finance_team")],
            "retrieved_triples": [("acme_holdings", "owns", "acme_services"),
                                  ("acme_services", "contracted_by", "dept_x"),
                                  ("dept_x", "approvals_by", "finance_team")],
            "resolved_entities": {"Acme Holdings": "acme_holdings",
                                  "finance team": "finance_team"}}