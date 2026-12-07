from src.api_onion.infrastructure.ai.bert_adapter import BertModelAdapter


def test_aggregate_shap_joins_subword_pieces_into_words():
    # Token shape produced by shap.maskers.Text for mBERT: a word ends where a piece ends in whitespace.
    tokens = ["", "Mer", "hab", "a", ", ", "fat", "ura ", "ücret ", "bir "]
    values = [0.0, 0.1, 0.1, 0.1, 0.0, 0.2, -0.3, 0.4, 0.005]

    scores = BertModelAdapter._aggregate_shap(tokens, values)

    assert scores == {"Merhaba": 0.30000000000000004, "fatura": 0.5, "ücret": 0.4}
