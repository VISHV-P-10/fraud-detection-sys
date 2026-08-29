"""Data generation and loading module for CreditGuard."""

def get_data_generator():
    from src.data.generate_data import generate_synthetic_transactions
    return generate_synthetic_transactions

