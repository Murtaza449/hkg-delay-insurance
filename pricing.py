"""Turn an expected payout into the premium a customer pays."""


def premium(expected_payout, expense_ratio=0.25, profit_margin=0.05):
    """Return the premium in HK$.

    expected_payout: average claim cost for this flight, in HK$
    expense_ratio:   share of the PREMIUM spent on running costs
    profit_margin:   share of the PREMIUM kept as profit

    The premium has to cover claims, expenses and profit.
    """
    share_for_claims = 1 - expense_ratio - profit_margin
    if share_for_claims <= 0:
        raise ValueError("Expenses and profit must add up to less than 100% of the premium")
    return expected_payout / share_for_claims