# Fully synthetic demonstration data

`synthetic_customers.csv` contains 600 fictional records, generated with seed 42 by `scripts/make_demo_data.py`. The generator does not read or fit any private dataset. IDs start with `SYN`; carrier names are invented; monetary values have arbitrary demonstration units.

The columns follow the modeling interface, but their generated distributions and relationships do not reproduce the research population. The target is sampled from a synthetic probability function. Performance on these records is a software demonstration, not a research or deployment estimate.

Regenerate from the repository root:

```bash
python scripts/make_demo_data.py --rows 600 --seed 42
```

The historical spelling `Subscription_Lenght` is retained for compatibility. See `docs/data_schema.md` for the 17 predictor columns and target rules.
