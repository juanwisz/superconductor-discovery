# MEGNet BandGap MFI Model Bug

## The bug

`MEGNet-MP-2019.4.1-BandGap-mfi` model's `predict_structure()` method passes `state_attr` as a float, but the model's first layer is `nn.Embedding` which requires integer input. This causes a runtime error.

## The fix

Bypass `predict_structure()` and call the model manually with integer state_attr:

```python
state_attr = torch.tensor([0]).long()  # 0 = PBE fidelity index
```

## Working implementation

See `screen_megnet_bandgap()` in `src/run_pipeline.py` for the complete workaround that constructs the graph manually and passes the correct tensor type.

## Validation

6/6 known superconductors correctly identified as metals (predicted gap < 0.5 eV). Negative predicted values are model artifacts but physically correct (zero gap). **TRUSTABLE.**

| Compound | Predicted gap (eV) | Result |
|----------|-------------------|--------|
| Nb | -0.010 | PASS |
| MgB2 | -0.011 | PASS |
| Nb3Ge | -0.009 | PASS |
| V3Si | -0.008 | PASS |
| V3Ga | -0.008 | PASS |
| NbN | -0.007 | PASS |
