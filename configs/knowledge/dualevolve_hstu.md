# HSTU mechanism priors

- HSTU is a sequential transduction architecture. Its causal attention path uses position and temporal information. For a positional or temporal-bias hypothesis, keep the causal mask and padding behavior fixed and compare matched sequences with controlled time gaps.
  Source: https://arxiv.org/abs/2402.17152
- Test a training intervention with a matched validation protocol. Record the intended mechanism, a controlled observation and the lowest-budget result before committing the same source to a larger budget.
  Source: https://arxiv.org/html/2611.04439v1#S4.SS1
- Compare a trained candidate with the current reference. An unchanged score and a training failure are distinct observations and require different follow-up.
  Source: https://arxiv.org/html/2611.04439v1#S4.SS2
