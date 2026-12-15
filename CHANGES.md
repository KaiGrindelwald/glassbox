# Polish pass (Dec 2026)

Verified here: frontend `npm run build` clean; backend 9/9 offline tests pass (2 new). The 7 `test_analysis.py`
tests need GPT-2 weights from Hugging Face, which my sandbox can't reach; they run in your CI.

## Fixed
- **Wrong results under concurrent requests.** Hooks are registered on the single shared model, and FastAPI runs
  sync endpoints in a thread pool. A logit-lens request that overlapped a patching request ran with the patch hooks
  live and returned patched numbers. `main._run` now holds a lock around model work (CPU-bound on one model, so no
  throughput is lost). New test hammers lens + patch from 3 threads: it failed 3/3 runs on the old code, passes now.
- **Unbounded input.** Text is tokenized before the 64-token cap applies, so a multi-MB body cost real CPU.
  Request fields are capped at 2,000 characters (422 above that).

## Know this before an interview
- `kl_patched_vs_clean` is KL(patched ‖ clean): `F.kl_div(input=clean_lp, target=patched_lp, log_target=True)`.
  Be ready to say which direction and why it's asymmetric.
- Patching overwrites the residual stream *after* blocks [layer_start, layer_end] at token positions
  [pos_start, pos_end); source and target must tokenize to the same length so positions align.
- The logit lens applies the final LayerNorm to intermediate residuals; it's a known approximation (the tuned
  lens fixes the basis mismatch in early layers). The test checks the last layer equals the real model output.
- Eager attention is forced (`attn_implementation="eager"`) because SDPA doesn't materialise attention weights.

## Likely interview questions
1. Activation patching vs attribution (gradients): what can each tell you causally?
2. Why patch the residual stream rather than attention or MLP outputs? What would you add next? (path patching)
3. What does the IOI default prompt show, and which heads would you look for? (name movers, S-inhibition)
4. How would you scale this beyond GPT-2 small on CPU? (cache activations, smaller payloads, GPU Space)

## To do (needs your accounts)
- Deploy to a Hugging Face Space (Docker SDK; instructions in the README) and put the URL in the portfolio.
