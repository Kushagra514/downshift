# Static demo on Cloudflare Pages

- The served student (`artifacts/cascade.json`) exported to ONNX and quantised to int8, run in the browser with
  transformers.js. The FP32 export matches the saved test probabilities to within 3e-4; the int8 model agrees
  with them on 98.6% of answers and 97.5% of escalation decisions.
- The 3,080 Banking77 test queries with the saved student and teacher predictions and the served threshold.

```bash
uv run --with onnx --with onnxruntime --with onnxscript python deploy/cloudflare/export_demo.py
npx wrangler pages deploy deploy/cloudflare/public --project-name downshift-demo --branch main
```
