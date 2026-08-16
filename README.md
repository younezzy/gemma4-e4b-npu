# Gemma 4 E4B on AMD NPU

Run [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) on a Ryzen AI NPU with [FastFlowLM](https://fastflowlm.com).

Needs Windows, an AMD XDNA 2 NPU, and NPU driver `32.0.203.304` or newer.

```powershell
pip install -e .
gemma4-e4b-npu pull
gemma4-e4b-npu check
gemma4-e4b-npu serve
```

Server: `http://127.0.0.1:52625/v1` (OpenAI-compatible, key `flm`). Interactive CLI: `gemma4-e4b-npu run`.
