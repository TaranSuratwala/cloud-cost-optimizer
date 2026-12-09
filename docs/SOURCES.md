# Sources and API Verification

All third-party APIs and package versions used in this project were verified against official documentation and PyPI metadata (via `pip index versions` and direct inspection of installed packages in Python 3.13).

## Verified Packages and Versions

| Package | Verified PyPI Latest | Requires-Python | Source |
|---|---|---|---|
| `huggingface-hub` | `2.6.0` | `>=3.10.0` | https://pypi.org/project/huggingface-hub/ |
| `python-dotenv` | `1.2.4` | `>=3.10` | https://pypi.org/project/python-dotenv/ |
| `jsonschema` | `4.26.0` | `>=3.10` | https://pypi.org/project/jsonschema/ |
| `pytest` | `9.2.0` | `>=3.10` | https://pypi.org/project/pytest/ |
| `pytest-cov` | `7.1.0` | `>=3.9` | https://pypi.org/project/pytest-cov/ |
| `ruff` | `0.17.6` | `>=3.7` | https://pypi.org/project/ruff/ |

## Official Documentation References

1. **Hugging Face Hub — `InferenceClient` & `chat_completion`**
   - Official docs: https://huggingface.co/docs/huggingface_hub/package_reference/inference_client
   - Inference guide (providers & OpenAI-compatible router): https://huggingface.co/docs/huggingface_hub/guides/inference
   - Verified in installed `huggingface_hub==2.6.0`:
     - `InferenceClient(model=..., provider=..., token=..., timeout=...)`
     - `client.chat_completion(messages=..., model=..., max_tokens=..., temperature=..., stream=False)` returning `ChatCompletionOutput` with `.choices[0].message.content`.
     - Exception classes in `huggingface_hub.errors`: `HfHubHTTPError` (`.response.status_code`), `InferenceTimeoutError` (wraps underlying `httpx2.TimeoutException`), `OverloadedError`, `BadRequestError`.
   - Model page (default model): https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct

2. **python-dotenv — `load_dotenv`**
   - PyPI & docs: https://pypi.org/project/python-dotenv/
   - Verified signature: `load_dotenv(dotenv_path=None, stream=None, verbose=False, override=False, encoding="utf-8")`.
   - Does not override pre-existing shell environment variables when `override=False` (default).

3. **jsonschema — `Draft202012Validator`, `FormatChecker`, `best_match`**
   - Official docs: https://python-jsonschema.readthedocs.io/en/stable/validate/
   - Errors docs: https://python-jsonschema.readthedocs.io/en/stable/errors/
   - Verified in installed `jsonschema==4.26.0`:
     - `Draft202012Validator(schema, format_checker=FormatChecker())`
     - `validator.iter_errors(instance)` yielding `ValidationError` instances with `.path`, `.json_path`, `.message`, `.validator`.

4. **pytest & pytest-cov**
   - pytest docs: https://docs.pytest.org/en/stable/
   - pytest-cov docs: https://pytest-cov.readthedocs.io/en/latest/

5. **Ruff**
   - Configuration & lint rules: https://docs.astral.sh/ruff/configuration/
   - Target Python 3.10 (`target-version = "py310"`).

6. **Python Standard Library**
   - `pathlib`, `json`, `argparse`, `logging`, `tempfile`, `os`, `re`, `html`, `hashlib`, `datetime`, `time`, `shutil`: https://docs.python.org/3/library/
