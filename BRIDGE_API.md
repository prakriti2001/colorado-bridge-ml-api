# Colorado Bridge Model API

This local FastAPI service loads the saved logistic model at startup and uses the original feature transformations. It scores one bridge record per request. It does not train a model or calculate the inspection queue.

## 1. Install on Windows

Copy the add-on files into the root of your Colorado bridge repository, beside `run_project.py`. Use Python 3.12 from PowerShell in that folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
```

The app loads `results/models/logistic.joblib`. Keep the original project structure and use only the saved artifact you trust.

## 2. Run automated tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expect five passing tests. They cover health, saved-score parity, missing fields, invalid field values, and malformed JSON. Invalid fields return HTTP 422. The valid example is a record from the 2024 holdout source data. Its calibrated score matches the saved result to 12 decimal places in the test.

## 3. Start the API and send a prediction

```powershell
.\.venv\Scripts\python.exe -m uvicorn bridge_api.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs>. Expand **POST /predict**, click **Try it out**, replace the sample with the contents of `bridge_api/example_request.json`, and click **Execute**. Expect HTTP 200 and a calibrated score of about 0.1472202268 for bridge 0400-4. Set `LOWEST_RATING` to 10 and execute again to see HTTP 422.

## 4. Measure latency

Keep the server running. Open a second PowerShell window in the same repository folder:

```powershell
.\.venv\Scripts\python.exe -m bridge_api.benchmark
```

The benchmark sends 20 warmup and 200 timed requests sequentially over loopback. It measures the complete HTTP request and JSON response, including validation, feature construction, and model inference. Save your local results alongside the reference results if needed. The reference Linux run recorded **13.183 ms p50** and **19.569 ms p95**. Machine and workload differences affect latency. These results do not measure cold starts or concurrent load.

The API accepts 2020–2025 inventory years, consistent with the supplied data. A missing measurement is represented as JSON `null` where permitted. For component ratings, `"N"` is accepted as not applicable. The calibrated probability is unvalidated for future inspection outcomes. The API is a portfolio demonstration and does not set inspection priorities.

## Include in your portfolio

After running the tests and benchmark on your machine, commit `BRIDGE_API.md`, `requirements-api.txt`, `bridge_api/`, and `tests/` to your bridge repository. Use the latency figure from the run you can explain. Leave out `.venv` and Python caches.
