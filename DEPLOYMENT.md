# Deploy and verify the bridge API

## 1. Push the deployment changes

Use a fresh clone of your existing public `colorado-bridge-ml-api` repo. Copy the add-on contents into the clone, accepting replacement of `bridge_api/app.py`. Keep `.github` at the repo root. These files are intended for the repo already containing `src/bridge_features.py`, `results/models/logistic.joblib`, and the original tests.

In PowerShell from that clone:

```powershell
git remote -v
git status --short
git add -- .github .dockerignore Dockerfile render.yaml DEPLOYMENT.md bridge_api/app.py bridge_api/smoke.py bridge_api/rollback_drill.py bridge_api/rollback_local_results.json tests/test_deployment.py
git diff --cached --name-only
git commit -m "Add bridge API deployment checks and release workflow"
git push
```

In GitHub **Actions**, open **Bridge API validation and releases**. Confirm the seven Python tests, Docker build, and container smoke test pass. The workflow runs on pull requests, main pushes, and v-tags. Confirm the branch is `main`.

## 2. Deploy and cut the first release

In [Render](https://dashboard.render.com/), create a **Blueprint** connected to your `colorado-bridge-ml-api` GitHub repository. Review the proposed single free Docker Web Service before applying it. The Blueprint defines an HTTP health check at `/health` and auto-deploy after GitHub checks pass. After the first deploy, copy the HTTPS service URL and the deployed commit SHA.

From your clone with API dependencies installed:

```powershell
$base = 'https://YOUR-SERVICE.onrender.com'
Invoke-RestMethod "$base/version"
.\.venv\Scripts\python.exe -m bridge_api.smoke --url $base --expected-release YOUR_DEPLOYED_COMMIT_SHA
git tag -a v1.0.0 -m "First hosted bridge API release"
git push origin v1.0.0
```

Create the tag on the commit displayed by Render. GitHub Actions publishes a release for the tag only after validation succeeds. GitHub tagging itself does not deploy the service.

## 3. Verify monitoring

Open `/metrics` before and after a smoke test. Requests should increase by two and client errors by one. The deliberate HTTP 422 is expected. Health probes are excluded. Per-process metrics reset after restart or deploy and report handler mean, not end-to-end p95. The endpoint exposes aggregate counters only.

In GitHub **Settings → Secrets and variables → Actions → Variables**, set repository variable `BRIDGE_API_URL` to the HTTPS base URL. Under **Actions → Hosted bridge health probe → Run workflow**, run it once. The workflow also checks daily, with a timeout that accommodates a cold start. Review Render's service dashboard for events and request logs. A successful probe is evidence of one check, not an uptime guarantee.

## 4. Run a hosted rollback drill

1. Record the first healthy deploy's commit SHA and verify its test request.
2. Make a small safe follow-up release, such as changing the API title. Push it to `main`, let tests pass, and wait for the new deploy. Use `/version` and the smoke command to verify its distinct SHA. Tag it `v1.0.1` after verification if desired.
3. In Render **Events**, open the earlier working deploy and choose **Rollback**. This is a portfolio service; keep any sensitive traffic off it during the exercise.
4. After the rollback becomes live, rerun the smoke command with the **first** SHA. Keep the Render event and smoke output as proof. Check whether auto-deploy was disabled by the rollback before your next release.

Reference local evidence is in `bridge_api/rollback_local_results.json`. It exercises separate Uvicorn processes for the previous, candidate, and restored previous API. The reported time measures startup through a passing smoke test after each process starts. It does not measure hosted rollback time or an end-user outage.

## 5. Resume evidence

Capture the hosted URL, successful Actions run, two deployed SHAs, successful monitoring probe, and the rollback event with the post-rollback smoke result. Only add hosted deployment, automated releases, or hosted rollback claims once each is verified.
