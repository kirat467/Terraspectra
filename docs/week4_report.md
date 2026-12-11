# Week 4 report (Dec 1 to 7): API, pipeline, plain English and Docker

**Name:** Sharath C (Member 2) | **Project:** Hyperspectral Crop Disease Forecasting | **Role:** Frontend and GIS, plus the glue between the data, the model and the dashboard

## 1. Summary
Week 4 turned the project from a set of scripts into something a person can run and use: an API, a one-command pipeline, plain-English explanations in the dashboard, Docker files, and an automatic integration check. It ended with the mid-review on Dec 7, for which I prepared a 5-minute presentation and speaker script. All numbers are on **simulated data** and say so wherever they are shown.

## 2. What I built

### API (Dec 2)
- `api/main.py` (FastAPI): `/api/health`, `/api/dates`, `/api/farm`, `/api/fields`, `/api/risk-index`, `/api/risk-map?date=` and `POST /api/predict-tile`, which takes a base64 tile of spectra and returns risk. Tiles larger than 256 are processed in pieces using the tiling rule from Week 3.
- 20 API tests, `api/README.md` and requirements files.
- The dashboard accepts `?api=URL`. A chip shows "Live API" or "Bundled data (API unreachable)", and it falls back to the bundled files if the API is down.
- Bug fixed: the browser blocked the API on another port (CORS). The API now allows localhost on any port.

### Pipeline and plain English (Dec 3)
- `data/run_pipeline.py`: scene, patches, training, maps and signals, then a check, in one command (about 84 seconds). It reproduced the committed results exactly. 7 tests, notes in `docs/pipeline.md`.
- `frontend/src/lib/plain.js` with tests: sidebar sentences such as which field is at risk and what to do, so a farmer does not need to read a legend.

### Docker and integration check (Dec 5)
- `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `api/requirements-runtime.txt`, `docs/docker.md`.
- `scripts/integration_check.py`: 8 checks across data, API and frontend files, all passing.
- `scripts/run_all_checks.py` runs every test suite and the frontend build.

### Mid-review (Dec 7)
- 5-minute slide deck and a short speaker script, including honest limits and likely questions.

## 3. Results
| Item | Result |
|---|---|
| Pipeline | Scene to maps in about 84 s, reproducing committed results exactly |
| API | 8 endpoints, 20 tests, live-or-bundled fallback in the dashboard |
| Integration check | 8 of 8 pass |
| Tests | About 269 automated tests across data, ML, API and frontend, all passing |
| Memory (tiling) | 45 to 60% lower memory with identical maps |
| Mid-review | Presented Dec 7 |

## 4. Challenges and how I handled them
- **CORS blocked the live API.** The dashboard on one port could not call the API on another. I allowed localhost on any port, and found and fixed a comment that had swallowed the middleware arguments.
- **A test runner found zero tests.** `node --test` on a folder ran nothing; I pass explicit test files now, so a green run really means tests ran.
- **Docker is not tested.** The machine I used has the Docker client but no daemon. `docker compose config` is valid and I simulated the file set in a clean virtual environment, but **the image has never been built**. I wrote this in the docs.
- **Honest numbers for the review.** Before presenting, I re-checked claims. The 14-day lead time equals the head start built into the simulator, and the best model is a PCA logistic regression, not a neural network. The deck says both.

## 5. What I learned
An API and a one-command pipeline force you to find hidden assumptions, such as ports, file paths and test discovery. A fallback to bundled data makes the demo safe. I also learned that being open about weaknesses in a review is easier to defend than a claim that falls apart under one question.

## 6. Team coordination
The API loads Kirat's saved model and the pipeline calls his training code unchanged. Kailash's real-scene work (NASA EMIT, no labels) is shown only as a relative stress index, never as a disease prediction. I shared the commands in `docs/run_instructions.md` so either can reproduce my results.

## 7. Plan for the final days (Dec 8 to 10)
- Polish and rehearse the demo; final report and presentation.
- Fix the pond labels in `make_scene.py` and retrain, then regenerate results.
- Write viva notes; merge `Member-2` into `main` through a pull request.
- Build the Docker image once on a machine with Docker.

## 8. Limitations to state in the review
All results are simulated; real labelled scans are needed. Visible-stress recall is low and unstable. The CNN is over-confident. The forecast is a damped trend rule, not a learned model. The Docker image is untested and the pond-label flaw is open.
