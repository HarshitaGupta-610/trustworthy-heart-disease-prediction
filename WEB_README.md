# Website (Next.js + three.js) on top of the trained model

```
browser (Next.js, three.js)  <-->  FastAPI (api/main.py)  <-->  trained model bundle (models/*.joblib)
```

## One-time setup
1. Install Node.js LTS from https://nodejs.org (includes npm). Check: `node --version`.
2. In the project root (virtual environment active):
   `pip install -r requirements.txt`
3. Train one model bundle per dataset (needs the datasets in data/raw/):
   ```
   python scripts/train_demo_model.py --dataset cleveland
   python scripts/train_demo_model.py --dataset framingham
   python scripts/train_demo_model.py --dataset brfss --subsample 40000
   ```
4. `cd web` then `npm install`, then `copy .env.local.example .env.local` (Mac/Linux: `cp`).

## Run (two terminals)
* Terminal 1, project root: `uvicorn api.main:app --port 8000`
* Terminal 2, inside `web/`:   `npm run dev`
* Open http://localhost:3000

## Pages
| Page | What it does |
|---|---|
| Home | 3D pulsing heart, how the method works |
| Predict | Edit patient values -> live prediction set, Confident/Uncertain badge, SHAP drivers, 3D cohort with your patient |
| Live evaluation | Streams held-out patients through the live model; 3D dots light up, running coverage / referral charts |
| Results | Tables and charts from results/*.csv (run the experiments first) plus the live coverage sweep |

Notes: the live page replays the held-out test split, it does not monitor real patients.
If the page says "Cannot reach the API", the uvicorn terminal is not running.
