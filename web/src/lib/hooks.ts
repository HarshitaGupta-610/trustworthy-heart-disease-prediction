"use client";
import { useEffect, useState } from "react";
import { API, getDatasets } from "./api";
import type { Dataset } from "./types";

export function useDatasets() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    getDatasets()
      .then((d) => {
        setDatasets(d);
        if (!d.length) setError("The API is running but no trained model was found. Run: python scripts/train_demo_model.py --dataset cleveland");
      })
      .catch(() => setError(`Cannot reach the API at ${API}. Start it from the project root with: uvicorn api.main:app --port 8000`))
      .finally(() => setLoading(false));
  }, []);
  return { datasets, error, loading };
}
