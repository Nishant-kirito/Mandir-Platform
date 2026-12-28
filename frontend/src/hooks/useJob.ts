"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, createJob, getJob, type Job, type JobPhotos, type MandirParameters } from "@/lib/api";

const POLL_MS = 1000;

export function useJob() {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const stop = () => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
  };

  useEffect(() => stop, []);

  const poll = useCallback(async (id: string) => {
    try {
      const next = await getJob(id);
      setJob(next);
      if (next.status === "queued" || next.status === "running") {
        timer.current = setTimeout(() => poll(id), POLL_MS);
      }
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Lost contact with the production server.");
    }
  }, []);

  const submit = useCallback(
    async (photos: JobPhotos, params: MandirParameters) => {
      stop();
      setError(null);
      setJob(null);
      setSubmitting(true);
      try {
        const created = await createJob(photos, params);
        await poll(created.id);
      } catch (e) {
        setError(e instanceof ApiError ? e.message : "Failed to submit the job.");
      } finally {
        setSubmitting(false);
      }
    },
    [poll],
  );

  const busy = submitting || job?.status === "queued" || job?.status === "running";
  const reset = useCallback(() => {
    stop();
    setJob(null);
    setError(null);
  }, []);

  return { job, error, busy, submit, setJob, reset };
}
