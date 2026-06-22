import { apiPostForm } from "./client";
import type { ProcessResult } from "./types";

export async function uploadAndProcess(file: File): Promise<ProcessResult> {
  const formData = new FormData();
  formData.append("audio", file);
  return apiPostForm<ProcessResult>("/api/process", formData);
}
