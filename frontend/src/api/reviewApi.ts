import { apiGet } from "./client";
import type { ReviewPackage, ReviewPackageSummary } from "./types";

export async function listReviewPackages(): Promise<ReviewPackageSummary[]> {
  return apiGet<ReviewPackageSummary[]>("/api/review-packages");
}

export async function getReviewPackage(caseId: string): Promise<ReviewPackage> {
  return apiGet<ReviewPackage>(`/api/review-packages/${encodeURIComponent(caseId)}`);
}
