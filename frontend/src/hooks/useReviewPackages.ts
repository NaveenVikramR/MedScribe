import { useQuery } from "@tanstack/react-query";
import { getReviewPackage, listReviewPackages } from "../api/reviewApi";

export function useReviewPackages() {
  return useQuery({
    queryKey: ["review-packages"],
    queryFn: listReviewPackages,
  });
}

export function useReviewPackage(caseId: string | undefined) {
  return useQuery({
    queryKey: ["review-package", caseId],
    queryFn: () => getReviewPackage(caseId!),
    enabled: !!caseId,
  });
}
