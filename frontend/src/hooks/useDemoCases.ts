import { useQuery } from "@tanstack/react-query";
import { listDemoCases } from "../api/demoApi";

export function useDemoCases() {
  return useQuery({
    queryKey: ["demo-cases"],
    queryFn: listDemoCases,
  });
}
