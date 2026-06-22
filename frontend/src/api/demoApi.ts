import { apiGet } from "./client";
import type { DemoCase } from "./types";

export async function listDemoCases(): Promise<DemoCase[]> {
  return apiGet<DemoCase[]>("/api/demo-cases");
}
